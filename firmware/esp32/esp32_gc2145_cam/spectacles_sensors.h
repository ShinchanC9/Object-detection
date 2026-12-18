#pragma once
/*
 * Smart Spectacles sensors: 2x VL53L0X time-of-flight + capacitive-touch "read text" trigger.
 * Header-only on purpose: include it ONCE from esp32_gc2145_cam.ino, after the
 * ENABLE_TOF / ENABLE_TOUCH_OCR / TOF_LAYOUT_* macros, so those macros reach this code.
 *
 * Output contract (parsed by integration/distance_sensor.py, values in cm):
 *   Serial 115200, ~20 Hz : {"front_distance": 65, "left_distance": 110, "right_distance": 8190}
 *   Touch on the pad      : a line "OCR" on Serial
 *   GET /distance         : same keys + "age_ms"; adds "cmd": "ocr" once after each touch
 *   8190 = nothing in range ("clear"); a missing/failed sensor's key is omitted.
 *
 * SERIAL LOG RULE: the laptop parser reads ANY digit in a non-JSON Serial line as a front distance,
 * so every log line printed here is digit-free (no pin numbers, addresses or "I2C").
 */

#include <Arduino.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#ifndef ENABLE_TOF
#define ENABLE_TOF 1
#endif
#ifndef ENABLE_TOUCH_OCR
#define ENABLE_TOUCH_OCR 1
#endif
#if !defined(TOF_LAYOUT_ANGLED_FRONT) && !defined(TOF_LAYOUT_FRONT_SIDE)
#define TOF_LAYOUT_ANGLED_FRONT
#endif
#if defined(TOF_LAYOUT_ANGLED_FRONT) && defined(TOF_LAYOUT_FRONT_SIDE)
#error "Define only one of TOF_LAYOUT_ANGLED_FRONT / TOF_LAYOUT_FRONT_SIDE"
#endif

// ---- Pins (AI-Thinker ESP32-CAM). Free here because the SD card is unused.
// Never use GPIO 12 (flash-voltage strap), GPIO 4 (flash LED) or GPIO 16 (PSRAM).
#ifndef TOF_SDA_PIN
#define TOF_SDA_PIN 14
#endif
#ifndef TOF_SCL_PIN
#define TOF_SCL_PIN 15
#endif
#ifndef TOF_XSHUT_B_PIN
#define TOF_XSHUT_B_PIN 13  // sensor B shutdown; sensor A's XSHUT is not wired (always on)
#endif
#ifndef TOUCH_OCR_PIN
#define TOUCH_OCR_PIN 2     // touch pad T2; a bare jumper wire is the button
#endif

#define TOF_ADDR_A            0x30   // A is moved here at boot
#define TOF_ADDR_B            0x29   // B keeps the factory address
#define TOF_I2C_HZ            400000
#define TOF_TIMING_BUDGET_US  33000  // ~30 readings/s per sensor
#define TOF_MAX_VALID_MM      2000   // beyond ~2 m the VL53L0X is unreliable -> report "clear"
#define TOF_CLEAR_CM          8190   // the app treats >= 819 cm as "nothing in range"
#define TOF_POLL_MS           10     // sensor task period
#define TOF_OUTPUT_MS         50     // Serial JSON rate (20 Hz)
#define TOF_RETRY_MS          5000   // re-init a missing sensor this often
#define TOF_STALE_MS          500    // no new sample for this long -> sensor treated as lost
#define TOF_MAX_ERRORS        10     // consecutive bus errors before a sensor is treated as lost

#define TOUCH_SAMPLE_MS       20
#define TOUCH_DELTA_PCT       30     // reading must move this % away from the idle baseline
#define TOUCH_DEBOUNCE        3      // consecutive samples (60 ms) to press / release
#define TOUCH_LOCKOUT_MS      1000   // at most one OCR request per second

// Wi-Fi and the lwIP stack run on core 0 (PRO_CPU), so the sensor task lives on core 1 (APP_CPU).
// Priority 6 sits just above the HTTP server tasks (5) so sampling stays regular while the
// stream task JPEG-encodes; the task blocks on I2C and vTaskDelay, using only a few % of a core.
#define SENSORS_TASK_CORE     1
#define SENSORS_TASK_PRIO     6

#if ENABLE_TOF
#include <Wire.h>
#include <VL53L0X.h>  // Pololu "VL53L0X" library >= 1.3: setBus(), setAddress(), startContinuous()

// The camera driver (esp32-camera) opens its own SCCB I2C master on GPIO 26/27 inside
// esp_camera_init(). With pin_sccb_sda set (as in init_camera()), it ignores
// camera_config_t.sccb_i2c_port and uses the port fixed in the prebuilt IDF config:
// CONFIG_SCCB_HARDWARE_I2C_PORT1 (the default, and what arduino-esp32 ships) -> I2C_NUM_1.
// The ToF bus therefore takes the OTHER hardware port, chosen at compile time so it stays
// correct even if a core release flips that setting.
#if defined(CONFIG_SCCB_HARDWARE_I2C_PORT0)
#define TOF_I2C_PORT 1
static TwoWire& tofWire = Wire1;
#else
#define TOF_I2C_PORT 0
static TwoWire& tofWire = Wire;
#endif

struct TofChannel {
  VL53L0X dev;
  const char* name;         // log label, digit-free
  bool ok;
  bool announced;           // "ready" already logged since the last failure
  bool fail_logged;
  uint8_t errors;
  uint16_t hist[3];         // last raw samples in mm (TOF_CLEAR_MM_MARK = out of range)
  uint8_t hist_n;
  uint8_t hist_i;
  uint32_t last_sample_ms;
};

static const uint16_t TOF_CLEAR_MM_MARK = 0xFFFF;
static TofChannel tof_ch[2];
static uint32_t tof_last_retry_ms = 0;
#endif

#if ENABLE_TOUCH_OCR
static float touch_baseline = 0.0f;
static uint8_t touch_on_count = 0;
static uint8_t touch_off_count = 0;
static bool touch_pressed = false;
static uint32_t touch_last_trigger_ms = 0;
#endif

// State shared with the HTTP handlers (other tasks); guarded by sensors_mux.
static portMUX_TYPE sensors_mux = portMUX_INITIALIZER_UNLOCKED;
static bool snap_valid[2] = {false, false};
static uint16_t snap_cm[2] = {0, 0};
static uint32_t snap_ms[2] = {0, 0};
static bool snap_tof_ok[2] = {false, false};
static bool ocr_pending_http = false;
static bool touch_ok = false;

#if ENABLE_TOF
static bool tof_probe(uint8_t addr) {
  tofWire.beginTransmission(addr);
  return tofWire.endTransmission() == 0;
}

// Make the driver object talk to `addr`. Pololu's setAddress() writes the address register on the
// object's CURRENT address; callers only use this when that old address is known to be empty,
// so the write is a harmless NACK and only the object's target changes.
static void tof_point_at(TofChannel& c, uint8_t addr) {
  if (c.dev.getAddress() != addr) c.dev.setAddress(addr);
}

static void tof_mark_failed(TofChannel& c, const char* why) {
  c.ok = false;
  c.hist_n = 0;
  c.announced = false;
  if (!c.fail_logged) {
    c.fail_logged = true;
    Serial.printf("[TOF] Sensor %s %s; retrying every few seconds.\n", c.name, why);
  }
}

// Sensor must answer on c.dev.getAddress(). Configures and starts back-to-back ranging.
static bool tof_configure(TofChannel& c) {
  c.dev.setTimeout(50);
  if (!c.dev.init() ||
      !c.dev.setMeasurementTimingBudget(TOF_TIMING_BUDGET_US)) {
    return false;
  }
  c.dev.startContinuous(0);
  c.ok = true;
  c.errors = 0;
  c.hist_n = 0;
  c.hist_i = 0;
  c.last_sample_ms = millis();
  if (!c.announced) Serial.printf("[TOF] Sensor %s ready.\n", c.name);
  c.announced = true;
  c.fail_logged = false;
  return true;
}

// Sensor A: B must be held in shutdown so A is alone on the factory address.
static void tof_init_a() {
  TofChannel& a = tof_ch[0];
  if (tof_probe(TOF_ADDR_A)) {
    tof_point_at(a, TOF_ADDR_A);      // already moved earlier (ESP reset, sensor kept power)
  } else if (tof_probe(TOF_ADDR_B)) {
    tof_point_at(a, TOF_ADDR_B);      // fresh power-up: factory address
    a.dev.setAddress(TOF_ADDR_A);     // move it out of B's way
  } else {
    tof_mark_failed(a, "not found, check wiring");
    return;
  }
  if (!tof_configure(a)) tof_mark_failed(a, "did not start");
}

static void tof_init_b() {
  TofChannel& b = tof_ch[1];
  digitalWrite(TOF_XSHUT_B_PIN, HIGH);
  delay(10);                          // boot time is ~1.2 ms max
  if (!tof_probe(TOF_ADDR_B)) {
    tof_mark_failed(b, "not found, check wiring");
    return;
  }
  if (!tof_configure(b)) tof_mark_failed(b, "did not start");
}

// Full sequence when A is missing: B off -> set up A -> B on. Resetting B is unavoidable because
// a sensor that re-appears without XSHUT control (A) boots on B's address. Only B missing:
// pulse B's XSHUT and set it up again; A keeps ranging.
static void tof_init(bool include_a) {
  digitalWrite(TOF_XSHUT_B_PIN, LOW);
  tof_ch[1].ok = false;
  delay(10);
  if (include_a) tof_init_a();
  tof_init_b();
}

static void tof_publish() {
  portENTER_CRITICAL(&sensors_mux);
  for (int i = 0; i < 2; i++) {
    snap_tof_ok[i] = tof_ch[i].ok;
    if (tof_ch[i].hist_n == 0) snap_valid[i] = false;  // failed or just restarted: no stale value
  }
  portEXIT_CRITICAL(&sensors_mux);
}

static uint16_t tof_median_mm(const TofChannel& c) {
  if (c.hist_n < 3) return c.hist[(c.hist_i + 2) % 3];  // newest sample until the window fills
  uint16_t a = c.hist[0], b = c.hist[1], m = c.hist[2];
  if ((a <= b && b <= m) || (m <= b && b <= a)) return b;
  if ((b <= a && a <= m) || (m <= a && a <= b)) return a;
  return m;
}

// Non-blocking: only reads a range when the sensor's data-ready flag is already set.
static void tof_poll_channel(int i, uint32_t now) {
  TofChannel& c = tof_ch[i];
  if (!c.ok) return;

  uint8_t irq = c.dev.readReg(VL53L0X::RESULT_INTERRUPT_STATUS);
  if (c.dev.last_status != 0) {
    if (++c.errors >= TOF_MAX_ERRORS) tof_mark_failed(c, "stopped answering");
    return;
  }
  if ((irq & 0x07) == 0) {
    if (now - c.last_sample_ms > TOF_STALE_MS) tof_mark_failed(c, "stopped measuring");
    return;
  }
  uint16_t mm = c.dev.readRangeContinuousMillimeters();  // returns at once: data is ready
  if (c.dev.timeoutOccurred() || c.dev.last_status != 0 || mm == 65535) {
    if (++c.errors >= TOF_MAX_ERRORS) tof_mark_failed(c, "stopped answering");
    return;
  }
  c.errors = 0;
  c.last_sample_ms = now;
  c.hist[c.hist_i] = (mm >= TOF_MAX_VALID_MM) ? TOF_CLEAR_MM_MARK : mm;
  c.hist_i = (c.hist_i + 1) % 3;
  if (c.hist_n < 3) c.hist_n++;

  uint16_t med = tof_median_mm(c);
  uint16_t cm = (med == TOF_CLEAR_MM_MARK) ? TOF_CLEAR_CM : (uint16_t)max(1, (med + 5) / 10);
  portENTER_CRITICAL(&sensors_mux);
  snap_valid[i] = true;
  snap_cm[i] = cm;
  snap_ms[i] = now;
  portEXIT_CRITICAL(&sensors_mux);
}
#endif  // ENABLE_TOF

// Writes {"front_distance": .., "left_distance": .., "right_distance": ..} (keys of failed sensors
// left out). with_http adds "cmd": "ocr" (consumed) and "age_ms". Returns number of distance keys.
static int sensors_format_json(char* buf, size_t len, bool with_http) {
  bool valid[2];
  uint16_t cm[2];
  uint32_t ms[2];
  bool ocr = false;
  portENTER_CRITICAL(&sensors_mux);
  for (int i = 0; i < 2; i++) {
    valid[i] = snap_valid[i] && snap_tof_ok[i];
    cm[i] = snap_cm[i];
    ms[i] = snap_ms[i];
  }
  if (with_http) {
    ocr = ocr_pending_http;
    ocr_pending_http = false;
  }
  portEXIT_CRITICAL(&sensors_mux);

  // Map sensors to directions: index 0 = front, 1 = left, 2 = right; -1 = none.
  int dir_src[3] = {-1, -1, -1};
  int front_cm = -1;
#if defined(TOF_LAYOUT_ANGLED_FRONT)
  if (valid[0]) dir_src[1] = 0;
  if (valid[1]) dir_src[2] = 1;
  if (valid[0] && valid[1]) front_cm = min(cm[0], cm[1]);
  else if (valid[0]) front_cm = cm[0];
  else if (valid[1]) front_cm = cm[1];
#else  // TOF_LAYOUT_FRONT_SIDE: A = front, B = left, no right sensor
  if (valid[0]) front_cm = cm[0];
  if (valid[1]) dir_src[1] = 1;
#endif

  static const char* const keys[3] = {"front_distance", "left_distance", "right_distance"};
  int n = 0;
  size_t pos = 0;
  pos += snprintf(buf + pos, len - pos, "{");
  if (ocr) pos += snprintf(buf + pos, len - pos, "\"cmd\": \"ocr\"");
  uint32_t oldest = UINT32_MAX;
  for (int d = 0; d < 3 && pos < len; d++) {
    int value = (d == 0) ? front_cm : (dir_src[d] >= 0 ? cm[dir_src[d]] : -1);
    if (value < 0) continue;
    pos += snprintf(buf + pos, len - pos, "%s\"%s\": %d", (ocr || n) ? ", " : "", keys[d], value);
    n++;
  }
  for (int i = 0; i < 2; i++) {
    if (valid[i] && ms[i] < oldest) oldest = ms[i];
  }
  if (with_http && pos < len) {
    if (n) pos += snprintf(buf + pos, len - pos, ", \"age_ms\": %lu", (unsigned long)(millis() - oldest));
    else pos += snprintf(buf + pos, len - pos, "%s\"error\": \"no distance sensor ready\"", ocr ? ", " : "");
  }
  if (pos < len) snprintf(buf + pos, len - pos, "}");
  return n;
}

#if ENABLE_TOUCH_OCR
static void touch_init() {
  touchRead(TOUCH_OCR_PIN);  // first call sets up the touch channel; early readings can be 0
  delay(100);
  uint32_t sum = 0;
  for (int i = 0; i < 16; i++) {
    sum += touchRead(TOUCH_OCR_PIN);
    delay(5);
  }
  touch_baseline = sum / 16.0f;
  touch_ok = touch_baseline > 0.0f;
  Serial.println(touch_ok ? "[TOUCH] Read-text pad ready (do not touch it during boot)."
                          : "[TOUCH] Read-text pad gives no reading; trigger disabled.");
}

static void touch_poll(uint32_t now) {
  if (!touch_ok) return;
  float v = (float)touchRead(TOUCH_OCR_PIN);
  // Classic ESP32 readings DROP when touched; comparing the distance from the idle baseline
  // also works for chips whose readings rise.
  bool active = fabsf(v - touch_baseline) > touch_baseline * (TOUCH_DELTA_PCT / 100.0f);
  if (active) {
    touch_off_count = 0;
    if (!touch_pressed && ++touch_on_count >= TOUCH_DEBOUNCE) {
      touch_pressed = true;
      if (now - touch_last_trigger_ms >= TOUCH_LOCKOUT_MS) {
        touch_last_trigger_ms = now;
        Serial.println("OCR");
        portENTER_CRITICAL(&sensors_mux);
        ocr_pending_http = true;
        portEXIT_CRITICAL(&sensors_mux);
      }
    }
  } else {
    touch_on_count = 0;
    if (touch_pressed && ++touch_off_count >= TOUCH_DEBOUNCE) touch_pressed = false;
    if (!touch_pressed) touch_baseline += (v - touch_baseline) / 32.0f;  // follow slow drift
  }
}
#endif  // ENABLE_TOUCH_OCR

#if ENABLE_TOF || ENABLE_TOUCH_OCR
static void sensors_task(void*) {
#if ENABLE_TOF
  tof_init(true);
  tof_publish();
  tof_last_retry_ms = millis();
  uint32_t last_output_ms = 0;
#endif
#if ENABLE_TOUCH_OCR
  touch_init();
  uint32_t last_touch_ms = 0;
#endif
  for (;;) {
    uint32_t now = millis();
#if ENABLE_TOF
    tof_poll_channel(0, now);
    tof_poll_channel(1, now);
    if ((!tof_ch[0].ok || !tof_ch[1].ok) && now - tof_last_retry_ms >= TOF_RETRY_MS) {
      tof_last_retry_ms = now;
      if (!tof_ch[0].ok) tof_init(true);
      else tof_init(false);
    }
    tof_publish();
    if (now - last_output_ms >= TOF_OUTPUT_MS) {
      last_output_ms = now;
      char line[96];
      if (sensors_format_json(line, sizeof(line), false) > 0) Serial.println(line);
    }
#endif
#if ENABLE_TOUCH_OCR
    if (now - last_touch_ms >= TOUCH_SAMPLE_MS) {
      last_touch_ms = now;
      touch_poll(now);
    }
#endif
    vTaskDelay(pdMS_TO_TICKS(TOF_POLL_MS));
  }
}
#endif

// Call from setup() after esp_camera_init() (so the camera already owns its SCCB port).
// Never blocks or fails: sensor problems are logged and retried inside the task.
static void sensors_begin() {
#if ENABLE_TOF
  tof_ch[0].name = "A";
  tof_ch[1].name = "B";
  for (int i = 0; i < 2; i++) tof_ch[i].dev.setBus(&tofWire);
  pinMode(TOF_XSHUT_B_PIN, OUTPUT);
  digitalWrite(TOF_XSHUT_B_PIN, LOW);
  if (!tofWire.begin(TOF_SDA_PIN, TOF_SCL_PIN, TOF_I2C_HZ)) {
    Serial.println("[TOF] Sensor bus failed to start; distance sensing disabled.");
  }
#endif
#if ENABLE_TOF || ENABLE_TOUCH_OCR
  xTaskCreatePinnedToCore(sensors_task, "sensors", 4096, NULL, SENSORS_TASK_PRIO, NULL, SENSORS_TASK_CORE);
#endif
}

// Fragment for /status (no braces), e.g. "tof_enabled":true,"tof_layout":"angled_front",...
static int sensors_status_json(char* buf, size_t len) {
  bool ok[2];
  portENTER_CRITICAL(&sensors_mux);
  ok[0] = snap_tof_ok[0];
  ok[1] = snap_tof_ok[1];
  portEXIT_CRITICAL(&sensors_mux);
  return snprintf(buf, len,
                  "\"tof_enabled\":%s,\"tof_layout\":\"%s\",\"tof_ok\":[%s,%s],\"tof_i2c_port\":%d,"
                  "\"touch_enabled\":%s,\"touch_ok\":%s",
                  ENABLE_TOF ? "true" : "false",
#if defined(TOF_LAYOUT_ANGLED_FRONT)
                  "angled_front",
#else
                  "front_side",
#endif
                  ok[0] ? "true" : "false", ok[1] ? "true" : "false",
#if ENABLE_TOF
                  TOF_I2C_PORT,
#else
                  -1,
#endif
                  ENABLE_TOUCH_OCR ? "true" : "false", touch_ok ? "true" : "false");
}
