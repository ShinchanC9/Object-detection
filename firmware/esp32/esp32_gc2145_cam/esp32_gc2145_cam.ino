/*
 * AI Smart Spectacles — Member 1 Firmware (ESP32 + GC2145 Camera)
 *
 * Key GC2145 Design Notes:
 * 1. Unlike OV2640, GC2145 has NO hardware JPEG encoder on the sensor.
 *    It outputs raw YUV422 / RGB565, which we encode to JPEG using frame2jpg().
 * 2. Use ESP32 Arduino Board Package >= 2.0.11 (or 3.x) with PSRAM enabled
 *    in Tools -> PSRAM (OPI PSRAM for ESP32-S3, Enabled for classic ESP32).
 * 3. Endpoints:
 *    - http://<IP>:81/stream              -> MJPEG video stream (for OpenCV / YOLO)
 *    - http://<IP>/capture                -> Single JPEG snapshot (supports ?res=vga|svga)
 *    - http://<IP>/control?var=..&val=..  -> Live tuning (framesize, quality, hmirror, vflip, etc.)
 *    - http://<IP>/status                 -> JSON telemetry (sensor, IP, FPS, resolution, PSRAM, ToF/touch health)
 *    - http://<IP>/distance               -> Latest ToF distances (cm) + one-shot "cmd":"ocr" after a touch
 * 4. Distance sensors + touch trigger: see section 4 below and spectacles_sensors.h.
 */

#include <WiFi.h>
#include <ESPmDNS.h>
#include "esp_camera.h"
#include "esp_http_server.h"
#include "img_converters.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

#ifndef GC2145_PID
#define GC2145_PID 0x2145
#endif

// ==================== 1. SELECT YOUR BOARD MODEL ====================
// Uncomment ONLY ONE of the models below (pinouts defined in camera_pins.h):
#define CAMERA_MODEL_AI_THINKER
// #define CAMERA_MODEL_ESP32S3_EYE
// #define CAMERA_MODEL_XIAO_ESP32S3
// #define CAMERA_MODEL_WROVER_KIT
// #define CAMERA_MODEL_CUSTOM

#include "camera_pins.h"

// ==================== 2. WI-FI CONFIGURATION ====================
// Leave WIFI_SSID empty ("") to start directly in SoftAP mode at 192.168.4.1
const char* WIFI_SSID     = "Onichan";
const char* WIFI_PASSWORD = "123456789";

// SoftAP fallback (matches Object-detection/config.py default 192.168.4.1)
const char* AP_SSID       = "SmartSpectacles-CAM";
const char* AP_PASSWORD   = "spectacles123";
const char* MDNS_HOST     = "spectacles";  // http://spectacles.local:81/stream

// ==================== 2b. LOW-POWER MODE ====================
// For ESP32-CAM boards that crash or restart when Wi-Fi starts (weak USB power, missing
// capacitor, tired 3.3V regulator). Wi-Fi start-up pulls a burst of ~400 mA; these settings
// shrink that burst and separate it from the camera's start-up current.
//   - Wi-Fi transmit power 8.5 dBm instead of 19.5 dBm (plenty for a laptop a few metres away)
//   - CPU 160 MHz instead of 240 MHz
//   - camera clock 10 MHz instead of 20 MHz (enough for 320x240 at the camera's ~5-7 FPS)
//   - Wi-Fi is started BEFORE the camera, with a pause in between
// Set to 0 on a board with a solid 5 V supply to get full Wi-Fi range and camera speed.
#define LOW_POWER_MODE 0
#if LOW_POWER_MODE
  #define WIFI_TX_POWER   WIFI_POWER_8_5dBm
  #define CPU_FREQ_MHZ    160
  #define CAM_XCLK_MHZ    10
#else
  #define WIFI_TX_POWER   WIFI_POWER_19_5dBm
  #define CPU_FREQ_MHZ    240
  #define CAM_XCLK_MHZ    20
#endif

// ==================== 3. GC2145 TUNING DEFAULTS ====================
// GC2145 natively outputs YUV422 or RGB565. YUV422 is usually faster to JPEG-encode.
// If colors appear wrong/swapped on your specific GC2145 module, switch to PIXFORMAT_RGB565.
static const pixformat_t CAM_PIXEL_FORMAT = PIXFORMAT_YUV422;

// Recommended streaming frame size:
//   FRAMESIZE_QVGA  (320x240) -> Highest stable FPS for real-time YOLO
//   FRAMESIZE_CIF   (400x296) -> Balanced FPS & detail
//   FRAMESIZE_HVGA  (480x320) -> Good compromise (if supported by driver/PSRAM)
//   FRAMESIZE_VGA   (640x480) -> Sharpest for OCR, lower FPS on classic ESP32
static framesize_t current_framesize = FRAMESIZE_QVGA;

// frame2jpg() quality: 1 (lowest/fastest) .. 100 (highest/slowest).
// 65-75 gives great speed + clear bounding boxes/text.
static uint8_t current_jpg_quality = 70;

// XCLK frequency in Hz (20 MHz gives best FPS; drop to 16000000 or 12000000 if image tears)
static int current_xclk_mhz = CAM_XCLK_MHZ;

// ==================== 4. DISTANCE SENSORS + TOUCH TRIGGER ====================
// 2x VL53L0X on their own I2C bus (SDA 14, SCL 15, sensor B XSHUT 13) and a touch pad on GPIO 2.
// Set to 0 to build without that feature (camera and streaming are unaffected either way).
#define ENABLE_TOF 1
#define ENABLE_TOUCH_OCR 1
// Mounting layout (define exactly one):
//   ANGLED_FRONT: A = front-left, B = front-right (each ~15 deg outward);
//                 left = A, right = B, front = min(A, B)
//   FRONT_SIDE  : A = front, B = left; no right reading
#define TOF_LAYOUT_ANGLED_FRONT
// #define TOF_LAYOUT_FRONT_SIDE

#include "spectacles_sensors.h"

// ==================== INTERNAL STATE ====================
static httpd_handle_t stream_httpd = NULL;
static httpd_handle_t camera_httpd = NULL;
static SemaphoreHandle_t cam_mutex = NULL;

static float measured_stream_fps = 0.0f;
static uint32_t last_frame_encode_ms = 0;
static size_t last_frame_bytes = 0;
static bool ap_mode_active = false;
static unsigned long last_wifi_check_ms = 0;

#define PART_BOUNDARY "123456789000000000000987654321"
static const char* _STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* _STREAM_BOUNDARY     = "\r\n--" PART_BOUNDARY "\r\n";
static const char* _STREAM_PART         = "Content-Type: image/jpeg\r\nContent-Length: %u\r\nX-Timestamp: %lu\r\n\r\n";

static const char* framesize_to_name(framesize_t fs) {
  switch (fs) {
    case FRAMESIZE_QQVGA: return "QQVGA (160x120)";
    case FRAMESIZE_QVGA:  return "QVGA (320x240)";
    case FRAMESIZE_CIF:   return "CIF (400x296)";
    case FRAMESIZE_HVGA:  return "HVGA (480x320)";
    case FRAMESIZE_VGA:   return "VGA (640x480)";
    case FRAMESIZE_SVGA:  return "SVGA (800x600)";
    case FRAMESIZE_XGA:   return "XGA (1024x768)";
    case FRAMESIZE_UXGA:  return "UXGA (1600x1200)";
    default:              return "OTHER";
  }
}

static bool parse_framesize_str(const char* str, framesize_t* out_fs) {
  if (!str) return false;
  if (strcasecmp(str, "qqvga") == 0) { *out_fs = FRAMESIZE_QQVGA; return true; }
  if (strcasecmp(str, "qvga")  == 0) { *out_fs = FRAMESIZE_QVGA;  return true; }
  if (strcasecmp(str, "cif")   == 0) { *out_fs = FRAMESIZE_CIF;   return true; }
  if (strcasecmp(str, "hvga")  == 0) { *out_fs = FRAMESIZE_HVGA;  return true; }
  if (strcasecmp(str, "vga")   == 0) { *out_fs = FRAMESIZE_VGA;   return true; }
  if (strcasecmp(str, "svga")  == 0) { *out_fs = FRAMESIZE_SVGA;  return true; }
  if (strcasecmp(str, "xga")   == 0) { *out_fs = FRAMESIZE_XGA;   return true; }
  if (strcasecmp(str, "uxga")  == 0) { *out_fs = FRAMESIZE_UXGA;  return true; }
  return false;
}

static bool init_camera() {
  bool has_psram = psramFound();
  Serial.printf("[CAM] PSRAM detected: %s (Free PSRAM: %u bytes)\n",
                has_psram ? "YES" : "NO", ESP.getFreePsram());

  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = current_xclk_mhz * 1000000;
  config.pixel_format = CAM_PIXEL_FORMAT;

  if (has_psram) {
    config.frame_size   = current_framesize;
    config.jpeg_quality = 12;  // Unused for raw YUV/RGB, kept valid for init
    config.fb_count     = 2;
    config.fb_location  = CAMERA_FB_IN_PSRAM;
    config.grab_mode    = CAMERA_GRAB_LATEST;  // Always drop stale buffered frames
  } else {
    // Without PSRAM, DRAM only safely fits QVGA with 1 frame buffer
    current_framesize   = FRAMESIZE_QVGA;
    config.frame_size   = FRAMESIZE_QVGA;
    config.jpeg_quality = 15;
    config.fb_count     = 1;
    config.fb_location  = CAMERA_FB_IN_DRAM;
    config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[CAM] esp_camera_init failed with error 0x%x\n", err);
    return false;
  }

  sensor_t* s = esp_camera_sensor_get();
  if (s) {
    Serial.printf("[CAM] Detected sensor PID: 0x%04X\n", s->id.PID);
    // GC2145 PID is 0x2145
    if (s->id.PID == GC2145_PID) {
      Serial.println("[CAM] Confirmed GC2145 camera sensor.");
    } else {
      Serial.println("[CAM] WARNING: Sensor PID is not GC2145 (0x2145). Check wiring/module.");
    }
    s->set_framesize(s, current_framesize);
    // Optional: adjust orientation for spectacles mounting
    s->set_vflip(s, 0);
    s->set_hmirror(s, 0);
  }
  return true;
}

// Helper: Grab frame + software-encode to JPEG (for GC2145)
static bool capture_jpeg(uint8_t** out_buf, size_t* out_len) {
  unsigned long t0 = millis();
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("[CAM] Frame capture failed (fb == NULL)");
    return false;
  }

  bool ok = false;
  if (fb->format == PIXFORMAT_JPEG) {
    *out_buf = (uint8_t*)malloc(fb->len);
    if (*out_buf) {
      memcpy(*out_buf, fb->buf, fb->len);
      *out_len = fb->len;
      ok = true;
    }
  } else {
    ok = frame2jpg(fb, current_jpg_quality, out_buf, out_len);
  }

  esp_camera_fb_return(fb);
  if (ok) {
    last_frame_encode_ms = millis() - t0;
    last_frame_bytes = *out_len;
  }
  return ok;
}

// ==================== HTTP HANDLERS ====================

static esp_err_t index_handler(httpd_req_t* req) {
  static const char html[] =
    "<!DOCTYPE html><html><head><title>SmartSpectacles GC2145</title>"
    "<style>body{font-family:sans-serif;background:#111;color:#eee;text-align:center;margin:20px;}"
    "img{max-width:90%%;border:2px solid #444;border-radius:8px;}"
    "button,select{padding:8px 12px;margin:4px;font-size:14px;}</style></head><body>"
    "<h2>SmartSpectacles — ESP32 GC2145 Stream</h2>"
    "<p><img id='stream' src='' /></p>"
    "<div>"
    "Resolution: <select id='fs' onchange=\"ctrl('framesize',this.value)\">"
    "<option value='1'>QQVGA (160x120)</option>"
    "<option value='5' selected>QVGA (320x240)</option>"
    "<option value='6'>CIF (400x296)</option>"
    "<option value='7'>HVGA (480x320)</option>"
    "<option value='8'>VGA (640x480)</option>"
    "<option value='9'>SVGA (800x600)</option>"
    "</select> "
    "Quality: <input type='range' min='20' max='95' value='70' onchange=\"ctrl('quality',this.value)\"> "
    "<button onclick=\"ctrl('hmirror',1)\">H-Mirror On</button>"
    "<button onclick=\"ctrl('hmirror',0)\">H-Mirror Off</button>"
    "</div><pre id='info'>Loading status...</pre>"
    "<script>"
    "document.getElementById('stream').src = location.protocol+'//'+location.hostname+':81/stream';"
    "function ctrl(v,val){fetch('/control?var='+v+'&val='+val).then(()=>refresh());}"
    "function refresh(){fetch('/status').then(r=>r.json()).then(d=>{document.getElementById('info').textContent=JSON.stringify(d,null,2);});}"
    "setInterval(refresh, 2000); refresh();"
    "</script></body></html>";
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, html, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t status_handler(httpd_req_t* req) {
  sensor_t* s = esp_camera_sensor_get();
  char json[704];
  char sensors_json[192];
  sensors_status_json(sensors_json, sizeof(sensors_json));
  IPAddress ip = ap_mode_active ? WiFi.softAPIP() : WiFi.localIP();
  snprintf(
    json, sizeof(json),
    "{\"sensor\":\"GC2145\",\"pid\":\"0x%04X\",\"mode\":\"%s\",\"ip\":\"%s\","
    "\"stream_url\":\"http://%s:81/stream\",\"rssi\":%d,\"psram\":%s,"
    "\"framesize\":\"%s\",\"framesize_id\":%d,\"jpg_quality\":%u,"
    "\"xclk_mhz\":%d,\"fps\":%.2f,\"encode_ms\":%lu,\"frame_bytes\":%u,%s}",
    s ? s->id.PID : 0,
    ap_mode_active ? "AP" : "STA",
    ip.toString().c_str(),
    ip.toString().c_str(),
    ap_mode_active ? 0 : WiFi.RSSI(),
    psramFound() ? "true" : "false",
    framesize_to_name(current_framesize),
    (int)current_framesize,
    (unsigned)current_jpg_quality,
    current_xclk_mhz,
    measured_stream_fps,
    (unsigned long)last_frame_encode_ms,
    (unsigned)last_frame_bytes,
    sensors_json
  );
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, json, HTTPD_RESP_USE_STRLEN);
}

// Same JSON as the Serial distance lines (+ "age_ms"); "cmd":"ocr" appears once after each touch.
static esp_err_t distance_handler(httpd_req_t* req) {
  char json[160];
  sensors_format_json(json, sizeof(json), true);
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, json, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t capture_handler(httpd_req_t* req) {
  // Optional query param: /capture?res=vga (temporarily switches resolution for OCR)
  char query[64] = {0};
  char res_val[16] = {0};
  framesize_t temp_fs = current_framesize;
  bool switch_res = false;

  if (httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK) {
    if (httpd_query_key_value(query, "res", res_val, sizeof(res_val)) == ESP_OK) {
      if (parse_framesize_str(res_val, &temp_fs) && temp_fs != current_framesize && psramFound()) {
        switch_res = true;
      }
    }
  }

  uint8_t* jpg_buf = NULL;
  size_t jpg_len = 0;

  if (xSemaphoreTake(cam_mutex, pdMS_TO_TICKS(3000)) != pdTRUE) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  sensor_t* s = esp_camera_sensor_get();
  if (switch_res && s) {
    s->set_framesize(s, temp_fs);
    // Flush old buffered frames at previous resolution
    for (int i = 0; i < 2; i++) {
      camera_fb_t* flush_fb = esp_camera_fb_get();
      if (flush_fb) esp_camera_fb_return(flush_fb);
    }
  }

  bool ok = capture_jpeg(&jpg_buf, &jpg_len);

  if (switch_res && s) {
    s->set_framesize(s, current_framesize);
    camera_fb_t* flush_fb = esp_camera_fb_get();
    if (flush_fb) esp_camera_fb_return(flush_fb);
  }
  xSemaphoreGive(cam_mutex);

  if (!ok || !jpg_buf) {
    if (jpg_buf) free(jpg_buf);
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Content-Disposition", "inline; filename=capture.jpg");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  esp_err_t res = httpd_resp_send(req, (const char*)jpg_buf, jpg_len);
  free(jpg_buf);
  return res;
}

static esp_err_t control_handler(httpd_req_t* req) {
  char query[128] = {0};
  char variable[32] = {0};
  char value[32] = {0};

  if (httpd_req_get_url_query_str(req, query, sizeof(query)) != ESP_OK ||
      httpd_query_key_value(query, "var", variable, sizeof(variable)) != ESP_OK ||
      httpd_query_key_value(query, "val", value, sizeof(value)) != ESP_OK) {
    httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Missing var or val");
    return ESP_FAIL;
  }

  int val = atoi(value);
  int res = 0;

  if (xSemaphoreTake(cam_mutex, pdMS_TO_TICKS(3000)) != pdTRUE) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  sensor_t* s = esp_camera_sensor_get();
  if (!s) {
    xSemaphoreGive(cam_mutex);
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  if (strcmp(variable, "framesize") == 0) {
    framesize_t parsed_fs;
    if (parse_framesize_str(value, &parsed_fs)) {
      val = (int)parsed_fs;
    }
    if (!psramFound() && val > FRAMESIZE_QVGA) {
      xSemaphoreGive(cam_mutex);
      httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "PSRAM required above QVGA");
      return ESP_FAIL;
    }
    res = s->set_framesize(s, (framesize_t)val);
    if (res == 0) {
      current_framesize = (framesize_t)val;
      // Flush stale frames so stream switches cleanly
      for (int i = 0; i < 2; i++) {
        camera_fb_t* fb = esp_camera_fb_get();
        if (fb) esp_camera_fb_return(fb);
      }
    }
  } else if (strcmp(variable, "quality") == 0) {
    if (val < 10) val = 10;
    if (val > 100) val = 100;
    current_jpg_quality = (uint8_t)val;
  } else if (strcmp(variable, "xclk") == 0) {
    if (val < 8) val = 8;
    if (val > 24) val = 24;
    current_xclk_mhz = val;
    res = s->set_xclk(s, LEDC_TIMER_0, current_xclk_mhz);
  } else if (strcmp(variable, "hmirror") == 0) {
    res = s->set_hmirror(s, val);
  } else if (strcmp(variable, "vflip") == 0) {
    res = s->set_vflip(s, val);
  } else if (strcmp(variable, "brightness") == 0) {
    res = s->set_brightness(s, val);
  } else if (strcmp(variable, "contrast") == 0) {
    res = s->set_contrast(s, val);
  } else {
    xSemaphoreGive(cam_mutex);
    httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Unknown control var");
    return ESP_FAIL;
  }

  xSemaphoreGive(cam_mutex);

  if (res != 0) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, "OK", 2);
}

static esp_err_t stream_handler(httpd_req_t* req) {
  esp_err_t res = httpd_resp_set_type(req, _STREAM_CONTENT_TYPE);
  if (res != ESP_OK) return res;
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  char part_buf[96];
  uint32_t frame_count = 0;
  unsigned long fps_window_start = millis();

  while (true) {
    uint8_t* jpg_buf = NULL;
    size_t jpg_len = 0;

    if (xSemaphoreTake(cam_mutex, pdMS_TO_TICKS(1000)) == pdTRUE) {
      bool ok = capture_jpeg(&jpg_buf, &jpg_len);
      xSemaphoreGive(cam_mutex);
      if (!ok || !jpg_buf) {
        if (jpg_buf) free(jpg_buf);
        vTaskDelay(pdMS_TO_TICKS(10));
        continue;
      }
    } else {
      vTaskDelay(pdMS_TO_TICKS(10));
      continue;
    }

    res = httpd_resp_send_chunk(req, _STREAM_BOUNDARY, strlen(_STREAM_BOUNDARY));
    if (res == ESP_OK) {
      int hlen = snprintf(part_buf, sizeof(part_buf), _STREAM_PART, (unsigned)jpg_len, millis());
      res = httpd_resp_send_chunk(req, part_buf, hlen);
    }
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, (const char*)jpg_buf, jpg_len);
    }
    free(jpg_buf);

    if (res != ESP_OK) {
      Serial.println("[STREAM] Client disconnected.");
      break;
    }

    frame_count++;
    unsigned long now = millis();
    if (now - fps_window_start >= 1000) {
      measured_stream_fps = (frame_count * 1000.0f) / (float)(now - fps_window_start);
      frame_count = 0;
      fps_window_start = now;
    }
  }
  return res;
}

static void start_camera_servers() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;
  config.ctrl_port = 32768;
  config.max_uri_handlers = 8;

  httpd_uri_t index_uri   = { .uri = "/",        .method = HTTP_GET, .handler = index_handler,   .user_ctx = NULL };
  httpd_uri_t status_uri  = { .uri = "/status",  .method = HTTP_GET, .handler = status_handler,  .user_ctx = NULL };
  httpd_uri_t capture_uri = { .uri = "/capture", .method = HTTP_GET, .handler = capture_handler, .user_ctx = NULL };
  httpd_uri_t control_uri = { .uri = "/control", .method = HTTP_GET, .handler = control_handler, .user_ctx = NULL };
  httpd_uri_t distance_uri = { .uri = "/distance", .method = HTTP_GET, .handler = distance_handler, .user_ctx = NULL };

  if (httpd_start(&camera_httpd, &config) == ESP_OK) {
    httpd_register_uri_handler(camera_httpd, &index_uri);
    httpd_register_uri_handler(camera_httpd, &status_uri);
    httpd_register_uri_handler(camera_httpd, &capture_uri);
    httpd_register_uri_handler(camera_httpd, &control_uri);
    httpd_register_uri_handler(camera_httpd, &distance_uri);
  }

  httpd_config_t stream_cfg = HTTPD_DEFAULT_CONFIG();
  stream_cfg.server_port = 81;
  stream_cfg.ctrl_port = 32769;
  stream_cfg.stack_size = 8192;

  httpd_uri_t stream_uri = { .uri = "/stream", .method = HTTP_GET, .handler = stream_handler, .user_ctx = NULL };
  if (httpd_start(&stream_httpd, &stream_cfg) == ESP_OK) {
    httpd_register_uri_handler(stream_httpd, &stream_uri);
  }
}

// ==================== WI-FI CONNECTION & RECONNECT ====================

static void setup_wifi() {
  if (strlen(WIFI_SSID) > 0 && strcmp(WIFI_SSID, "YOUR_WIFI_SSID") != 0) {
    WiFi.mode(WIFI_STA);
    WiFi.setTxPower(WIFI_TX_POWER);  // before the radio transmits: smaller current burst
    WiFi.setSleep(false);  // Critical: disable Wi-Fi modem sleep to prevent stream jitter
    Serial.println("[WIFI] Radio on (station mode).");
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    WiFi.setTxPower(WIFI_TX_POWER);
    Serial.printf("[WIFI] Connecting to %s", WIFI_SSID);

    unsigned long start = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - start < 15000) {
      delay(300);
      Serial.print(".");
    }
    Serial.println();

    if (WiFi.status() == WL_CONNECTED) {
      ap_mode_active = false;
      Serial.printf("[WIFI] Connected! IP: %s\n", WiFi.localIP().toString().c_str());
      if (MDNS.begin(MDNS_HOST)) {
        Serial.printf("[WIFI] mDNS active: http://%s.local:81/stream\n", MDNS_HOST);
      }
      return;
    }
    Serial.println("[WIFI] STA connection timed out. Falling back to SoftAP...");
  }

  // SoftAP fallback
  WiFi.mode(WIFI_AP);
  WiFi.setTxPower(WIFI_TX_POWER);
  WiFi.setSleep(false);
  Serial.println("[WIFI] Radio on (access point mode).");
  WiFi.softAP(AP_SSID, AP_PASSWORD);
  WiFi.setTxPower(WIFI_TX_POWER);
  ap_mode_active = true;
  Serial.printf("[WIFI] SoftAP started: SSID=%s, IP=%s\n",
                AP_SSID, WiFi.softAPIP().toString().c_str());
}

void setup() {
  setCpuFrequencyMhz(CPU_FREQ_MHZ);
  Serial.begin(115200);
  Serial.setDebugOutput(false);
  delay(500);
  Serial.println("\n=== AI Smart Spectacles: Member 1 (ESP32 + GC2145) ===");
  Serial.printf("[BOOT] CPU %d MHz, low-power mode %s\n", getCpuFrequencyMhz(), LOW_POWER_MODE ? "ON" : "OFF");

  cam_mutex = xSemaphoreCreateMutex();

  // Wi-Fi first, camera second: the two biggest current draws never start together,
  // and the Wi-Fi network stays visible even if the camera fails (easier to diagnose).
  setup_wifi();
  delay(500);
  if (!init_camera()) {
    Serial.println("[FATAL] Camera init failed. Check board model and GC2145 ribbon cable.");
    Serial.println("[FATAL] Wi-Fi stays on so /status can be reached; reset after fixing the camera.");
    while (true) { delay(1000); }
  }

  start_camera_servers();

  IPAddress ip = ap_mode_active ? WiFi.softAPIP() : WiFi.localIP();
  Serial.printf("[READY] Live Preview: http://%s/\n", ip.toString().c_str());
  Serial.printf("[READY] Stream URL  : http://%s:81/stream\n", ip.toString().c_str());
  Serial.printf("[READY] Status JSON : http://%s/status\n", ip.toString().c_str());

  // Last: after esp_camera_init() (the camera already owns its SCCB port) and after the boot logs,
  // so the JSON distance lines start on a quiet line. Non-blocking; sensor faults never stop the camera.
  sensors_begin();
}

void loop() {
  // Periodic Wi-Fi watchdog (in STA mode)
  if (!ap_mode_active && millis() - last_wifi_check_ms > 5000) {
    last_wifi_check_ms = millis();
    if (WiFi.status() != WL_CONNECTED) {
      Serial.println("[WIFI] Connection lost. Reconnecting...");
      WiFi.disconnect();
      WiFi.reconnect();
    }
  }
  delay(100);
}
