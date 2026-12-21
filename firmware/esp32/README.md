# ESP32-CAM firmware: camera + distance sensors + touch "read text"

Sketch: `esp32_gc2145_cam/` (AI-Thinker ESP32-CAM, GC2145 camera, PSRAM).

| File | Role |
|---|---|
| `esp32_gc2145_cam.ino` | Camera, Wi-Fi (STA then SoftAP `SmartSpectacles-CAM` at 192.168.4.1), HTTP servers, feature switches |
| `spectacles_sensors.h` | 2x VL53L0X time-of-flight sensors + capacitive touch trigger (header-only, included once by the `.ino`) |
| `camera_pins.h` | Camera pin maps per board |

## Wiring

Both VL53L0X boards share one I2C bus, separate from the camera's.

| Signal | ESP32-CAM pin | Sensor A (front-left, or front) | Sensor B (front-right, or left) |
|---|---|---|---|
| 3.3 V | 3V3 | VIN | VIN |
| Ground | GND | GND | GND |
| I2C SDA | GPIO 14 | SDA | SDA |
| I2C SCL | GPIO 15 | SCL | SCL |
| Shutdown | GPIO 13 | XSHUT: not connected (always on) | XSHUT |
| Touch "read text" | GPIO 2 (touch pad T2) | bare jumper wire, free end is the button | |

Do not use GPIO 12 (boot strap: a high level at reset breaks boot), GPIO 4 (flash LED) or GPIO 16 (PSRAM).
The SD-card slot cannot be used together with these sensors (it shares GPIO 2, 13, 14, 15).

Boot sequence: GPIO 13 holds B off, A is moved from 0x29 to 0x30, then B is released and stays at 0x29.

## Build switches (top of `esp32_gc2145_cam.ino`, section 4)

| Macro | Effect |
|---|---|
| `#define ENABLE_TOF 1` | `0` = no distance sensors; no VL53L0X library needed |
| `#define ENABLE_TOUCH_OCR 1` | `0` = no touch trigger |
| `#define TOF_LAYOUT_ANGLED_FRONT` (default) | A = front-left, B = front-right, each angled ~15 deg outward. `left_distance` = A, `right_distance` = B, `front_distance` = min(A, B) |
| `#define TOF_LAYOUT_FRONT_SIDE` | A = front, B = left. `front_distance` = A, `left_distance` = B, no `right_distance` |

Define exactly one layout macro.

## Power (important)

Run the board from a **5V power bank or 2A phone charger**, not the laptop's USB port. Camera + Wi-Fi draw bursts of about 0.5 A. On laptop USB the board restarts at Wi-Fi start (`TG1WDT_SYS_RESET`), produces garbled serial output or goes silent. Use the laptop USB only for uploading.

- `#define LOW_POWER_MODE 1` (section 2b) lowers Wi-Fi transmit power to 8.5 dBm, CPU to 160 MHz and the camera clock to 10 MHz. Use it only on a weak supply: it drops the stream from about 7.7 to about 3.6 FPS. The default is `0`.
- Wi-Fi now starts **before** the camera, so the network stays visible even if the camera fails, and the two current bursts never overlap.
- Upload mode on the ESP32-CAM-MB: if `Connecting...` fails, **hold IO0 while plugging the USB in**, then release it. After uploading, press RST.
- `../SmartSpectacles_AllInOne/` is the same firmware as one `.ino` file for Arduino IDE (generated from this folder).

## Output contract (read by `integration/distance_sensor.py`)

Serial at 115200 baud, one line about every 50 ms (20 Hz), centimetres as integers:

```
{"front_distance": 65, "left_distance": 110, "right_distance": 8190}
```

- `8190` = nothing in range (also any reading beyond 2 m, where the VL53L0X is unreliable). The app treats 819 cm and above as clear.
- A sensor that is missing or failed has its key left out. With both sensors down, no distance lines are printed.
- Each value is the median of the last 3 readings (~33 ms per reading).
- Touching the pad prints one line `OCR` (debounced, at most once per second).

HTTP on port 80:

| URL | Response |
|---|---|
| `GET /distance` | `{"front_distance": 65, "left_distance": 110, "right_distance": 8190, "age_ms": 18}`; after a touch, the next request only gets `{"cmd": "ocr", "front_distance": 65, ...}`; with no sensor ready: `{"error": "no distance sensor ready"}` |
| `GET /status` | camera telemetry plus `"tof_enabled":true,"tof_layout":"angled_front","tof_ok":[true,false],"tof_i2c_port":0,"touch_enabled":true,"touch_ok":true` |

Run the app with `--sensor COM5` (Serial) or `--sensor http://192.168.4.1/distance` (Wi-Fi).

A missing sensor never stops the camera: it is logged once on Serial, shown in `/status`, and set up again every 5 seconds.
While sensor A is missing, each retry also restarts sensor B, so B's readings pause for about 0.1 s every 5 seconds.

## Arduino IDE

1. File > Preferences > Additional boards manager URLs: `https://espressif.github.io/arduino-esp32/package_esp32_index.json`
2. Tools > Board > Boards Manager: install **esp32 by Espressif Systems** (3.x or newer; compiled and checked with 4.0.0).
3. Sketch > Include Library > Manage Libraries: install **VL53L0X by Pololu** (1.3.1). Not "Adafruit_VL53L0X".
4. Tools > Board: **AI Thinker ESP32-CAM**. Tools > Partition Scheme: leave the default (Huge APP).
5. Plug the ESP32-CAM into the **ESP32-CAM-MB** USB board, choose its COM port in Tools > Port, then Upload.
   If upload stops at `Connecting...`, hold IO0 (the MB board's button), tap RST, release IO0.
6. Tools > Serial Monitor at 115200 baud. Close it before starting the laptop app on the same COM port.

## arduino-cli

```
arduino-cli config init
arduino-cli config add board_manager.additional_urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli core update-index
arduino-cli core install esp32:esp32
arduino-cli lib install "VL53L0X@1.3.1"
arduino-cli compile --fqbn esp32:esp32:esp32cam firmware/esp32/esp32_gc2145_cam
arduino-cli upload  --fqbn esp32:esp32:esp32cam -p COM5 firmware/esp32/esp32_gc2145_cam
arduino-cli monitor -p COM5 -c baudrate=115200
```

## Testing each part alone (Serial Monitor, 115200)

Expected boot logs: `[TOF] Sensor A ready.`, `[TOF] Sensor B ready.`, `[TOUCH] Read-text pad ready ...`, then the JSON lines.

| Test | Wire only | Expect |
|---|---|---|
| Sensor A | A (VIN, GND, SDA, SCL); B unplugged | `[TOF] Sensor B not found, check wiring; ...`; lines show only A's key(s): angled layout `{"front_distance": 40, "left_distance": 40}`; `/status` `"tof_ok":[true,false]` |
| Sensor B | B including XSHUT to GPIO 13; A unplugged | `[TOF] Sensor A not found, ...`; angled layout `{"front_distance": 40, "right_distance": 40}`; `"tof_ok":[false,true]` |
| Both | everything | hand at ~20 cm in front of one sensor changes that side; front = the nearer one |
| Touch | jumper on GPIO 2 | touching the free end prints `OCR`; holding it prints one `OCR` only |
| Clear | point at open space (> 2 m) | `8190` |

To test without the camera mounted: the camera init failure stops boot, so keep the camera connected.

## Design notes

- **I2C port.** esp32-camera opens its SCCB (camera control I2C) on GPIO 26/27 inside `esp_camera_init()`.
  With `pin_sccb_sda` set it ignores `camera_config_t.sccb_i2c_port` and uses the port fixed when the core was built
  (`CONFIG_SCCB_HARDWARE_I2C_PORT1`, so I2C port 1). The sensors therefore use port 0 (`Wire`).
  `spectacles_sensors.h` picks the other port at compile time from that setting, so it stays correct if a core release flips it.
- **Task.** Sensors run in their own FreeRTOS task pinned to core 1 (Wi-Fi and the network stack run on core 0),
  priority 6 (just above the HTTP server tasks at 5) so sampling stays regular while frames are JPEG-encoded.
  The task polls each sensor's data-ready flag every 10 ms and only reads a range that is ready, so it never waits on a measurement.
- **Sensor log lines carry no digits**: the laptop parser reads any number in a non-JSON line as a front distance.
  The older boot lines still do (the banner `Member 1` reads as 1 cm, the `[READY]` URLs as 192 cm), so the app can
  see one false reading if it is already listening when the board resets.
- **I2C drivers.** The camera (SCCB) and `Wire` both use ESP-IDF's new `i2c_master` driver in esp32 core 4.0.0,
  so the legacy/new driver conflict abort cannot happen (checked: no legacy I2C driver symbols in the linked firmware).
