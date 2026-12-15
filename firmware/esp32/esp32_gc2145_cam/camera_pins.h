#pragma once

// Select ONLY ONE camera board model in esp32_gc2145_cam.ino before compiling.

#if defined(CAMERA_MODEL_AI_THINKER)
  #define PWDN_GPIO_NUM     32
  #define RESET_GPIO_NUM    -1
  #define XCLK_GPIO_NUM      0
  #define SIOD_GPIO_NUM     26
  #define SIOC_GPIO_NUM     27

  #define Y9_GPIO_NUM       35
  #define Y8_GPIO_NUM       34
  #define Y7_GPIO_NUM       39
  #define Y6_GPIO_NUM       36
  #define Y5_GPIO_NUM       21
  #define Y4_GPIO_NUM       19
  #define Y3_GPIO_NUM       18
  #define Y2_GPIO_NUM        5
  #define VSYNC_GPIO_NUM    25
  #define HREF_GPIO_NUM     23
  #define PCLK_GPIO_NUM     22
  #define LED_GPIO_NUM       4  // Onboard flash LED (optional)

#elif defined(CAMERA_MODEL_ESP32S3_EYE)
  // Covers Freenove ESP32-S3-WROOM CAM / ESP32-S3-EYE compatible boards
  #define PWDN_GPIO_NUM     -1
  #define RESET_GPIO_NUM    -1
  #define XCLK_GPIO_NUM     15
  #define SIOD_GPIO_NUM      4
  #define SIOC_GPIO_NUM      5

  #define Y9_GPIO_NUM       16
  #define Y8_GPIO_NUM       17
  #define Y7_GPIO_NUM       18
  #define Y6_GPIO_NUM       12
  #define Y5_GPIO_NUM       10
  #define Y4_GPIO_NUM        8
  #define Y3_GPIO_NUM        9
  #define Y2_GPIO_NUM       11
  #define VSYNC_GPIO_NUM     6
  #define HREF_GPIO_NUM      7
  #define PCLK_GPIO_NUM     13
  #define LED_GPIO_NUM       2

#elif defined(CAMERA_MODEL_XIAO_ESP32S3)
  // Seeed Studio XIAO ESP32S3 Sense
  #define PWDN_GPIO_NUM     -1
  #define RESET_GPIO_NUM    -1
  #define XCLK_GPIO_NUM     10
  #define SIOD_GPIO_NUM     40
  #define SIOC_GPIO_NUM     39

  #define Y9_GPIO_NUM       48
  #define Y8_GPIO_NUM       11
  #define Y7_GPIO_NUM       12
  #define Y6_GPIO_NUM       14
  #define Y5_GPIO_NUM       16
  #define Y4_GPIO_NUM       18
  #define Y3_GPIO_NUM       17
  #define Y2_GPIO_NUM       15
  #define VSYNC_GPIO_NUM    38
  #define HREF_GPIO_NUM     47
  #define PCLK_GPIO_NUM     13
  #define LED_GPIO_NUM      21

#elif defined(CAMERA_MODEL_WROVER_KIT)
  #define PWDN_GPIO_NUM     -1
  #define RESET_GPIO_NUM    -1
  #define XCLK_GPIO_NUM     21
  #define SIOD_GPIO_NUM     26
  #define SIOC_GPIO_NUM     27

  #define Y9_GPIO_NUM       35
  #define Y8_GPIO_NUM       34
  #define Y7_GPIO_NUM       39
  #define Y6_GPIO_NUM       36
  #define Y5_GPIO_NUM       19
  #define Y4_GPIO_NUM       18
  #define Y3_GPIO_NUM        5
  #define Y2_GPIO_NUM        4
  #define VSYNC_GPIO_NUM    25
  #define HREF_GPIO_NUM     23
  #define PCLK_GPIO_NUM     22
  #define LED_GPIO_NUM       2

#elif defined(CAMERA_MODEL_CUSTOM)
  // Fill in your board's exact GPIOs if using a custom/other ESP32+GC2145 board
  #define PWDN_GPIO_NUM     -1
  #define RESET_GPIO_NUM    -1
  #define XCLK_GPIO_NUM     -1
  #define SIOD_GPIO_NUM     -1
  #define SIOC_GPIO_NUM     -1

  #define Y9_GPIO_NUM       -1
  #define Y8_GPIO_NUM       -1
  #define Y7_GPIO_NUM       -1
  #define Y6_GPIO_NUM       -1
  #define Y5_GPIO_NUM       -1
  #define Y4_GPIO_NUM       -1
  #define Y3_GPIO_NUM       -1
  #define Y2_GPIO_NUM       -1
  #define VSYNC_GPIO_NUM    -1
  #define HREF_GPIO_NUM     -1
  #define PCLK_GPIO_NUM     -1
  #define LED_GPIO_NUM      -1

#else
  #error "No CAMERA_MODEL_* defined. Uncomment one model in esp32_gc2145_cam.ino."
#endif
