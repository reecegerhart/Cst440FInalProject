/*
  TrigNano - sin, cos and tan from a tiny neural network, run with TensorFlow Lite for Micro

  The model is a 1 -> 64 (ReLU) -> 2 network: angle in radians in, [sin, cos] out. It is loaded
  straight from model_data.h (the .tflite file as a C array) by the ArduTFLite library, which
  runs on top of Chirale_TensorFlowLite. Needs a 32-bit board such as the Nano 33 BLE.

  Use: open the Serial Monitor at 115200 baud, set the line ending to "Newline", and type an
  angle in degrees (for example 45, 89, 270, -30). tan(x) = predicted sin / predicted cos.

  Extra commands (used by nanocollect.py, to gather information for the report):
    info        board and model details
    bench       time 1000 inferences
    csv <deg>   one machine-readable line: DATA,deg,wrapped_rad,sin,cos,true_sin,true_cos,us
*/
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <ArduTFLite.h>
#include "model_data.h"

// Working memory for TFLite. If modelInit() fails, increase this; if it works, you can try less.
constexpr int TENSOR_ARENA_SIZE = 4 * 1024;
alignas(16) byte tensorArena[TENSOR_ARENA_SIZE];
bool modelReady = false;

const double TWO_PI_D = 2.0 * M_PI;
const double TAN_EPS = 1e-6;   // |cos| below this -> tan undefined (exactly 90/270 degrees)

// ---- display helpers (kept free of TensorFlow so they are easy to test) ----
// Right-align a number in a field of the given width.
String pad(double v, int decimals, int width) {
  String s = String(v, decimals);
  while ((int)s.length() < width) s = " " + s;
  return s;
}

String padText(const char* text, int width) {
  String s = String(text);
  while ((int)s.length() < width) s = " " + s;
  return s;
}

// 45 -> "45", 12.5 -> "12.5"
String trimmed(double v) {
  String s = String(v, 4);
  while (s.endsWith("0")) s.remove(s.length() - 1);
  if (s.endsWith(".")) s.remove(s.length() - 1);
  return s;
}

// tan = sin / cos; returns false when cos is ~0 (tan undefined)
bool tanFrom(double s, double c, double* out) {
  if (fabs(c) < TAN_EPS) return false;
  *out = s / c;
  return true;
}

// Per-value accuracy in percent. sin/cos: 1 - error/2. tan: 1 - error/|actual| (floored at 0).
bool accuracyPct(bool isTan, double model_v, double actual_v, double* out) {
  double err = fabs(model_v - actual_v);
  if (isTan) {
    if (fabs(actual_v) < 1e-12) return false;
    *out = max(0.0, (1.0 - err / fabs(actual_v)) * 100.0);
  } else {
    *out = (1.0 - err / 2.0) * 100.0;
  }
  return true;
}

void printRow(const char* name, bool haveModel, double m, bool haveActual, double a, bool isTan) {
  Serial.print("  ");
  Serial.print(name);
  Serial.print("   ");
  Serial.print(haveModel ? pad(m, 4, 9) : padText("n/a", 9));
  Serial.print(" ");
  Serial.print(haveActual ? pad(a, 4, 9) : padText("n/a", 9));
  Serial.print(" ");
  double acc;
  if (haveModel && haveActual) {
    Serial.print(pad(fabs(m - a), 4, 9));
    Serial.print(" ");
    if (accuracyPct(isTan, m, a, &acc)) {
      Serial.print(pad(acc, 2, 9));
      Serial.println("%");
    } else {
      Serial.println(padText("n/a", 10));
    }
  } else {
    Serial.print(padText("n/a", 9));
    Serial.print(" ");
    Serial.println(padText("n/a", 10));
  }
}

void showResult(double angleDeg, double wrapped, bool wasWrapped,
                double pSin, double pCos, double tSin, double tCos) {
  double pTan = 0, tTan = 0;
  bool havePTan = tanFrom(pSin, pCos, &pTan);
  bool haveTTan = tanFrom(tSin, tCos, &tTan);

  Serial.println();
  Serial.print("  ");
  Serial.print(trimmed(angleDeg));
  Serial.print(" deg");
  if (wasWrapped) {
    Serial.print("  (wrapped to ");
    Serial.print(String(wrapped * 180.0 / M_PI, 1));
    Serial.print(" deg)");
  }
  Serial.println();
  Serial.print("        ");
  Serial.print(padText("model", 9));  Serial.print(" ");
  Serial.print(padText("actual", 9)); Serial.print(" ");
  Serial.print(padText("error", 9));  Serial.print(" ");
  Serial.println(padText("accuracy", 10));
  printRow("sin", true, pSin, true, tSin, false);
  printRow("cos", true, pCos, true, tCos, false);
  printRow("tan", havePTan, pTan, haveTTan, tTan, true);
  Serial.println();
}
// ---- end display helpers ----

// Run the network: x = angle in radians (0..2*pi) -> sin and cos
void predict(float x, double* outSin, double* outCos) {
  modelSetInput(x, 0);
  if (!modelRunInference()) {
    *outSin = NAN;
    *outCos = NAN;
    return;
  }
  *outSin = modelGetOutput(0);
  *outCos = modelGetOutput(1);
}

// Convert degrees to the 0..2*pi range the model saw in training.
double wrapAngle(double angleDeg, double* rad) {
  *rad = angleDeg * M_PI / 180.0;
  double wrapped = fmod(*rad, TWO_PI_D);
  if (wrapped < 0) wrapped += TWO_PI_D;
  return wrapped;
}

// ---- machine-readable commands (for nano_collect.py) ----
void printInfo() {
  Serial.print("INFO model_bytes=");   Serial.println(String((double)g_model_len, 0));
  Serial.print("INFO arena_bytes=");   Serial.println(String((double)TENSOR_ARENA_SIZE, 0));
  Serial.print("INFO float_bytes=");   Serial.println(String((double)sizeof(float), 0));
  Serial.print("INFO double_bytes=");  Serial.println(String((double)sizeof(double), 0));
#if defined(F_CPU)
  Serial.print("INFO cpu_hz=");        Serial.println(String((double)F_CPU, 0));
#endif
#if defined(ARDUINO_ARDUINO_NANO33BLE)
  Serial.println("INFO board=Arduino Nano 33 BLE");
#elif defined(ARDUINO_ARCH_NRF52840)
  Serial.println("INFO board=nRF52840 based board");
#else
  Serial.println("INFO board=unknown");
#endif
  Serial.print("INFO build=");         Serial.print(__DATE__); Serial.print(" "); Serial.println(__TIME__);
  Serial.println("INFO end");
}

void runBench() {
  const int N = 1000;
  volatile double sink = 0;
  double s, c;
  unsigned long t0 = micros();
  for (int k = 0; k < N; k++) {
    predict((float)(k * (TWO_PI_D / N)), &s, &c);
    sink = sink + s + c;                          // stops the compiler removing the loop
  }
  unsigned long total = micros() - t0;
  Serial.print("BENCH calls=");   Serial.print(String((double)N, 0));
  Serial.print(" total_us=");     Serial.print(String((double)total, 0));
  Serial.print(" avg_us=");       Serial.println(String((double)total / N, 3));
}

// csv <deg>  ->  DATA,deg,wrapped_rad,pred_sin,pred_cos,true_sin,true_cos,inference_us
void runCsv(double angleDeg) {
  double rad;
  double wrapped = wrapAngle(angleDeg, &rad);
  double pSin, pCos;
  unsigned long t0 = micros();
  predict((float)wrapped, &pSin, &pCos);
  unsigned long us = micros() - t0;
  Serial.print("DATA,");
  Serial.print(String(angleDeg, 6));  Serial.print(",");
  Serial.print(String(wrapped, 9));   Serial.print(",");
  Serial.print(String(pSin, 9));      Serial.print(",");
  Serial.print(String(pCos, 9));      Serial.print(",");
  Serial.print(String(sin(wrapped), 9)); Serial.print(",");
  Serial.print(String(cos(wrapped), 9)); Serial.print(",");
  Serial.println(String((double)us, 0));
}

void setup() {
  Serial.begin(115200);
  unsigned long start = millis();
  while (!Serial && millis() - start < 5000) {}   // wait for the Serial Monitor (max 5 s)
  modelReady = modelInit(g_model, tensorArena, TENSOR_ARENA_SIZE);
  Serial.println();
  if (!modelReady) {
    Serial.println("Model failed to load. Try a bigger TENSOR_ARENA_SIZE.");
    while (true) {}
  }
  Serial.println("Trig model: sin, cos and tan   (enter an angle in degrees)");
  Serial.print("\nAngle (degrees): ");
}

void loop() {
  if (!Serial.available()) return;

  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;      // ignore the empty half of a CR+LF line ending

  const char* text = line.c_str();
  if (strcmp(text, "info") == 0)  { printInfo(); return; }
  if (strcmp(text, "bench") == 0) { runBench();  return; }
  if (strncmp(text, "csv ", 4) == 0) { runCsv(strtod(text + 4, nullptr)); return; }

  Serial.println(line);
  char* endPtr = nullptr;
  double angleDeg = strtod(text, &endPtr);
  if (endPtr == text || *endPtr != '\0') {
    Serial.println("Invalid input. Please enter a number.");
    Serial.print("\nAngle (degrees): ");
    return;
  }

  // The model only saw 0..2*pi, so wrap any angle into that range first.
  double rad;
  double wrapped = wrapAngle(angleDeg, &rad);

  double pSin, pCos;
  predict((float)wrapped, &pSin, &pCos);

  showResult(angleDeg, wrapped, wrapped != rad, pSin, pCos, sin(wrapped), cos(wrapped));
  Serial.print("Angle (degrees): ");
}