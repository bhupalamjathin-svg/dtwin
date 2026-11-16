/*
  Vyuha machine board (Arduino Uno + DHT11 + MG90S servo + 16x2 I2C LCD + LEDs + push button)

  Talks to the laptop over the USB cable (115200 baud). scripts/arduino_bridge.py on the laptop
  passes readings to the backend and sends back what the machine should do.

  Board -> laptop, one JSON line:
    {"t":27.4,"h":61.0}      temperature (C) and humidity (%), every 2 s
    {"btn":1}                stop button pressed (emergency stop)
    {"btn":0}                stop button pressed again (asks to reset the stop)
  Laptop -> board, one word per line (sent every half second):
    RUN | WARN | ALARM | STOP

  The board protects the machine by itself, without the laptop:
    - the button stops the motor at once
    - above TEMP_LIMIT the motor stops (overheat)
    - with no message from the laptop for 5 s it shows NO LINK and keeps the last safe state

  Libraries (Arduino IDE > Tools > Manage Libraries):
    "DHT sensor library" by Adafruit (also installs "Adafruit Unified Sensor")
    "LiquidCrystal I2C" by Frank de Brabander
*/
#include <Wire.h>
#include <Servo.h>
#include <DHT.h>
#include <LiquidCrystal_I2C.h>

// ---------- pins: change these to match the wiring ----------
const uint8_t PIN_DHT    = 2;    // DHT11 data
const uint8_t PIN_SERVO  = 9;    // servo signal (orange wire)
const uint8_t PIN_GREEN  = 6;    // green LED (through a 220 ohm resistor)
const uint8_t PIN_RED    = 5;    // red LED
const uint8_t PIN_WHITE  = 7;    // white LED: link to the laptop
const uint8_t PIN_BUTTON = 4;    // push button to GND (uses the internal pull-up)
#define DHT_TYPE DHT11           // change to DHT22 if it is the white sensor
// LCD: SDA -> A4, SCL -> A5, VCC -> 5V, GND -> GND. Address is found automatically (0x27 or 0x3F).

const float TEMP_LIMIT = 45.0;   // board stops the motor above this temperature
// -------------------------------------------------------------

DHT dht(PIN_DHT, DHT_TYPE);
Servo servo;
LiquidCrystal_I2C *lcd = nullptr;

enum Mode { RUN, WARN, ALARM, STOP };
Mode cmd = RUN;                  // what the laptop asks for
bool buttonStop = false;         // latched by the button
bool heatStop = false;           // latched by overheating, clears 3 C below the limit
unsigned long lastCmdMs = 0, lastDhtMs = 0, lastStepMs = 0, lastBlinkMs = 0, lastBtnMs = 0;
float tempC = NAN, hum = NAN;
int angle = 90, dir = 1;
bool blink = false, lastBtn = HIGH;
char line1[17] = "", line2[17] = "";
String rx;

uint8_t findLcd() {
  const uint8_t addrs[] = {0x27, 0x3F, 0x20, 0x26};
  for (uint8_t a : addrs) { Wire.beginTransmission(a); if (Wire.endTransmission() == 0) return a; }
  return 0;
}

void lcdShow(const char *a, const char *b) {
  if (!lcd) return;
  if (strncmp(a, line1, 16)) { strncpy(line1, a, 16); lcd->setCursor(0, 0); lcd->print(a); for (int i = strlen(a); i < 16; i++) lcd->print(' '); }
  if (strncmp(b, line2, 16)) { strncpy(line2, b, 16); lcd->setCursor(0, 1); lcd->print(b); for (int i = strlen(b); i < 16; i++) lcd->print(' '); }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_GREEN, OUTPUT); pinMode(PIN_RED, OUTPUT); pinMode(PIN_WHITE, OUTPUT);
  pinMode(PIN_BUTTON, INPUT_PULLUP);
  dht.begin();
  servo.attach(PIN_SERVO); servo.write(angle);
  Wire.begin();
  uint8_t a = findLcd();
  if (a) { lcd = new LiquidCrystal_I2C(a, 16, 2); lcd->init(); lcd->backlight(); lcdShow("VYUHA twin", "starting..."); }
  lastCmdMs = millis();
}

void readSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      rx.trim();
      if (rx == "RUN") cmd = RUN; else if (rx == "WARN") cmd = WARN;
      else if (rx == "ALARM") cmd = ALARM; else if (rx == "STOP") cmd = STOP;
      if (rx.length()) lastCmdMs = millis();
      rx = "";
    } else if (rx.length() < 20) rx += c;
  }
}

void readButton() {
  bool b = digitalRead(PIN_BUTTON);
  if (b != lastBtn && millis() - lastBtnMs > 60) {
    lastBtnMs = millis(); lastBtn = b;
    if (b == LOW) {                                   // pressed
      buttonStop = !buttonStop;
      Serial.print(F("{\"btn\":")); Serial.print(buttonStop ? 1 : 0); Serial.println(F("}"));
    }
  }
}

void readDht() {
  if (millis() - lastDhtMs < 2000) return;
  lastDhtMs = millis();
  float t = dht.readTemperature(), h = dht.readHumidity();
  if (!isnan(t)) tempC = t;
  if (!isnan(h)) hum = h;
  if (!isnan(tempC)) {
    if (tempC > TEMP_LIMIT) heatStop = true;
    else if (tempC < TEMP_LIMIT - 3) heatStop = false;
    Serial.print(F("{\"t\":")); Serial.print(tempC, 1);
    Serial.print(F(",\"h\":")); Serial.print(isnan(hum) ? 0 : hum, 1);
    Serial.print(F(",\"heat\":")); Serial.print(heatStop ? 1 : 0); Serial.println(F("}"));
  }
}

void loop() {
  readSerial(); readButton(); readDht();
  unsigned long now = millis();
  bool link = now - lastCmdMs < 5000;
  if (now - lastBlinkMs > 400) { lastBlinkMs = now; blink = !blink; }

  Mode m = (buttonStop || heatStop || cmd == STOP) ? STOP : cmd;

  // motor: sweep speed shows the speed limit; STOP holds still
  unsigned stepMs = m == RUN ? 12 : m == WARN ? 25 : 45;
  if (m != STOP && now - lastStepMs >= stepMs) {
    lastStepMs = now;
    angle += dir * 2;
    if (angle >= 170 || angle <= 10) dir = -dir;
    servo.write(angle);
  }

  // lights
  digitalWrite(PIN_GREEN, m == RUN || (m == WARN && blink));
  digitalWrite(PIN_RED, m == STOP || (m == ALARM && blink));
  digitalWrite(PIN_WHITE, link ? HIGH : blink);

  // display
  char a[17], b[17];
  if (isnan(tempC)) snprintf(a, sizeof a, "T: --  H: --");
  else snprintf(a, sizeof a, "T:%d.%dC H:%d%%", (int)tempC, abs((int)(tempC * 10)) % 10, (int)hum);
  const char *s = buttonStop ? "STOP: BUTTON" : heatStop ? "STOP: OVERHEAT" : cmd == STOP ? "STOP: HAZARD"
                : !link ? "RUNNING NO LINK" : m == RUN ? "RUNNING" : m == WARN ? "WARNING SLOWED" : "ALARM SLOWED";
  snprintf(b, sizeof b, "%s", s);
  lcdShow(a, b);
}
