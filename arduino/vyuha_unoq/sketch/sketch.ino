/*
  Vyuha machine board for the Arduino UNO Q  (MCU side, runs on the STM32)
  DHT11 + motor (servo or DC motor/fan) + 16x2 I2C LCD + green/red/white LEDs + push button

  Two halves: this sketch (pins) and python/main.py (Linux side, talks to the laptop). Bridge:
    MCU -> Linux   notify("reading", temp_c, humidity, heat)   every 2 s
                   notify("button", 1 = stop pressed, 0 = pressed again / reset)
                   notify("log", text)                          shown in the App Lab console
    Linux -> MCU   set_mode(0 RUN | 1 WARN | 2 ALARM | 3 STOP)   every half second
                   set_pins(green, red, white, motor, motor_kind 0 servo | 1 DC)   pins found by
                                                                 scripts/find_pins_unoq.py
                   test_pin(pin, 0 off | 1 steady ON | 2 servo pulses)   used by that script

  Behaviour (laptop or power bank):
    below TEMP_HOT      green ON, motor running            LCD RUNNING / RUNNING OFFLINE
    TEMP_HOT or more    red ON, motor stopped              LCD HOT: FAN STOPPED
    button              red ON, motor stopped              LCD STOP: BUTTON
    laptop: hand / fire / smoke     red ON, motor stopped  LCD STOP: HAZARD
    laptop: ML warning / alarm      red blinking, motor slowed
    white LED: steady = laptop connected, blinking = on its own

  Library (App Lab: book icon): "Servo" (1.3.0 or newer). If it will not compile, set USE_SERVO_LIB 0.
*/
#include <Arduino_RouterBridge.h>
#include <Wire.h>

#define USE_SERVO_LIB 1

#if USE_SERVO_LIB
#include <Servo.h>
Servo servo;
#endif

// ---------- default pins (the pin finder script replaces these at run time) ----------
const uint8_t PIN_DHT    = 2;
const uint8_t PIN_BUTTON = 4;    // to GND, internal pull-up
int PIN_GREEN = 6;
int PIN_RED   = 5;
int PIN_WHITE = 7;
int PIN_MOTOR = 9;
int MOTOR_KIND = 0;              // 0 = servo (signal wire), 1 = DC motor/fan switched by the pin (driver/transistor)
const float TEMP_HOT   = 30.0;   // at or above: motor stops, red LED on
const float TEMP_LIMIT = 45.0;   // hard overheat stop
// --------------------------------------------------------------------------------------

bool bridgeUp = false;
String early = "";
void say(const String &s) {
  if (bridgeUp) Bridge.notify("log", s);
  else early += (early.length() ? " | " : "") + s;
}

// ---------- LCD: built-in driver for the 16x2 LCD with a PCF8574 I2C backpack ----------
class LcdI2C {
  TwoWire *bus; uint8_t addr, bl = 0x08;
  void out(uint8_t d) { bus->beginTransmission(addr); bus->write(d | bl); bus->endTransmission(); }
  void nib(uint8_t d) { out(d); out(d | 0x04); delayMicroseconds(1); out(d & ~0x04); delayMicroseconds(60); }
  void send(uint8_t v, uint8_t rs) { nib((v & 0xF0) | rs); nib(((v << 4) & 0xF0) | rs); }
public:
  LcdI2C(TwoWire *b, uint8_t a) : bus(b), addr(a) {}
  void init() {
    delay(50); out(0);
    nib(0x30); delay(5); nib(0x30); delay(5); nib(0x30); delayMicroseconds(150); nib(0x20);
    send(0x28, 0); send(0x0C, 0); send(0x01, 0); delay(2); send(0x06, 0);
  }
  void setCursor(uint8_t c, uint8_t r) { send(0x80 | (c + (r ? 0x40 : 0)), 0); }
  void print(char c) { send((uint8_t)c, 0x01); }
  void print(const char *t) { while (*t) print(*t++); }
};
LcdI2C *lcd = nullptr;
char line1[17] = "", line2[17] = "";

uint8_t scanBus(TwoWire &w, const char *name) {
  w.begin();
  uint8_t found = 0;
  String seen = "";
  for (uint8_t a = 0x08; a < 0x78; a++) {
    w.beginTransmission(a);
    if (w.endTransmission() == 0) {
      seen += " 0x" + String(a, HEX);
      if (!found && ((a >= 0x20 && a <= 0x27) || (a >= 0x38 && a <= 0x3F))) found = a;
    }
  }
  say(String("I2C ") + name + ":" + (seen.length() ? seen : String(" nothing")));
  return found;
}

bool pulledUp(uint8_t sda, uint8_t scl) {
  pinMode(sda, INPUT); pinMode(scl, INPUT);
  delay(2);
  return digitalRead(sda) == HIGH && digitalRead(scl) == HIGH;
}

void findLcd() {   // UNO Q: A4/A5 (18/19) is Wire2; SDA/SCL next to AREF (20/21) is Wire
  struct { TwoWire *w; const char *name; uint8_t sda, scl; } buses[] = {
    {&Wire2, "A4/A5", 18, 19}, {&Wire, "SDA/SCL pins", 20, 21} };
  for (auto &b : buses) {
    if (!pulledUp(b.sda, b.scl)) { say(String("I2C ") + b.name + ": nothing connected"); continue; }
    uint8_t a = scanBus(*b.w, b.name);
    if (a) {
      lcd = new LcdI2C(b.w, a); lcd->init();
      line1[0] = line2[0] = 0;
      say(String("LCD found at 0x") + String(a, HEX) + " on " + b.name);
      return;
    }
  }
  say("No LCD found: check SDA/SCL wires, VCC and GND");
}

void lcdShow(const char *a, const char *b) {
  if (!lcd) return;
  if (strncmp(a, line1, 16)) { strncpy(line1, a, 16); lcd->setCursor(0, 0); lcd->print(a); for (int i = strlen(a); i < 16; i++) lcd->print(' '); }
  if (strncmp(b, line2, 16)) { strncpy(line2, b, 16); lcd->setCursor(0, 1); lcd->print(b); for (int i = strlen(b); i < 16; i++) lcd->print(' '); }
}

// ---------- DHT11: direct read, interrupts held off for the 4 ms transfer ----------
uint32_t level(bool lv, uint32_t limit = 20000) {
  uint32_t n = 0;
  while (digitalRead(PIN_DHT) == lv) if (++n >= limit) return 0;
  return n ? n : 1;
}

int dhtRead(float &t, int &h) {    // 0 ok, 1 no answer, 2 data cut off, 3 checksum
  uint8_t d[5] = {0, 0, 0, 0, 0};
  pinMode(PIN_DHT, OUTPUT);
  digitalWrite(PIN_DHT, LOW);
  delay(20);
  digitalWrite(PIN_DHT, HIGH);
  pinMode(PIN_DHT, INPUT_PULLUP);
  noInterrupts();
  int err = 0;
  if (!level(HIGH, 5000) || !level(LOW) || !level(HIGH)) err = 1;
  for (int i = 0; i < 40 && !err; i++) {
    uint32_t lo = level(LOW), hi = level(HIGH);
    if (!lo || (!hi && i < 39)) { err = 2; break; }
    if (hi > lo) d[i / 8] |= 0x80 >> (i % 8);
  }
  interrupts();
  if (err) return err;
  if ((uint8_t)(d[0] + d[1] + d[2] + d[3]) != d[4]) return 3;
  h = d[0];
  t = d[2] + (d[3] & 0x0F) * 0.1f;
  if (d[3] & 0x80) t = -t;
  return 0;
}

// ---------- state ----------
enum Mode { RUN, WARN, ALARM, STOP };
volatile int cmd = RUN;
volatile unsigned long lastCmdMs = 0;
bool everLinked = false;
bool buttonStop = false, heatStop = false, hotStop = false, buttonOk = true, lastBtn = HIGH, blink = false;
bool motorOn = false;
unsigned long lastDhtMs = 0, lastStepMs = 0, lastBlinkMs = 0, lastBtnMs = 0, lastPulseUs = 0, lastLcdScan = 0;
float tempC = NAN; float hum = NAN;
int angle = 90, dir = 1, dhtFails = 0, dhtOk = 0;
uint8_t tick = 0;
volatile int testPin = -1, testKind = 0;
volatile bool pinsChanged = false;
volatile int newPins[5];

bool set_mode(int m) {
  if (m >= RUN && m <= STOP) cmd = m;
  lastCmdMs = millis();
  everLinked = true;
  return true;
}

bool test_pin(int pin, int kind) {          // from the pin finder script, through main.py
  testPin = kind ? pin : -1;
  testKind = kind;
  lastCmdMs = millis();
  return true;
}

bool set_pins(int g, int r, int w, int m, int kind) {
  newPins[0] = g; newPins[1] = r; newPins[2] = w; newPins[3] = m; newPins[4] = kind;
  pinsChanged = true;
  return true;
}

// ---------- motor ----------
void motorOff() {
#if USE_SERVO_LIB
  if (MOTOR_KIND == 0 && motorOn) servo.detach();
#endif
  pinMode(PIN_MOTOR, OUTPUT); digitalWrite(PIN_MOTOR, LOW);
  motorOn = false;
}

void motorStart() {
  pinMode(PIN_MOTOR, OUTPUT);
#if USE_SERVO_LIB
  if (MOTOR_KIND == 0) { servo.attach(PIN_MOTOR); servo.write(angle); }
#endif
  motorOn = true;
}

// servo: sweep (a 360-degree servo spins); slower sweep = speed limited
// DC motor: ON at RUN; switched on/off in short bursts when speed limited
void motorRun(int m, unsigned long now) {
  if (m == STOP) { if (motorOn) motorOff(); return; }
  if (!motorOn) motorStart();
  if (MOTOR_KIND == 1) {
    bool on = m == RUN || (now % 100) < (m == WARN ? 60 : 35);
    digitalWrite(PIN_MOTOR, on);
    return;
  }
  unsigned stepMs = m == RUN ? 12 : m == WARN ? 25 : 45;
  if (now - lastStepMs >= stepMs) {
    lastStepMs = now;
    angle += dir * 2;
    if (angle >= 170 || angle <= 10) dir = -dir;
#if USE_SERVO_LIB
    servo.write(angle);
#endif
  }
#if !USE_SERVO_LIB
  if (micros() - lastPulseUs >= 20000) {
    lastPulseUs = micros();
    digitalWrite(PIN_MOTOR, HIGH); delayMicroseconds(map(angle, 0, 180, 500, 2400)); digitalWrite(PIN_MOTOR, LOW);
  }
#endif
}

void applyPins() {
  pinsChanged = false;
  motorOff();
  digitalWrite(PIN_GREEN, LOW); digitalWrite(PIN_RED, LOW); digitalWrite(PIN_WHITE, LOW);
  PIN_GREEN = newPins[0]; PIN_RED = newPins[1]; PIN_WHITE = newPins[2]; PIN_MOTOR = newPins[3]; MOTOR_KIND = newPins[4];
  pinMode(PIN_GREEN, OUTPUT); pinMode(PIN_RED, OUTPUT); pinMode(PIN_WHITE, OUTPUT); pinMode(PIN_MOTOR, OUTPUT);
  say(String("Pins: green D") + PIN_GREEN + ", red D" + PIN_RED + ", white D" + PIN_WHITE +
      ", motor D" + PIN_MOTOR + (MOTOR_KIND ? " (DC)" : " (servo)"));
}

// pin test: everything else off, the chosen pin ON or sending servo pulses
int lastTestPin = -1;
void runTest(unsigned long now) {
  if (motorOn) motorOff();
  if (lastTestPin != testPin) {
    if (lastTestPin >= 0) { digitalWrite(lastTestPin, LOW); pinMode(lastTestPin, INPUT); }
    digitalWrite(PIN_GREEN, LOW); digitalWrite(PIN_RED, LOW); digitalWrite(PIN_WHITE, LOW);
    lastTestPin = testPin;
    if (testPin >= 0) pinMode(testPin, OUTPUT);
    else { pinMode(PIN_GREEN, OUTPUT); pinMode(PIN_RED, OUTPUT); pinMode(PIN_WHITE, OUTPUT); }   // test over
  }
  if (testPin < 0) return;
  char a[17];
  snprintf(a, sizeof a, "TEST pin %d", testPin);
  lcdShow(a, testKind == 2 ? "servo pulses" : "steady ON");
  if (testKind == 1) { digitalWrite(testPin, HIGH); return; }
  if (micros() - lastPulseUs >= 20000) {                 // servo pulses sweeping 0.6-2.4 ms
    lastPulseUs = micros();
    int us = 600 + (int)((now / 20) % 90) * 20;
    digitalWrite(testPin, HIGH); delayMicroseconds(us); digitalWrite(testPin, LOW);
  }
}

void setup() {
  pinMode(PIN_GREEN, OUTPUT); pinMode(PIN_RED, OUTPUT); pinMode(PIN_WHITE, OUTPUT);
  pinMode(PIN_BUTTON, INPUT_PULLUP);
  pinMode(PIN_DHT, INPUT_PULLUP);
  delay(20);
  if (digitalRead(PIN_BUTTON) == LOW) { buttonOk = false; pinMode(PIN_BUTTON, INPUT); }
  findLcd();
  lastLcdScan = millis();
  lcdShow("VYUHA twin", "Linux booting..");
  Bridge.begin();
  Bridge.provide_safe("set_mode", set_mode);
  Bridge.provide_safe("test_pin", test_pin);
  Bridge.provide_safe("set_pins", set_pins);
  bridgeUp = true;
  delay(1500);
  say("Vyuha sketch running");
  if (early.length()) say(early);
}

void readButton() {
  if (!buttonOk) return;
  bool b = digitalRead(PIN_BUTTON);
  if (b != lastBtn && millis() - lastBtnMs > 60) {
    lastBtnMs = millis(); lastBtn = b;
    if (b == LOW) {
      buttonStop = !buttonStop;
      Bridge.notify("button", buttonStop ? 1 : 0);
    }
  }
}

void readDht() {
  if (millis() - lastDhtMs < 2000) return;
  lastDhtMs = millis();
  float t = 0; int h = 0; int err = dhtRead(t, h);
  if (err == 0) {
    tempC = t; hum = h; dhtFails = 0;
    if (dhtOk++ < 2) say(String("DHT11: ") + String(t, 1) + " C, " + h + " %");
  } else {
    dhtFails++;
    if (dhtFails == 1 || dhtFails % 10 == 0)
      say(String("DHT11 read failed (") + (err == 1 ? "no answer" : err == 2 ? "data cut off" : "checksum") + "), tries: " + dhtFails);
    if (dhtFails >= 5) { tempC = NAN; hum = NAN; }
  }
  if (!isnan(tempC)) {
    if (tempC > TEMP_LIMIT) heatStop = true;
    else if (tempC < TEMP_LIMIT - 3) heatStop = false;
    Bridge.notify("reading", tempC, isnan(hum) ? 0.0f : hum, heatStop ? 1 : 0);
  }
  if (!lcd && millis() - lastLcdScan > 15000) { lastLcdScan = millis(); findLcd(); }
}

void loop() {
  if (pinsChanged) applyPins();
  readButton(); readDht();
  unsigned long now = millis();
  if (testPin >= 0 || lastTestPin >= 0) {          // pin finder running
    runTest(now);
    if (testPin >= 0) return;
  }
  bool link = everLinked && now - lastCmdMs < 5000;
  if (now - lastBlinkMs > 150) { lastBlinkMs = now; blink = !blink; tick++; }

  if (!isnan(tempC)) {
    if (tempC >= TEMP_HOT) hotStop = true;
    else if (tempC < TEMP_HOT - 0.5f) hotStop = false;
  } else hotStop = false;
  int remote = link ? cmd : RUN;
  int m = (buttonStop || heatStop || hotStop || remote == STOP) ? STOP : remote;

  motorRun(m, now);

  bool slow = (tick / 3) % 2;
  digitalWrite(PIN_GREEN, m == RUN);
  digitalWrite(PIN_RED, m == STOP || (m == ALARM && blink) || (m == WARN && slow));
  digitalWrite(PIN_WHITE, link ? HIGH : blink);

  char a[17], b[17];
  if (!isnan(tempC)) { int t10 = (int)lroundf(tempC * 10); snprintf(a, sizeof a, "T:%d.%dC H:%d%%", t10 / 10, abs(t10 % 10), (int)hum); }
  else if (dhtFails) snprintf(a, sizeof a, "DHT11 no data");
  else snprintf(a, sizeof a, "T: --  H: --");
  const char *s = buttonStop ? "STOP: BUTTON" : heatStop ? "STOP: OVERHEAT" : hotStop ? "HOT: FAN STOPPED"
                : remote == STOP ? "STOP: HAZARD"
                : m == RUN ? (link ? "RUNNING" : "RUNNING OFFLINE")
                : m == WARN ? "WARNING SLOWED" : "ALARM SLOWED";
  snprintf(b, sizeof b, "%s", s);
  lcdShow(a, b);
}
