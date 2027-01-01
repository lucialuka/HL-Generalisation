// USB-powered, two-channel RC test fixture for an Arduino Uno R3.
#include <Arduino.h>
#include <stdio.h>
#include <string.h>

constexpr uint8_t PWM[] = {9, 10};
constexpr uint8_t SENSE_PINS[] = {A0, A1};
constexpr uint8_t LINK = 2, LAG = 3, LOAD = 4, STOP = 7;
constexpr uint32_t PERIOD_US = 20000, WATCHDOG_US = 120000;
constexpr uint8_t DELAY_TICKS = 10, HISTORY = DELAY_TICKS + 1;
constexpr uint16_t LIMIT_ADC = 961;

bool armed = false;
bool hasSample = false;
bool consumed = false;
uint32_t nextSample = 0, lastSample = 0, lastCommand = 0, sequence = 0;
uint8_t history[HISTORY][2] = {};
uint8_t output[2] = {};
uint8_t sampleFlags = 0;
char line[64] = {};
size_t length = 0;
bool discardLine = false;

void drive(uint8_t a, uint8_t b) {
  output[0] = a;
  output[1] = b;
  analogWrite(PWM[0], a);
  analogWrite(PWM[1], b);
}

void stop(const __FlashStringHelper* reason) {
  armed = false;
  drive(0, 0);
  if (reason) {
    Serial.print(F("E "));
    Serial.println(reason);
  }
}

uint8_t flags() {
  return (digitalRead(LINK) == LOW ? 1 : 0)
       | (digitalRead(LAG) == LOW ? 2 : 0)
       | (digitalRead(LOAD) == LOW ? 4 : 0);
}

void command(const char* text) {
  if (!strcmp(text, "HELLO")) {
    Serial.println(F("READY 1 20000"));
    return;
  }
  if (!strcmp(text, "STOP")) {
    stop(nullptr);
    Serial.println(F("STOPPED"));
    return;
  }
  if (!strcmp(text, "ARM")) {
    if (armed || digitalRead(STOP) == LOW) {
      Serial.println(F("E arm-refused"));
      return;
    }
    memset(history, 0, sizeof(history));
    sequence = 0;
    hasSample = false;
    drive(0, 0);
    nextSample = lastCommand = micros();
    armed = true;
    Serial.println(F("ARMED"));
    return;
  }

  unsigned long requested;
  unsigned int a, b;
  char extra;
  if (sscanf(text, "SET %lu %u %u %c", &requested, &a, &b, &extra) != 3) return;
  if (!armed || !hasSample || consumed || a > 255 || b > 255 || requested != sequence - 1) return;
  lastCommand = micros();
  consumed = true;
  uint8_t slot = requested % HISTORY;
  history[slot][0] = a;
  history[slot][1] = b;
  uint8_t delay = sampleFlags & 2 ? DELAY_TICKS : 0;
  if (requested < delay) {
    drive(0, 0);
  } else {
    uint8_t selected = (requested - delay) % HISTORY;
    drive(history[selected][0], history[selected][1]);
  }
  Serial.print(F("A "));
  Serial.print(requested);
  Serial.print(' ');
  Serial.print(lastCommand - lastSample);
  Serial.print(' ');
  Serial.print(output[0]);
  Serial.print(' ');
  Serial.println(output[1]);
}

void setup() {
  Serial.begin(115200);
  pinMode(PWM[0], OUTPUT);
  pinMode(PWM[1], OUTPUT);
  pinMode(LINK, INPUT_PULLUP);
  pinMode(LAG, INPUT_PULLUP);
  pinMode(LOAD, INPUT_PULLUP);
  pinMode(STOP, INPUT_PULLUP);
  drive(0, 0);
}

void loop() {
  uint32_t now = micros();
  if (armed && digitalRead(STOP) == LOW) stop(F("manual-stop"));
  if (armed && now - lastCommand > WATCHDOG_US) stop(F("watchdog"));
  if (armed && int32_t(now - nextSample) >= 0) {
    if (uint32_t(now - nextSample) >= PERIOD_US) {
      stop(F("clock-overrun"));
      return;
    }
    uint16_t v0 = analogRead(SENSE_PINS[0]), v1 = analogRead(SENSE_PINS[1]);
    if (v0 >= LIMIT_ADC || v1 >= LIMIT_ADC) {
      stop(F("voltage-limit"));
      return;
    }
    lastSample = now;
    nextSample += PERIOD_US;
    sampleFlags = flags();
    hasSample = true;
    consumed = false;
    Serial.print(F("S "));
    Serial.print(sequence++);
    Serial.print(' ');
    Serial.print(now);
    Serial.print(' ');
    Serial.print(sampleFlags);
    Serial.print(' ');
    Serial.print(v0);
    Serial.print(' ');
    Serial.println(v1);
  }
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\n') {
      if (!discardLine) {
        line[length] = '\0';
        command(line);
      }
      length = 0;
      discardLine = false;
    } else if (c != '\r') {
      if (length < sizeof(line) - 1 && !discardLine) line[length++] = c;
      else discardLine = true;
    }
  }
}
