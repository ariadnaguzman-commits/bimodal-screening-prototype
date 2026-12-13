#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BME280.h>

// Pines (ADC1 del ESP32)
const int PIN_MQ137 = 34;
const int PIN_MQ135 = 35;

const bool USAR_MQ135 = true;

const int MUESTRAS = 20;
const unsigned long INTERVALO_MS = 1000;

Adafruit_BME280 bme;

String bufferEntrada = "";
String eventoPendiente = "";

int leerPromedio(int pin) {
  long suma = 0;
  for (int i = 0; i < MUESTRAS; i++) {
    suma += analogRead(pin);
    delay(5);
  }
  return suma / MUESTRAS;
}

// Lee lo que escribes en el monitor serial. Cada linea es un marcador.
// Ejemplos: F2_1mL_r1   AIRE_1mL_r1   AGUA_5mL_r2   PURGA_ON   PURGA_OFF
void leerSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      bufferEntrada.trim();
      if (bufferEntrada.length() > 0) {
        bufferEntrada.replace(",", "_");
        bufferEntrada.replace(" ", "_");
        eventoPendiente = bufferEntrada;
        Serial.print("# marcador recibido: ");
        Serial.println(eventoPendiente);
      }
      bufferEntrada = "";
    } else if (bufferEntrada.length() < 40) {
      bufferEntrada += c;
    }
  }
}

void setup() {
  Serial.begin(115200);
  delay(500);

  analogReadResolution(12);
  analogSetPinAttenuation(PIN_MQ137, ADC_11db);
  analogSetPinAttenuation(PIN_MQ135, ADC_11db);

  if (!bme.begin(0x76) && !bme.begin(0x77)) {
    Serial.println("No se encontro el BME280, revisa el cableado");
    while (true) delay(10);
  }

  Serial.println("tiempo_s,mq137,mq135,temp_C,humedad_pct,presion_hPa,evento");
}

void loop() {
  leerSerial();

  int mq137 = leerPromedio(PIN_MQ137);
  int mq135 = USAR_MQ135 ? leerPromedio(PIN_MQ135) : -1;

  float temp = bme.readTemperature();
  float hum = bme.readHumidity();
  float pres = bme.readPressure() / 100.0;

  leerSerial();

  Serial.print(millis() / 1000.0, 1);
  Serial.print(",");
  Serial.print(mq137);
  Serial.print(",");
  Serial.print(mq135);
  Serial.print(",");
  Serial.print(temp, 2);
  Serial.print(",");
  Serial.print(hum, 2);
  Serial.print(",");
  Serial.print(pres, 2);
  if (eventoPendiente.length() > 0) {
    Serial.print(",");
    Serial.print(eventoPendiente);
    eventoPendiente = "";
  }
  Serial.println();

  delay(INTERVALO_MS);
}
