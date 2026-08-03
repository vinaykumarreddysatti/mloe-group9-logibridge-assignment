import argparse
import json
import random
import time
import paho.mqtt.client as mqtt

MQTT_BROKER = "localhost"
MQTT_PORT = 1883

TOPIC_TEMP = "sensor/temperature"
TOPIC_VIB = "sensor/vibration"
TOPIC_DOOR = "sensor/door"

def run_sensor_simulator(anomaly_mode):
    client = mqtt.Client(client_id="ColdChain_SensorSim")
    try:
        client.connect(MQTT_BROKER, MQTT_PORT, 60)
        client.loop_start()
        print(f"[Simulator] Connected to MQTT broker at {MQTT_BROKER}:{MQTT_PORT}")
        print(f"[Simulator] Running in anomaly mode: '{anomaly_mode}'")
    except Exception as e:
        print(f"[Simulator Error] Could not connect to MQTT Broker: {e}")
        return

    temp_drift_accumulator = 0.0
    tick_count = 0

    try:
        while True:
            current_time = time.time()
            timestamp_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(current_time))

            # 1. Temperature Stream (1 Hz)
            base_temp = random.gauss(4.0, 0.3)
            if anomaly_mode in ['temp_drift', 'combined']:
                temp_drift_accumulator += 0.08
                base_temp += temp_drift_accumulator

            client.publish(TOPIC_TEMP, json.dumps({
                "timestamp": timestamp_str,
                "value": round(base_temp, 3),
                "unit": "degC"
            }))

            # 2. Vibration Stream (0.5 Hz - every 2 seconds)
            if tick_count % 2 == 0:
                if anomaly_mode in ['vibration', 'combined']:
                    vib_val = random.gauss(1.2, 0.15)
                else:
                    vib_val = random.gauss(0.45, 0.05)

                client.publish(TOPIC_VIB, json.dumps({
                    "timestamp": timestamp_str,
                    "value": round(vib_val, 3),
                    "unit": "g"
                }))

            # 3. Door Event Stream (Discrete)
            if tick_count > 0 and tick_count % 30 == 0:
                client.publish(TOPIC_DOOR, json.dumps({
                    "timestamp": timestamp_str,
                    "event": random.choice(["OPEN", "CLOSE"])
                }))

            tick_count += 1
            time.sleep(1.0)

    except KeyboardInterrupt:
        print("[Simulator] Stopping simulator...")
        client.loop_stop()
        client.disconnect()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task C1 — Cold-Chain MQTT Sensor Simulator")
    parser.add_argument("--anomaly", choices=["none", "temp_drift", "vibration", "combined"], default="none",
                        help="Anomaly injection mode")
    args = parser.parse_args()
    run_sensor_simulator(args.anomaly)