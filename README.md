# LogiEdge -- Intelligent Edge AI Platform for Cold-Chain Logistics

An Edge AI pipeline for real-time cold-chain truck monitoring: on-device
sensor simulation, preprocessing, TFLite classification (Normal/Warning/
Critical), Docker deployment, PSI drift monitoring, Ansible OTA, and
three optimised model variants with a full benchmark/Pareto analysis.
Built for the LogiEdge mini-project (AIML ZG535, Modules 1-6).

## Repo layout

```
logibridge/
├── scenario_architecture/   Task A1/A2 -- constraint analysis, architecture diagram
├── hardware/                 Task B1/B2 -- hardware selection, Roofline analysis
├── data_pipeline/             Task C1/C2/C3 -- simulator, preprocessing, MQTT design
├── training/                  Task D1, F1 -- dataset gen, training, PTQ, pruning
├── inference/                  Task D2 -- Dockerised inference microservice
├── monitoring/                 Task E1 -- PSI drift monitoring
├── deployment/                  Task E2/E3 -- Ansible OTA playbook, strategy analysis
├── optimisation/                 Task F2 -- five-metric benchmark, Pareto chart
├── reports/                       Report drafts + the real measured-data appendix
└── demo/                            demo_video_link.txt
```

## Setup

```bash
cd logibridge
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

brew install mosquitto                    # local MQTT broker
/opt/homebrew/opt/mosquitto/sbin/mosquitto -c deployment/mosquitto_local.conf -d
```

For a production-security broker instead of the anonymous local dev one --
TLS on 8883, auth required, and three least-privilege roles (sensors /
inference / ops) enforced by ACL, not just declared:

```bash
cd deployment
SENSORS_MQTT_PASSWORD='...' INFERENCE_MQTT_PASSWORD='...' OPS_MQTT_PASSWORD='...' \
  ./generate_mqtt_credentials.sh
mosquitto -c mosquitto_production.conf
```

Every client (`simulator.py`, `inference_service.py`, `drift_monitor.py`)
picks this up automatically via `MQTT_USERNAME` / `MQTT_PASSWORD` /
`MQTT_TLS_CA` / `MQTT_TLS_INSECURE` env vars (see
`data_pipeline/mqtt_security.py`); with none of those set they behave
exactly as before (plaintext, anonymous, port 1883). Example:

```bash
export MQTT_TLS_CA="$(pwd)/deployment/certs/ca.crt" MQTT_TLS_INSECURE=true
MQTT_USERNAME=logibridge_sensors MQTT_PASSWORD='...' \
  python3 data_pipeline/simulator.py --broker localhost --anomaly none
```

## Running the pipeline end to end

```bash
# 1. Data -> dataset -> model
cd training
python3 generate_dataset.py       # -> dataset_X.npy, dataset_y.npy
python3 train_model.py            # -> models/logibridge_mlp.keras, training_stats.npy
python3 convert_ptq.py            # -> models/model_fp32.tflite, model_int8.tflite
python3 prune_quantise.py         # -> models/model_pruned_int8.tflite

# 2. Benchmark all three variants
cd ../optimisation && python3 benchmark.py    # -> results/benchmark_results.csv, pareto_chart.png

# 3. Drift monitoring reference + offline validation
cd ../monitoring
python3 build_reference_dist.py   # -> reference_dist.json
python3 drift_demo_offline.py     # fast validation of the PSI detect/recover story

# 4. Live system (three terminals)
cd ../data_pipeline && python3 simulator.py --anomaly none --truck-id TRUCK001
cd ../inference && MODEL_PATH=./model.tflite STATS_PATH=../data_pipeline/training_stats.npy \
    TRUCK_ID=TRUCK001 python3 inference_service.py
cd ../monitoring && python3 drift_monitor.py --truck-id TRUCK001

# 5. Docker + Ansible OTA
cp training/models/model_pruned_int8.tflite inference/model.tflite
./training/verify_model_sync.sh            # fails loudly on a stale copy -- see the script comment
docker build -f inference/Dockerfile -t logibridge-inference:latest .
docker run -d -p 5050:5000 --name local-registry registry:2   # or your fleet registry
docker tag logibridge-inference:latest localhost:5050/logibridge-inference:latest
docker push localhost:5050/logibridge-inference:latest
cd deployment && ansible-playbook -i inventory.ini logibridge_deploy.yml
```

To demonstrate live drift injection against a *running* simulator without
restarting it, publish to its control topic:

```bash
mosquitto_pub -t logibridge/trucks/TRUCK001/control/anomaly -m combined
```

## What's real vs. what's a draft

Every script in this repo has been run and its output verified (dataset
generation, training against the 88%/95% gates, all three TFLite
conversions, the live simulator<->inference<->drift-monitor MQTT loop
over *both* the plaintext dev broker and the TLS+auth production broker
with role-scoped credentials -- including two negative tests confirming
the ACLs actually reject out-of-scope publishes, not just declare them --
the Docker build/OTA layer-cache demo, and two consecutive Ansible runs
showing `changed=0` on the second). See `reports/report_data_appendix.md`
for every measured number.

The `.md` files in `scenario_architecture/`, `hardware/`, `deployment/`,
and `reports/` are evidence-backed **drafts** for the Final Report, not
the report itself -- see `reports/README.md` for why, and for genuine
technical difficulties worth writing up in your own words: the
temperature drift capping fix in `data_pipeline/simulator.py`, and the
unstructured-vs-structured pruning fix in `training/prune_quantise.py`
(M3 does real neuron-level pruning -- 803 -> 400 params -- not TFMOT's
default per-weight magnitude pruning, which would have left the tensor
shape, and therefore the file size, essentially unchanged).

## Known environment notes

- `tensorflow-cpu` has no Linux/arm64 wheels; the Dockerfile uses plain
  `tensorflow==2.16.1` instead (see comments in `inference/Dockerfile`).
- macOS reserves port 5000 for AirPlay Receiver; the local test registry
  in this repo runs on 5050 (`deployment/logibridge_deploy.yml`'s
  `image_name` var reflects this -- update it to your fleet registry's
  real address for production use).
- `/opt/logibridge` requires root; local testing overrides this via
  `-e logibridge_dir=/tmp/logibridge_test` -- the real truck deployment
  should use the default.
