# LogiEdge -- Intelligent Edge AI Platform for Cold-Chain Logistics

An Edge AI pipeline for real-time cold-chain truck monitoring: on-device
sensor simulation, preprocessing, TFLite classification (Normal/Warning/
Critical), Docker deployment, PSI drift monitoring, Ansible OTA, and
three optimised model variants with a full benchmark/Pareto analysis.
Built for the LogiEdge mini-project (AIML ZG535, Modules 1-6).

## Repo layout

```
mloe-group9-logibridge-assignment/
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
cd mloe-group9-logibridge-assignment
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

brew install mosquitto                    # local MQTT broker
/opt/homebrew/opt/mosquitto/sbin/mosquitto -c deployment/mosquitto_local.conf -d
```

### Production-security broker (optional, for testing TLS + auth)

`deployment/mosquitto_production.conf` is the config for a **real truck
edge node**: it expects certs/passwords/ACL under `/opt/logibridge/`.
Nothing in this repo currently provisions that directory with those
files -- `deployment/logibridge_deploy.yml` only copies `model.tflite`
and `reference_dist.json` there (see the Ansible caveat below); a real
deployment would need a separate provisioning step for the TLS
cert/password/ACL files, which doesn't exist yet. `/opt/logibridge/`
also doesn't exist at all on a dev machine. So use
`deployment/mosquitto_production_local_test.conf` instead for local
testing -- same TLS+auth+ACL posture, paths resolved relative to
`deployment/` instead:

```bash
cd deployment
SENSORS_MQTT_PASSWORD='...' INFERENCE_MQTT_PASSWORD='...' OPS_MQTT_PASSWORD='...' \
  ./generate_mqtt_credentials.sh
mosquitto -c mosquitto_production_local_test.conf -d
cd ..
```

Every client (`simulator.py`, `inference_service.py`, `drift_monitor.py`)
picks this up via `MQTT_USERNAME` / `MQTT_PASSWORD` / `MQTT_TLS_CA` /
`MQTT_TLS_INSECURE` env vars (see `data_pipeline/mqtt_security.py`); with
none of those set they behave exactly as before (plaintext, anonymous,
port 1883). Each of the three has its **own** role, credential, and
terminal -- environment variables do not carry across terminals, so
`export MQTT_TLS_CA=...` must be run in **each** one, not just the first
(run each block below in its own terminal, from the repo root):

```bash
# terminal 1 -- simulator (writes sensors, reads control/anomaly)
export MQTT_TLS_CA="$(pwd)/deployment/certs/ca.crt" MQTT_TLS_INSECURE=true
MQTT_USERNAME=logibridge_sensors MQTT_PASSWORD='...' \
  python3 data_pipeline/simulator.py --broker localhost --anomaly none --truck-id TRUCK001

# terminal 2 -- inference service (reads sensors, writes inference)
export MQTT_TLS_CA="$(pwd)/deployment/certs/ca.crt" MQTT_TLS_INSECURE=true
MQTT_USERNAME=logibridge_inference MQTT_PASSWORD='...' \
  MODEL_PATH=inference/model.tflite STATS_PATH=data_pipeline/training_stats.npy \
  MQTT_BROKER=localhost TRUCK_ID=TRUCK001 \
  python3 inference/inference_service.py

# terminal 3 -- drift monitor (reads inference, writes control/anomaly)
export MQTT_TLS_CA="$(pwd)/deployment/certs/ca.crt" MQTT_TLS_INSECURE=true
MQTT_USERNAME=logibridge_ops MQTT_PASSWORD='...' \
  python3 monitoring/drift_monitor.py --broker localhost --truck-id TRUCK001
```

**The Ansible-deployed container does not use this profile yet.**
`deployment/logibridge_deploy.yml` currently starts the container with
`MQTT_BROKER=host.docker.internal`, `MQTT_PORT=1883` (plaintext) and
injects no credentials or mounted CA cert -- TLS/auth has only been
validated by running the three Python clients directly, as above, not
through the Ansible/Docker path. Use the plain local-broker flow below
for testing the full pipeline; treat the production broker as a
standalone, separately-verified piece (see
`data_pipeline/mqtt_architecture.md`) until the playbook is extended to
inject `MQTT_USERNAME`/`MQTT_PASSWORD`/`MQTT_TLS_CA` and mount
`deployment/certs/ca.crt` into the container.

## Running the pipeline end to end

All commands below are run from the **repo root** (`logibridge/`), in a
fresh terminal with the venv activated and the local dev broker running
(see Setup, above) -- no other `cd` assumed unless shown.

```bash
# 1. Data -> dataset -> model
python3 training/generate_dataset.py       # -> training/dataset_X.npy, dataset_y.npy
python3 training/train_model.py            # -> training/models/logibridge_mlp.keras, data_pipeline/training_stats.npy
python3 training/convert_ptq.py            # -> training/models/model_fp32.tflite, model_int8.tflite
python3 training/prune_quantise.py         # -> training/models/model_pruned_int8.tflite

# Sync the deployed model NOW, right after pruning -- do this before
# step 4, or the live system below will run against a stale
# inference/model.tflite left over from an earlier run.
cp training/models/model_pruned_int8.tflite inference/model.tflite
./training/verify_model_sync.sh            # fails loudly on a stale copy -- see the script comment

# 2. Benchmark all three variants
python3 optimisation/benchmark.py    # -> optimisation/results/benchmark_results.csv, pareto_chart.png

# 3. Drift monitoring reference + offline validation
python3 monitoring/build_reference_dist.py   # -> monitoring/reference_dist.json
python3 monitoring/drift_demo_offline.py     # fast validation of the PSI detect/recover story

# 4. Live system -- three separate terminals, each starting fresh from
# the repo root (not chained cd's from one shell)
python3 data_pipeline/simulator.py --anomaly none --truck-id TRUCK001

MODEL_PATH=inference/model.tflite STATS_PATH=data_pipeline/training_stats.npy \
  TRUCK_ID=TRUCK001 python3 inference/inference_service.py

python3 monitoring/drift_monitor.py --truck-id TRUCK001

# 5. Docker + Ansible OTA (still the repo root -- step 4 used separate
# terminals, so this one never left it)
docker build -f inference/Dockerfile -t logibridge-inference:latest .
docker run -d -p 5050:5000 --name local-registry registry:2   # or your fleet registry
docker tag logibridge-inference:latest localhost:5050/logibridge-inference:latest
docker push localhost:5050/logibridge-inference:latest
ansible-playbook -i deployment/inventory.ini deployment/logibridge_deploy.yml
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
