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

## Deploying to a physical edge device (Raspberry Pi 5)

Everything above runs the full stack (broker, inference, Ansible) on the
dev machine -- `deployment/inventory.ini` targets `ansible_connection=local`.
The hardware target selected for this project (see
`hardware/hardware_justification.md`) is a **Raspberry Pi 5 (8GB) + AI
HAT+** per truck. To move from local simulation to a real Pi:

### 1. Flash and prep the Pi

- Flash **Raspberry Pi OS (64-bit, arm64)** -- a 32-bit OS cannot run the
  arm64 TensorFlow/TFLite wheels this project needs.
- Enable SSH (`raspi-config`, or Raspberry Pi Imager's advanced options)
  and note the Pi's IP/hostname.
- `sudo apt update && sudo apt install -y docker.io python3-pip`
- Add the pi user to the docker group so Ansible's `community.docker.*`
  modules don't need `become: true` for every task:
  `sudo usermod -aG docker $USER && newgrp docker`

### 2. Build an arm64 image

If building from an Apple Silicon (arm64) dev machine, a plain
`docker build` already produces an arm64 image. From an x86_64 dev
machine, cross-build instead:

```bash
docker buildx build --platform linux/arm64 \
  -f inference/Dockerfile -t logibridge-inference:latest --push .
```

`tensorflow==2.16.1` (see Known environment notes, above) does ship arm64
Linux wheels, so `inference/Dockerfile` builds and runs unmodified on the
Pi -- no Dockerfile changes needed.

### 3. Point Ansible at the real host, not localhost

Replace the local-test line in `deployment/inventory.ini`:

```ini
[truck_edge_nodes]
truck001 ansible_host=192.168.1.50 ansible_user=pi ansible_ssh_private_key_file=~/.ssh/id_ed25519
```

Removing `ansible_connection=local` makes Ansible connect over SSH.
Confirm connectivity first:
`ansible truck_edge_nodes -i deployment/inventory.ini -m ping`.

### 4. Make the registry reachable from the Pi

`localhost:5050` in `deployment/logibridge_deploy.yml`'s `image_name` only
resolves on the dev machine. Either run the registry on a host reachable
from the truck's network and update `image_name` to that address (e.g.
`192.168.1.10:5050/logibridge-inference:latest`), or push to a real fleet
registry (Docker Hub, ECR, etc.) instead. If the registry isn't behind
TLS, the Pi's Docker daemon also needs `insecure-registries` configured
in `/etc/docker/daemon.json`.

### 5. Point the container at a reachable MQTT broker

`MQTT_BROKER: host.docker.internal` in the playbook only resolves to the
Docker host on the *same* machine. For a real truck, either run mosquitto
directly on the Pi (`mosquitto -c deployment/mosquitto_production.conf`,
provisioning `/opt/logibridge/certs` -- see the production-broker caveat
in Setup, above) and point the container at the Pi's docker0 bridge IP
(typically `172.17.0.1`) or hostname, or point at a central fleet broker.
Update the `env:` block in `deployment/logibridge_deploy.yml` accordingly,
and inject `MQTT_USERNAME`/`MQTT_PASSWORD`/`MQTT_TLS_CA` there for the
production TLS+auth profile rather than plaintext (see the Ansible caveat
in Setup, above -- the playbook doesn't do this yet).

### 6. Run the playbook and verify

```bash
ansible-playbook -i deployment/inventory.ini deployment/logibridge_deploy.yml
ssh pi@192.168.1.50 docker logs -f logibridge-inference
```

Confirm `[inference] connected, model=/app/model.tflite, int8=True` in the
logs, and that `alert_log.jsonl` inside the container accumulates entries
during a simulated connectivity gap (stop the broker briefly and watch
alerts resync on reconnect -- this is the offline-durability path in
`inference/inference_service.py`).

### What doesn't change vs. local

The 280 KB INT8 model, the OTA canary strategy
(`deployment/ota_strategy.md`), and the PSI drift monitor all run exactly
as described in "Running the pipeline end to end" above -- the only
differences for a physical Pi are the inventory target, registry
reachability, and broker address, all covered in steps 3-5.

### Known gap

This codebase runs the TFLite model on **CPU only** (`tf.lite.Interpreter`
in `inference/inference_service.py`, no NPU delegate) -- the AI HAT+'s 13
TOPS Hailo-8L NPU is not exercised by anything here. The roofline analysis
in `hardware/hardware_justification.md` shows this 752-parameter model is
nowhere near compute-bound at Pi CPU speeds, so CPU-only inference is
sufficient for the pilot; using the NPU would mean converting the model
via the Hailo Dataflow Compiler to a `.hef` file and swapping in the
Hailo runtime, which is out of scope for this assignment.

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
