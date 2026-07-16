# LogiEdge MQTT Topic Tree and QoS Design

## Topic tree

```
logibridge/
└── trucks/
    └── {truck_id}/                      e.g. TRUCK001
        ├── sensors/
        │   ├── temperature               1 Hz,   QoS 0
        │   ├── vibration                  0.5 Hz, QoS 0
        │   └── door                       event,  QoS 1
        ├── control/
        │   └── anomaly                    event,  QoS 1, retain=true
        └── inference                      ~0.1 Hz (10s step), QoS 1
```

Every message is a JSON object. Examples:

- `sensors/temperature`: `{"truck_id": "TRUCK001", "timestamp": 1731...,  "value": 4.12}`
- `sensors/vibration`: `{"truck_id": "TRUCK001", "timestamp": 1731...,  "rms": 0.47}`
- `sensors/door`: `{"truck_id": "TRUCK001", "timestamp": 1731...,  "event": "OPEN"}`
- `control/anomaly`: raw string payload, one of `none|temp_drift|vibration|combined`
- `inference`: `{"truck_id": "TRUCK001", "timestamp": 1731..., "class": 2, "label": "Critical", "confidence": 0.91}`

## QoS justification per topic

| Topic | QoS | Why |
|---|---|---|
| `sensors/temperature`, `sensors/vibration` | 0 (fire-and-forget) | High-frequency streams (1 Hz / 0.5 Hz). The Task C2 preprocessing pipeline computes 30s windowed statistics (mean, std, RMS, kurtosis) that are robust to an occasional dropped sample. Paying the ACK round-trip cost of QoS 1/2 on every one of ~130,000 daily messages buys negligible reliability improvement for a value that is about to be smoothed by a moving average anyway. |
| `sensors/door` | 1 (at-least-once) | Discrete, operationally significant events used for chain-of-custody documentation (the pharma-shipment-rejection incident in Section 1 was caused by *missing* documentation of this kind). Loss is not acceptable; duplicate delivery is harmless since OPEN/CLOSE events are idempotent to log. |
| `control/anomaly` | 1, retained | A late-joining or reconnecting subscriber (e.g. the simulator restarting) must pick up the last commanded anomaly mode rather than silently defaulting to `none`. |
| `inference` | 1 (at-least-once) | This is the topic the drift monitor and the ops-centre backend depend on for Warning/Critical alerts. A missed Critical classification is the exact failure mode that caused the ₹28 lakh vaccine spoilage incident. Duplicate delivery is harmless (the local `alert_log.jsonl` is keyed on timestamp and dedupes trivially). |

## Broker security: dev vs. production

Two Mosquitto configs are provided, and they are **not interchangeable**:

- `deployment/mosquitto_local.conf` -- **development/testing only**.
  `allow_anonymous true`, plaintext port 1883. This is what every test in
  this repo (simulator/inference/drift-monitor loops, benchmarks) runs
  against, for convenience. It provides no authentication and must never
  be used on an actual truck.
- `deployment/mosquitto_production.conf` -- TLS-only (port 8883,
  `tls_version tlsv1.2`), `allow_anonymous false`, per-client
  username/password auth (`mosquitto_passwd.txt`), and a topic-scoped ACL
  (`mosquitto_acl.conf`) so a truck's own credential can publish sensor/
  inference data but cannot, for example, write to another truck's
  control topic. Regenerate credentials with
  `deployment/generate_mqtt_credentials.sh` (outputs are gitignored).

This was verified directly, not just written: with `mosquitto_production.conf`
running, an anonymous `mosquitto_pub` over TLS is rejected
(`Connection Refused: not authorised`); the same publish with correct
credentials succeeds; and a client authenticated as `logibridge_truck`
attempting to publish to `control/anomaly` (which its ACL only grants
`read` on) is rejected by the broker log as `Denied PUBLISH`. The
"on-device inference over an authenticated channel" privacy claim in
`scenario_architecture/constraint_analysis.md` refers to this production
profile, not the local dev broker.

## Offline tolerance

The inference service (`inference/inference_service.py`) never blocks on the
broker: sensor windows are processed and classified locally regardless of
connection state. Warning/Critical results are always appended to a local
`alert_log.jsonl` with a `synced` flag; on (re)connect, any unsynced entries
are replayed to the `inference` topic before live traffic resumes. This is
what makes the offline-during-connectivity-gap requirement (Section 2,
"⚠ IMPORTANT") concrete rather than aspirational -- verified in
`inference/inference_service.py::_flush_alert_log` and exercised in testing
by starting the service against a pre-seeded log entry marked `synced: false`
with no simulator running, and confirming it is marked `synced: true` and
re-published as soon as the broker becomes reachable.
