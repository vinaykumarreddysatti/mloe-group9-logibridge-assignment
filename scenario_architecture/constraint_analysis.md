# Task A1 -- Constraint Analysis (evidence draft)

> **Note:** this is a numbers-and-argument draft built from the actual
> LogiEdge implementation, meant as raw material for Final Report Section 1.
> Rewrite it in your own words for submission -- see `reports/` for the
> academic-integrity note on this.

## Latency

A refrigeration unit failure raises cargo temperature by 1°C/minute. The
90-second detection SLA therefore allows at most a **1.5°C** rise before an
alert must fire. Our trained classifier's Warning band (1--3°C drift) and
Critical band (>3°C) mean a fault must be caught while still inside the
Warning band to leave any margin for driver/ops response -- a genuinely tight
budget that has nothing to do with model inference time (our benchmarked
TFLite inference is sub-millisecond, see `optimisation/results/benchmark_results.csv`)
and everything to do with the round-trip path a cloud architecture would need.

Cloud inference requires: sensor -> truck modem -> cellular uplink -> cloud
-> inference -> cellular downlink -> truck. On rural Maharashtra/Andhra
Pradesh 2G/3G fallback, one-way latency alone commonly runs 300ms-2s with
retransmission spikes under packet loss. That is survivable *if the link
exists*. It does not always exist: FreightBridge's own operational data
shows **7 documented locations on the Nashik-Aurangabad route with 35-90
minute total connectivity loss**. During any such gap a cloud-only system
cannot receive sensor data or transmit an alert at all -- not "slowly", but
not at all -- for up to 90 minutes. That is 60x the 90-second SLA, and is
precisely the failure mode that caused the ₹28 lakh vaccine spoilage
incident ("refrigeration unit failed undetected"). Cloud inference is
therefore infeasible as the primary detection path regardless of
best-case latency; on-device inference is the only architecture that meets
the SLA unconditionally.

## Bandwidth

Per truck, per day (1 Hz temperature, 500 Hz x 3-axis vibration, float32
samples):

| Stream | Rate | Bytes/sample | Bytes/day | MB/day |
|---|---|---|---|---|
| Temperature | 1 Hz | 4 B | 345,600 | 0.35 |
| Vibration (3-axis) | 500 Hz | 12 B | 518,400,000 | 518.40 |
| Door events | ~50/day | ~20 B | 1,000 | ~0.001 |
| **Raw total** | | | | **~518.75 MB/day/truck** |

At ₹0.10/MB: **₹51.88/truck/day**, or **₹4,409/day for the 85-truck pilot**
(**₹16.1 lakh/year**), rising to **₹50.2 lakh/year at the 265-truck full
fleet** -- and vibration alone is 99.9% of this cost.

Edge-processed alert volume (one inference JSON message every 10s, measured
~110 bytes on the wire, see `inference/inference_service.py`):
**0.95 MB/day/truck**, i.e. **~546x less data** than the raw-streaming
alternative. At ₹0.10/MB this is **₹0.095/truck/day**, or **~₹2,950/year
for the pilot fleet** -- a rounding error next to the raw-streaming cost.
Processing at the edge and transmitting only classification results is not
an optimisation; it is the difference between a viable and non-viable
telecom bill.

## Connectivity

A cloud-only system has no defined behaviour during the 35-90 minute gaps
at the seven documented locations: sensor data queues up (bounded by
whatever local buffer the truck modem has) with no inference happening,
and any fault occurring in that window is invisible to the ops centre until
the truck re-enters coverage -- possibly after the cargo has already
spoiled. LogiEdge's edge architecture performs the classification locally
regardless of connectivity, and only the alert *log* (a handful of small
JSON records, not the raw sensor stream) needs to sync once connectivity
returns. This was verified directly: a Warning/Critical alert written to
`alert_log.jsonl` with `synced: false` while the broker is unreachable is
automatically re-published and marked `synced: true` on reconnect
(`inference_service.py::_flush_alert_log`), with no message loss.

## Privacy

FreightBridge's pharmaceutical clients need contractual assurance that
cargo condition data cannot be accessed by unauthorised third parties. With
on-device inference, raw temperature/vibration telemetry never leaves the
truck at all -- only a classification label, a confidence score, and a
timestamp cross the network, and only when connectivity exists. On the
production broker profile (`deployment/mosquitto_production.conf`: TLS
1.2, per-client username/password auth, topic-scoped ACLs -- validated
directly, see `data_pipeline/mqtt_architecture.md`), that channel is also
authenticated and encrypted end to end. (The local dev broker used for
this repo's own testing, `mosquitto_local.conf`, allows anonymous
plaintext connections for convenience and is explicitly not the
production configuration -- it must never be deployed to a truck.) This
is a materially simpler compliance story than a cloud pipeline: there is
no third-party cloud processor handling raw cargo telemetry, no
cross-border/inter-state data transfer question, and no additional attack
surface from a continuously-connected raw-data ingestion endpoint. The
durable local alert log additionally gives FreightBridge an auditable,
tamper-evident chain-of-custody record -- directly addressing the second
incident in Section 1, where a shipment was rejected for *incomplete*
temperature documentation.
