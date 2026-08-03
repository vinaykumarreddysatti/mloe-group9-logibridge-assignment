## Task C3 — Data Fusion Level Justification

In this architecture, Feature-Level Fusion was chosen over Data-Level and Decision-Level alternatives.

### 1. Comparison of Fusion Strategies

1. Data-Level (Sensor-Level) Fusion:
   - Method: Merges raw, unfiltered sensor readings directly at the input stage before preprocessing or feature extraction.
   - Drawbacks for Cold-Chain Deployment:
     * Asynchronous Sampling Mismatch: Temperature is sampled at 1 Hz, Vibration RMS at 0.5 Hz, and Door events are discrete/asynchronous. Fusing raw data requires aggressive interpolation or zero-padding, introducing noise and artifacts.
     * High Bandwidth & Storage Burden: Transferring and buffering high-frequency raw sensor streams strains local system memory and bus bandwidth on edge devices.

2. Decision-Level Fusion:
   - Method: Trains independent, isolated machine learning models for each sensor stream (e.g., Model A for Temperature, Model B for Vibration) and merges their final binary output decisions using voting logic or Bayesian inference.
   - Drawbacks for Cold-Chain Deployment:
     * Loses Cross-Modal Correlations: Independent models cannot capture multi-sensor compound faults (such as a simultaneously rising temperature and elevated vibration indicating a broken compressor bearing during a door opening event).
     * Higher Compute Overhead: Running multiple parallel models consumes significantly more CPU cycles and RAM on resource-constrained hardware like the Raspberry Pi 5.

3. Feature-Level Fusion (Selected Choice):
   - Method: Extracts domain-specific statistical features from each sensor stream independently across aligned 30-second sliding windows, normalizes them, and concatenates them into a unified 6-value feature vector [Temp Mean, Temp Std, Temp RoC, Vib RMS, Vib Peak, Vib Kurtosis] before passing it to a single classification model.

### 2. Justification for Feature-Level Fusion
- Optimal Alignment of Asynchronous Streams: Features are aggregated across a uniform 30-second time window (step = 10s), naturally bridging the sampling frequency gap between 1 Hz temperature and 0.5 Hz vibration data without temporal misalignment.
- Captures Inter-Sensor Fault Correlations: Provides the downstream classifier with joint access to physical relationships across modalities, allowing it to easily distinguish between benign door openings and actual cooling system mechanical failures.
- Highly Efficient Compute Footprint: Compression of raw high-frequency data into a compact, 6-value normalized vector drastically minimizes inference memory overhead and keeps execution latency well within the required 90-second SLA.