"""Task E1: build the PSI reference distribution from 300 clean
Normal-class inference confidence scores, binned into 4 buckets
([0,0.25), [0.25,0.50), [0.50,0.75), [0.75,1.0]) and frozen to
reference_dist.json.
"""
import json
import os
import sys

import numpy as np
import keras

HERE = os.path.dirname(__file__)
sys.path.append(os.path.join(HERE, "..", "data_pipeline"))
from simulator import generate_offline_series  # noqa: E402
from preprocessing import extract_features, normalise, load_stats  # noqa: E402
from psi import bin_distribution, BIN_EDGES  # noqa: E402


def main(n_windows=300, out_path=None, seed=999):
    out_path = out_path or os.path.join(HERE, "reference_dist.json")
    stats_path = os.path.join(HERE, "..", "data_pipeline", "training_stats.npy")
    model_path = os.path.join(HERE, "..", "training", "models", "logibridge_mlp.keras")

    mean, std = load_stats(stats_path)
    model = keras.models.load_model(model_path)

    duration_s = int(n_windows * 10 + 30)  # enough clean data for n_windows @ 10s step
    series = generate_offline_series("none", duration_s, seed=seed)
    temp_ts, temp_vals = series["temperature"]
    vib_ts, vib_vals = series["vibration"]
    _, feats = extract_features(temp_ts, temp_vals, vib_ts, vib_vals)
    feats = feats[:n_windows]
    feats_norm = normalise(feats, mean, std)

    probs = model.predict(feats_norm, verbose=0)
    confidences = np.max(probs, axis=1)

    ref_props = bin_distribution(confidences)
    reference = {
        "bin_edges": BIN_EDGES,
        "proportions": ref_props.tolist(),
        "n_windows": int(len(confidences)),
    }
    with open(out_path, "w") as f:
        json.dump(reference, f, indent=2)
    print(f"reference_dist.json written ({len(confidences)} windows) -> {out_path}")
    print(json.dumps(reference, indent=2))


if __name__ == "__main__":
    main()
