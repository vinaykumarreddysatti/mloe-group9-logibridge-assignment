import os
import argparse
import random
from collections import deque
import numpy as np
import scipy.stats as stats

class PreprocessingPipeline:
    def __init__(self, stats_path="training_stats.npy"):
        # Task C2: 5-sample moving average filter buffers
        self.temp_filter_buf = deque(maxlen=5)
        self.vib_filter_buf = deque(maxlen=5)

        # Task C2: 30-second sliding window buffers (30 samples @ 1 Hz)
        self.temp_window = deque(maxlen=30)
        self.vib_window = deque(maxlen=30)
        
        self.stats_path = stats_path
        self.mean_stats = None
        self.std_stats = None

    def filter_moving_average(self, raw_value, buffer):
        """5-sample moving average filter."""
        buffer.append(raw_value)
        return float(np.mean(buffer))

    def add_sample(self, temp_raw, vib_raw):
        filtered_temp = self.filter_moving_average(temp_raw, self.temp_filter_buf)
        filtered_vib = self.filter_moving_average(vib_raw, self.vib_filter_buf)

        self.temp_window.append(filtered_temp)
        self.vib_window.append(filtered_vib)

    def extract_features(self):
        """
        Extracts 6-value feature vector per 30-second window:
        [temp_mean, temp_std, temp_roc, vib_rms, vib_peak, vib_kurtosis]
        """
        if len(self.temp_window) < 30 or len(self.vib_window) < 30:
            return None

        temp_arr = np.array(self.temp_window)
        vib_arr = np.array(self.vib_window)

        temp_mean = np.mean(temp_arr)
        temp_std = np.std(temp_arr)
        temp_roc = (temp_arr[-1] - temp_arr[0]) / 0.5  # °C/min over 30 sec

        vib_rms = np.sqrt(np.mean(vib_arr**2))
        vib_peak = np.max(np.abs(vib_arr))
        vib_kurtosis = stats.kurtosis(vib_arr, fisher=True)

        return np.array([temp_mean, temp_std, temp_roc, vib_rms, vib_peak, vib_kurtosis], dtype=np.float32)

    def generate_and_save_training_stats(self, duration_minutes=10):
        """Generates 10 mins of clean Normal data and saves training_stats.npy."""
        print(f"[Preprocessing] Generating {duration_minutes} mins of clean Normal baseline data...")
        total_samples = duration_minutes * 60
        features_list = []

        self.temp_filter_buf.clear()
        self.vib_filter_buf.clear()
        self.temp_window.clear()
        self.vib_window.clear()

        for t in range(total_samples):
            t_val = random.gauss(4.0, 0.3)
            v_val = random.gauss(0.45, 0.05)
            self.add_sample(t_val, v_val)

            # Step = 10 seconds
            if len(self.temp_window) == 30 and (t % 10 == 0):
                feat = self.extract_features()
                if feat is not None:
                    features_list.append(feat)

        features_matrix = np.array(features_list)
        mean_vector = np.mean(features_matrix, axis=0)
        std_vector = np.std(features_matrix, axis=0)

        # Save into current directory (data_pipeline/training_stats.npy)
        np.save(self.stats_path, {"mean": mean_vector, "std": std_vector})
        print(f"[Preprocessing] Saved normalization statistics to '{self.stats_path}'.")

    def load_stats(self):
        """Loads training statistics at runtime — never recomputes from live data."""
        data = np.load(self.stats_path, allow_pickle=True).item()
        self.mean_stats = data["mean"]
        self.std_stats = data["std"]
        print("[Preprocessing] Successfully loaded runtime stats.")

    def normalize(self, feature_vector, shift_sigma=0.0):
        if self.mean_stats is None or self.std_stats is None:
            raise ValueError("Stats not loaded! Call load_stats() first.")

        target_mean = self.mean_stats + (shift_sigma * self.std_stats)
        return (feature_vector - target_mean) / (self.std_stats + 1e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task C2 — Preprocessing Pipeline")
    parser.add_argument("--gen-stats", action="store_true", help="Generate 10-minute training_stats.npy")
    parser.add_argument("--run-experiment", action="store_true", help="Run mandatory 3-sigma shift experiment")
    args = parser.parse_args()

    pipeline = PreprocessingPipeline()

    if args.gen_stats:
        pipeline.generate_and_save_training_stats(duration_minutes=10)

    if args.run_experiment:
        if not os.path.exists("training_stats.npy"):
            pipeline.generate_and_save_training_stats(duration_minutes=10)
        
        pipeline.load_stats()

        for _ in range(30):
            pipeline.add_sample(random.gauss(4.0, 0.3), random.gauss(0.45, 0.05))

        raw_feat = pipeline.extract_features()
        print("\n--- Mandatory Experiment Results ---")
        print("Raw Vector:", raw_feat)
        print("Normalized (Correct Stats):", pipeline.normalize(raw_feat, shift_sigma=0.0))
        print("Normalized (3-Sigma Shifted Stats):", pipeline.normalize(raw_feat, shift_sigma=3.0))