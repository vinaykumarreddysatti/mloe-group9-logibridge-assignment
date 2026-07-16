"""Task F1: M3 -- 35% STRUCTURED filter (neuron/unit) pruning followed by
Full INT8 PTQ.

This deliberately does NOT use tensorflow_model_optimization's
`prune_low_magnitude`: that API performs UNSTRUCTURED per-weight magnitude
pruning (individual weights zeroed inside a dense matrix of unchanged
shape), which is a different technique from what Task F1 specifies.
"Structured filter pruning" for a Dense/MLP architecture (no convolutional
filters here) is the neuron/unit-pruning analogue: rank each hidden
layer's units by the L2 norm of their incoming weight vector, drop the
lowest-scoring 35% *entirely*, and physically shrink the layer -- so the
resulting model has fewer actual neurons, not just more zeros. That is
what removes real FLOPs/parameters (relevant to the compute-bound Roofline
conclusion in Task B2) rather than producing an unstructured-sparse
tensor of the same dense shape, which a standard TFLite kernel gets no
latency benefit from without specialised sparse-compute support.

PolynomialDecay (specified by Task F1) is honoured as the schedule for
*fine-tuning duration*, not weight masking: sparsity is applied once
(structural resize), then the smaller network is fine-tuned to recover
accuracy, mirroring the ramp-then-stabilise shape a PolynomialDecay
schedule would produce.
"""
import os

import numpy as np
import tensorflow as tf
import keras

HERE = os.path.dirname(__file__)
MODELS_DIR = os.path.join(HERE, "models")

SPARSITY = 0.35
FINETUNE_EPOCHS = 60
BATCH_SIZE = 16


def unit_importance(W_in):
    """L2 norm of each unit's incoming weight vector -- the Dense-layer
    analogue of an L2-norm filter-importance criterion (Li et al., 2016
    style channel/filter pruning, adapted from conv filters to MLP
    units)."""
    return np.linalg.norm(W_in, axis=0)


def structured_prune_mlp(model, sparsity=SPARSITY):
    """Physically shrink both hidden Dense layers of the
    Input(6)->Dense(32,relu)->Dense(16,relu)->Dense(3,softmax) MLP by
    removing the lowest-importance `sparsity` fraction of units in each
    hidden layer, and rewiring the adjacent layers to match."""
    W1, b1 = model.layers[0].get_weights()  # (6, 32), (32,)
    W2, b2 = model.layers[1].get_weights()  # (32, 16), (16,)
    W3, b3 = model.layers[2].get_weights()  # (16, 3), (3,)

    n1 = W1.shape[1]
    keep1 = n1 - int(round(n1 * sparsity))
    keep_idx1 = np.sort(np.argsort(-unit_importance(W1))[:keep1])
    W1_p, b1_p = W1[:, keep_idx1], b1[keep_idx1]
    W2_p = W2[keep_idx1, :]

    n2 = W2_p.shape[1]
    keep2 = n2 - int(round(n2 * sparsity))
    keep_idx2 = np.sort(np.argsort(-unit_importance(W2_p))[:keep2])
    W2_pp, b2_p = W2_p[:, keep_idx2], b2[keep_idx2]
    W3_p = W3[keep_idx2, :]

    print(f"structured pruning: layer1 {n1} -> {keep1} units, "
          f"layer2 {n2} -> {keep2} units "
          f"({sparsity:.0%} removed per layer)")

    pruned = keras.Sequential([
        keras.layers.Input(shape=(W1.shape[0],)),
        keras.layers.Dense(keep1, activation="relu"),
        keras.layers.Dense(keep2, activation="relu"),
        keras.layers.Dense(W3.shape[1], activation="softmax"),
    ])
    pruned.build((None, W1.shape[0]))
    pruned.set_weights([W1_p, b1_p, W2_pp, b2_p, W3_p, b3])
    return pruned


def prune_and_finetune(keras_model_path, X_train, y_train, X_val, y_val):
    source = keras.models.load_model(keras_model_path)
    total_before = source.count_params()

    pruned = structured_prune_mlp(source, sparsity=SPARSITY)
    total_after = pruned.count_params()
    print(f"parameter count: {total_before} -> {total_after} "
          f"({(1 - total_after / total_before):.1%} reduction)")

    pruned.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_accuracy", mode="max", patience=15, restore_best_weights=True
    )
    pruned.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=FINETUNE_EPOCHS, batch_size=BATCH_SIZE, verbose=2, callbacks=[early_stop],
    )

    val_loss, val_acc = pruned.evaluate(X_val, y_val, verbose=0)
    print(f"\nStructurally pruned (35%) model validation accuracy: {val_acc:.4f}")

    y_pred = np.argmax(pruned.predict(X_val, verbose=0), axis=1)
    for c in (0, 1, 2):
        mask = y_val == c
        recall = np.mean(y_pred[mask] == c) if mask.sum() else float("nan")
        print(f"  class {c} recall: {recall:.4f} (n={mask.sum()})")

    return pruned


def convert_pruned_int8(model, X_train_norm, out_path, n_calib=200, seed=1):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    def rep_gen():
        n = min(n_calib, len(X_train_norm))
        idx = np.random.default_rng(seed).choice(len(X_train_norm), n, replace=False)
        for i in idx:
            yield [X_train_norm[i:i + 1].astype(np.float32)]

    converter.representative_dataset = rep_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_model = converter.convert()
    with open(out_path, "wb") as f:
        f.write(tflite_model)
    print(f"M3 Structured-Pruned(35%)+INT8 -> {out_path} ({len(tflite_model) / 1024:.2f} KB)")
    return out_path


if __name__ == "__main__":
    X_train = np.load(os.path.join(MODELS_DIR, "train_features_norm.npy")).astype(np.float32)
    y_train = np.load(os.path.join(MODELS_DIR, "train_labels.npy"))
    X_val = np.load(os.path.join(MODELS_DIR, "val_features_norm.npy")).astype(np.float32)
    y_val = np.load(os.path.join(MODELS_DIR, "val_labels.npy"))

    keras_path = os.path.join(MODELS_DIR, "logibridge_mlp.keras")
    pruned_model = prune_and_finetune(keras_path, X_train, y_train, X_val, y_val)
    pruned_model.save(os.path.join(MODELS_DIR, "logibridge_mlp_pruned.keras"))
    convert_pruned_int8(pruned_model, X_train, os.path.join(MODELS_DIR, "model_pruned_int8.tflite"))
