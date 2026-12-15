"""
Export the trained Keras classifier (.hdf5) to ONNX WITHOUT TensorFlow.

The classifier is a plain multilayer perceptron (Dense+ReLU layers followed by
a Dense+Softmax output; dropout is the identity at inference time), so its
weights can be read with h5py and written as an ONNX graph of Gemm/Relu/Softmax
nodes. The result is checked against a NumPy forward pass of the same weights.

Usage:
    pip install h5py onnx onnxruntime numpy
    python scripts/hdf5_to_onnx.py original_artifacts/model.hdf5 openhgr/models/gesture_model.onnx

Alternative with TensorFlow installed: scripts/convert_to_onnx.py (tf2onnx).
"""
import argparse

import h5py
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def read_dense_layers(path):
    """Return [(kernel, bias), ...] for every Dense layer, in model order."""
    weights = h5py.File(path, "r")["model_weights"]
    names = sorted(
        (k for k in weights.keys() if k.startswith("dense")),
        key=lambda k: 0 if k == "dense" else int(k.split("_")[1]),
    )
    layers = []
    for n in names:
        g = weights[n][n]
        layers.append(
            (np.array(g["kernel:0"], dtype=np.float32), np.array(g["bias:0"], dtype=np.float32))
        )
    return layers


def build_onnx(layers, out_path):
    nodes, inits, prev = [], [], "input"
    for i, (w, b) in enumerate(layers):
        inits += [numpy_helper.from_array(w, f"W{i}"), numpy_helper.from_array(b, f"B{i}")]
        nodes.append(helper.make_node("Gemm", [prev, f"W{i}", f"B{i}"], [f"g{i}"]))
        last = i == len(layers) - 1
        out = "probs" if last else f"a{i}"
        if last:
            nodes.append(helper.make_node("Softmax", [f"g{i}"], [out], axis=-1))
        else:
            nodes.append(helper.make_node("Relu", [f"g{i}"], [out]))
        prev = out
    n_in, n_out = layers[0][0].shape[0], layers[-1][0].shape[1]
    graph = helper.make_graph(
        nodes, "openhgr_mlp",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, n_in])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, [None, n_out])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, out_path)
    return n_in


def numpy_forward(layers, x):
    for i, (w, b) in enumerate(layers):
        x = x @ w + b
        if i < len(layers) - 1:
            x = np.maximum(x, 0)
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description="Export a Keras MLP (.hdf5) to ONNX without TensorFlow.")
    ap.add_argument("hdf5", help="trained Keras model (.hdf5)")
    ap.add_argument("out", help="output .onnx path")
    args = ap.parse_args()

    layers = read_dense_layers(args.hdf5)
    n_in = build_onnx(layers, args.out)

    x = np.random.default_rng(0).standard_normal((256, n_in)).astype(np.float32)
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    diff = float(np.abs(sess.run(None, {"input": x})[0] - numpy_forward(layers, x)).max())
    print(f"layers: {[w.shape for w, _ in layers]}")
    print(f"ONNX vs NumPy max abs difference: {diff:.2e}")
    if diff > 1e-4:
        raise SystemExit("Mismatch between ONNX and NumPy outputs.")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
