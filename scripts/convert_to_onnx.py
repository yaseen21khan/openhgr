"""
One-time conversion: Keras .hdf5 -> ONNX.

Run this ONCE, in the environment that can still load your original
.hdf5 model (i.e. wherever your existing tensorflow/keras version works).
The output gesture_model.onnx is then all downstream users need --
they will NOT need tensorflow installed at all.

Usage:
    pip install "openhgr[convert]"     # tensorflow + tf2onnx
    python scripts/convert_to_onnx.py --hdf5 original_artifacts/model.hdf5 \
        --out openhgr/models/gesture_model.onnx

The script compares Keras and ONNX outputs on a random input. Without
TensorFlow, use scripts/hdf5_to_onnx.py instead (plain MLP models only).
"""
import argparse

import numpy as np
import tensorflow as tf
import tf2onnx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", required=True, help="Path to the trained .hdf5 model")
    parser.add_argument("--out", required=True, help="Output .onnx path")
    parser.add_argument(
        "--n-features", type=int, default=126, help="Input feature vector length"
    )
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.hdf5)
    print(model.summary())

    spec = (tf.TensorSpec((None, args.n_features), tf.float32, name="input"),)
    model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)

    with open(args.out, "wb") as f:
        f.write(model_proto.SerializeToString())

    print(f"Wrote {args.out}")

    # Sanity check: compare Keras vs ONNX output on random input
    sample = np.random.randn(1, args.n_features).astype(np.float32)
    keras_out = model.predict(sample, verbose=0)

    import onnxruntime as ort

    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    onnx_out = sess.run(None, {sess.get_inputs()[0].name: sample})[0]

    max_diff = np.max(np.abs(keras_out - onnx_out))
    print(f"Max abs difference (Keras vs ONNX) on random input: {max_diff:.2e}")
    if max_diff > 1e-4:
        print("WARNING: outputs differ more than expected -- inspect before shipping.")
    else:
        print("OK: ONNX output matches Keras output.")


if __name__ == "__main__":
    main()
