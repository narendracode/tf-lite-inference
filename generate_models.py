"""
Generate dummy TFLite models for hardware testing.

The models have randomly initialised weights — they produce plausible-looking
outputs but are NOT trained on real data.  Their sole purpose is to exercise
the full inference pipeline so you can verify your hardware handles TFLite
correctly.
"""

import os
import sys


def _require_tensorflow():
    try:
        import tensorflow as tf
        return tf
    except ImportError:
        print("ERROR: tensorflow is not installed.")
        print("Run:  uv sync")
        sys.exit(1)


def create_audio_model(output_path: str = "models/audio_model.tflite") -> None:
    """Dense network: 40 MFCC features → 2-class softmax."""
    tf = _require_tensorflow()

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(40,), name="mfcc_input"),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(2, activation="softmax", name="class_output"),
        ],
        name="audio_classifier",
    )

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_bytes = converter.convert()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_bytes)

    size_kb = len(tflite_bytes) / 1024
    print(f"  [audio]  {output_path}  ({size_kb:.1f} KB)")


def create_csv_model(output_path: str = "models/csv_model.tflite") -> None:
    """Dense network: 10 sensor features → 2-class softmax."""
    tf = _require_tensorflow()

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(10,), name="sensor_input"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(2, activation="softmax", name="class_output"),
        ],
        name="csv_classifier",
    )

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_bytes = converter.convert()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_bytes)

    size_kb = len(tflite_bytes) / 1024
    print(f"  [csv]    {output_path}  ({size_kb:.1f} KB)")


if __name__ == "__main__":
    print("Generating dummy TFLite models …")
    create_audio_model()
    create_csv_model()
    print("Done.  Models written to models/")
