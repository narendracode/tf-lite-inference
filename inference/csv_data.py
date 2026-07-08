"""CSV inference: tabular sensor data → (prediction, confidence) using TFLite."""

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

N_FEATURES = 10  # must match the CSV model's input shape


def _extract_features(csv_path: str) -> np.ndarray:
    df = pd.read_csv(csv_path)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if not numeric_cols:
        raise ValueError(f"No numeric columns found in {csv_path}")

    # Collapse multi-row CSVs to a single feature vector via column means
    values = df[numeric_cols].fillna(0.0).mean(axis=0).values.astype(np.float32)

    # Pad with zeros or truncate to exactly N_FEATURES
    if len(values) >= N_FEATURES:
        features = values[:N_FEATURES]
    else:
        features = np.pad(values, (0, N_FEATURES - len(values)), mode="constant")

    # Normalise to [-1, 1] so the untrained dummy model doesn't saturate
    max_abs = np.max(np.abs(features))
    if max_abs > 0:
        features = features / max_abs

    return features.reshape(1, N_FEATURES)


def run_inference(csv_path: str, model_path: str = "models/csv_model.tflite") -> tuple[int, float]:
    """
    Run TFLite inference on a CSV file.

    Returns
    -------
    prediction : int
        0 = CLEAN, 1 = INFESTED
    confidence : float
        Probability assigned to the predicted class (0.0 – 1.0)
    """
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"CSV model not found: {model_path}\n"
            "Run `python generate_models.py` first to create the model."
        )

    features = _extract_features(csv_path)

    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    interpreter.set_tensor(input_details[0]["index"], features)
    interpreter.invoke()

    # Output shape: (1, 2) — [prob_clean, prob_infested]
    probs = interpreter.get_tensor(output_details[0]["index"])[0]
    prediction = int(np.argmax(probs))
    confidence = float(probs[prediction])

    return prediction, confidence
