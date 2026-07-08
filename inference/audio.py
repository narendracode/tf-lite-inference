"""Audio inference: WAV file → (prediction, confidence) using TFLite."""

from pathlib import Path

import librosa
import numpy as np
import tensorflow as tf

N_MFCC = 40
SAMPLE_RATE = 22050


def _extract_features(wav_path: str) -> np.ndarray:
    audio, sr = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
    if len(audio) == 0:
        raise ValueError(f"Audio file is empty: {wav_path}")
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
    # Mean over time axis → shape (40,)
    features = np.mean(mfccs, axis=1).astype(np.float32)
    return features.reshape(1, N_MFCC)


def run_inference(wav_path: str, model_path: str = "models/audio_model.tflite") -> tuple[int, float]:
    """
    Run TFLite inference on a WAV file.

    Returns
    -------
    prediction : int
        0 = CLEAN, 1 = INFESTED
    confidence : float
        Probability assigned to the predicted class (0.0 – 1.0)
    """
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Audio model not found: {model_path}\n"
            "Run `python generate_models.py` first to create the model."
        )

    features = _extract_features(wav_path)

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
