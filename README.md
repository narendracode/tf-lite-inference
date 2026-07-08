# strider-test

A lightweight Python script to verify that your hardware can run TensorFlow Lite AI models end-to-end. It runs two dummy models — one on a WAV audio file and one on a CSV sensor file — then fuses the results into a single verdict.

---

## What it does

| Step | Input | Output |
|------|-------|--------|
| Audio model | `.wav` file | `0` (CLEAN) or `1` (INFESTED) + confidence |
| CSV model | `.csv` file | `0` (CLEAN) or `1` (INFESTED) + confidence |
| Fusion | Both predictions | `CLEAN` / `LIKELY CLEAN` / `LIKELY INFESTED` / `INFESTED` |

### Fusion logic

The fuser converts each model's `(prediction, confidence)` pair into a probability that the sample is INFESTED, then averages them:

```
audio_prob  = confidence        if prediction == 1 else (1 - confidence)
csv_prob    = confidence        if prediction == 1 else (1 - confidence)
combined    = (audio_prob + csv_prob) / 2

combined >= 0.65  →  INFESTED
combined >= 0.50  →  LIKELY INFESTED
combined >= 0.35  →  LIKELY CLEAN
combined <  0.35  →  CLEAN
```

---

## Requirements

| Software | Version |
|----------|---------|
| Python | 3.10 – 3.12 (3.13 not yet supported by TensorFlow) |
| uv | 0.4.0 or newer |

> **Apple Silicon (M1/M2/M3):** the standard `tensorflow` wheel runs natively via Rosetta and also natively on ARM64 since TF 2.13. No extra steps needed. Optionally add `tensorflow-metal` for GPU acceleration (not required for this test).
>
> **Windows:** use WSL2 (Ubuntu 22.04 LTS recommended) or run natively — TF 2.15+ ships Windows wheels.

---

## Installation

### 1 — Install `uv`

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Verify:

```bash
uv --version   # should print 0.4.x or newer
```

### 2 — Clone / enter the project directory

```bash
cd strider-test
```

### 3 — Create a virtual environment and install dependencies

```bash
uv sync
```

This creates `.venv/` and installs all packages listed in `pyproject.toml` (tensorflow, librosa, numpy, pandas, scikit-learn, soundfile).

> First-time install downloads ~600 MB (TensorFlow). Subsequent installs are cached.

---

## Usage

### Step 1 — Generate the dummy TFLite models

```bash
uv run python generate_models.py
```

Expected output:

```
Generating dummy TFLite models …
  [audio]  models/audio_model.tflite  (8.3 KB)
  [csv]    models/csv_model.tflite    (4.1 KB)
Done.  Models written to models/
```

### Step 2 — Generate sample data (optional)

If you don't have your own WAV and CSV files, generate synthetic ones:

```bash
uv run python generate_samples.py
```

Expected output:

```
Generating sample data …
  [wav]  sample_data/sample.wav  (3s, 22050 Hz)
  [csv]  sample_data/sample.csv  (50 rows × 12 columns)
Done.  Files written to sample_data/
```

### Step 3 — Run inference

```bash
uv run python main.py --wav sample_data/sample.wav --csv sample_data/sample.csv
```

#### Use your own files

```bash
uv run python main.py --wav /path/to/field_audio.wav --csv /path/to/sensor_readings.csv
```

#### Override the model paths

```bash
uv run python main.py \
  --wav  sample_data/sample.wav \
  --csv  sample_data/sample.csv \
  --audio-model  models/audio_model.tflite \
  --csv-model    models/csv_model.tflite
```

---

## Expected output

```
════════════════════════════════════════════════════
  STRIDER  ·  HARDWARE INFERENCE TEST
════════════════════════════════════════════════════

[1] Audio Model
────────────────────────────────────────────────────
  Input      : sample_data/sample.wav
  Prediction : CLEAN
  Confidence : 0.6231  (62.3%)

[2] CSV Model
────────────────────────────────────────────────────
  Input      : sample_data/sample.csv
  Prediction : INFESTED
  Confidence : 0.5847  (58.5%)

[3] Fusion
────────────────────────────────────────────────────
  Audio P(infested) : 0.3769
  CSV   P(infested) : 0.5847
  Combined score    : 0.4808

════════════════════════════════════════════════════
  FINAL VERDICT : LIKELY CLEAN
════════════════════════════════════════════════════
```

> The exact numbers will vary because the dummy models have randomly initialised weights.

---

## Project structure

```
strider-test/
├── main.py                  # Entry point — CLI arg parsing + orchestration
├── generate_models.py       # Creates dummy audio_model.tflite + csv_model.tflite
├── generate_samples.py      # Creates sample WAV + CSV for quick testing
├── inference/
│   ├── __init__.py
│   ├── audio.py             # WAV → MFCC features → TFLite → (pred, conf)
│   ├── csv_data.py          # CSV → normalised vector → TFLite → (pred, conf)
│   └── fusion.py            # Combines both predictions into a single verdict
├── models/                  # Generated .tflite files go here
├── sample_data/             # Generated sample WAV + CSV go here
├── pyproject.toml
└── README.md
```

---

## Replacing the dummy models with real ones

The TFLite models must match these input/output shapes:

| Model | Input shape | Output shape |
|-------|-------------|--------------|
| `audio_model.tflite` | `(1, 40)` float32 — mean MFCC coefficients | `(1, 2)` float32 — [P(clean), P(infested)] |
| `csv_model.tflite` | `(1, 10)` float32 — normalised sensor features | `(1, 2)` float32 — [P(clean), P(infested)] |

If you trained a Keras model (`.h5`) or a scikit-learn model (`.pkl`), convert it:

**Keras → TFLite**

```python
import tensorflow as tf

model = tf.keras.models.load_model("my_model.h5")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_bytes = converter.convert()

with open("models/audio_model.tflite", "wb") as f:
    f.write(tflite_bytes)
```

**sklearn → TFLite** (via ONNX)

```bash
uv add onnx skl2onnx onnx-tf
```

```python
from skl2onnx import convert_sklearn
import onnx
# ... convert pipeline, then wrap in a TF SavedModel and use TFLiteConverter
```

---

## Troubleshooting

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError: tensorflow` | Run `uv sync` |
| `FileNotFoundError: audio_model.tflite` | Run `python generate_models.py` |
| `No numeric columns found` | Check that your CSV has at least one numeric column |
| `Audio file is empty` | Ensure the WAV file is a valid, non-empty audio file |
| Tensorflow slow on CPU | Expected for first run (JIT warm-up). Subsequent calls are faster. |
| macOS: `illegal hardware instruction` | Ensure Python 3.10-3.12 is used (`uv python list`) |
