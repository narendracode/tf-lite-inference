"""
Hardware AI inference test.

Usage
-----
    python main.py --wav <path/to/audio.wav> --csv <path/to/data.csv>

Optional overrides
------------------
    --audio-model  path to a custom audio .tflite file
    --csv-model    path to a custom CSV .tflite file
"""

import argparse
import sys
from pathlib import Path

from inference.audio import run_inference as audio_run
from inference.csv_data import run_inference as csv_run
from inference.fusion import fuse

LABEL = {0: "CLEAN", 1: "INFESTED"}

# ANSI colours (disabled automatically on non-TTY)
_USE_COLOR = sys.stdout.isatty()
_GREEN  = "\033[32m" if _USE_COLOR else ""
_RED    = "\033[31m" if _USE_COLOR else ""
_YELLOW = "\033[33m" if _USE_COLOR else ""
_BOLD   = "\033[1m"  if _USE_COLOR else ""
_RESET  = "\033[0m"  if _USE_COLOR else ""

_VERDICT_COLOR = {
    "CLEAN":            _GREEN,
    "LIKELY CLEAN":     _GREEN,
    "LIKELY INFESTED":  _YELLOW,
    "INFESTED":         _RED,
}


def _separator(char: str = "─", width: int = 52) -> str:
    return char * width


def _print_model_result(label: str, path: str, prediction: int, confidence: float) -> None:
    pred_label = LABEL[prediction]
    color = _GREEN if prediction == 0 else _RED
    print(f"  Input      : {path}")
    print(f"  Prediction : {color}{pred_label}{_RESET}")
    print(f"  Confidence : {confidence:.4f}  ({confidence * 100:.1f}%)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test AI inference on WAV + CSV and fuse results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--wav",          required=True, metavar="FILE", help="Path to input WAV file")
    parser.add_argument("--csv",          required=True, metavar="FILE", help="Path to input CSV file")
    parser.add_argument("--audio-model",  default="models/audio_model.tflite", metavar="FILE",
                        help="TFLite audio model  (default: models/audio_model.tflite)")
    parser.add_argument("--csv-model",    default="models/csv_model.tflite",   metavar="FILE",
                        help="TFLite CSV model    (default: models/csv_model.tflite)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    wav_path = Path(args.wav)
    csv_path = Path(args.csv)

    missing = [p for p in (wav_path, csv_path) if not p.exists()]
    if missing:
        for p in missing:
            print(f"ERROR: file not found — {p}", file=sys.stderr)
        sys.exit(1)

    print()
    print(_BOLD + _separator("═") + _RESET)
    print(_BOLD + "  STRIDER  ·  HARDWARE INFERENCE TEST" + _RESET)
    print(_BOLD + _separator("═") + _RESET)

    # ── Audio ──────────────────────────────────────────────────────────────
    print(f"\n{_BOLD}[1] Audio Model{_RESET}")
    print(_separator())
    try:
        audio_pred, audio_conf = audio_run(str(wav_path), args.audio_model)
    except Exception as exc:
        print(f"  ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    _print_model_result("Audio", str(wav_path), audio_pred, audio_conf)

    # ── CSV ────────────────────────────────────────────────────────────────
    print(f"\n{_BOLD}[2] CSV Model{_RESET}")
    print(_separator())
    try:
        csv_pred, csv_conf = csv_run(str(csv_path), args.csv_model)
    except Exception as exc:
        print(f"  ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    _print_model_result("CSV", str(csv_path), csv_pred, csv_conf)

    # ── Fusion ─────────────────────────────────────────────────────────────
    result = fuse(audio_pred, audio_conf, csv_pred, csv_conf)

    print(f"\n{_BOLD}[3] Fusion{_RESET}")
    print(_separator())
    print(f"  Audio P(infested) : {(audio_conf if audio_pred == 1 else 1 - audio_conf):.4f}")
    print(f"  CSV   P(infested) : {(csv_conf   if csv_pred   == 1 else 1 - csv_conf):.4f}")
    print(f"  Combined score    : {result.combined_score:.4f}")

    verdict_color = _VERDICT_COLOR.get(result.verdict, "")
    print()
    print(_separator("═"))
    print(f"  {_BOLD}FINAL VERDICT : {verdict_color}{result.verdict}{_RESET}{_BOLD}{_RESET}")
    print(_separator("═"))
    print()


if __name__ == "__main__":
    main()
