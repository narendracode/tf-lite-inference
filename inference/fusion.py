"""
Fusion logic: combine audio and CSV model predictions into a single verdict.

Decision table
--------------
Combined infested-probability  → Verdict
    >= 0.65                    → INFESTED
    [0.50, 0.65)               → LIKELY INFESTED
    [0.35, 0.50)               → LIKELY CLEAN
    < 0.35                     → CLEAN

The combined score is the arithmetic mean of each model's individual
"probability of being INFESTED".  When a model predicts CLEAN (0) with
confidence c, its infested-probability is (1 - c).
"""

from dataclasses import dataclass
from typing import Literal

Verdict = Literal["CLEAN", "LIKELY CLEAN", "LIKELY INFESTED", "INFESTED"]

_INFESTED_STRONG = 0.65
_INFESTED_LEAN = 0.50
_CLEAN_LEAN = 0.35


@dataclass
class FusionOutput:
    verdict: Verdict
    combined_score: float       # 0.0 = definitely clean, 1.0 = definitely infested
    audio_prediction: int
    audio_confidence: float
    csv_prediction: int
    csv_confidence: float


def fuse(
    audio_prediction: int,
    audio_confidence: float,
    csv_prediction: int,
    csv_confidence: float,
) -> FusionOutput:
    # Translate (prediction, confidence) → P(INFESTED)
    audio_prob = audio_confidence if audio_prediction == 1 else (1.0 - audio_confidence)
    csv_prob = csv_confidence if csv_prediction == 1 else (1.0 - csv_confidence)

    combined = (audio_prob + csv_prob) / 2.0

    if combined >= _INFESTED_STRONG:
        verdict: Verdict = "INFESTED"
    elif combined >= _INFESTED_LEAN:
        verdict = "LIKELY INFESTED"
    elif combined >= _CLEAN_LEAN:
        verdict = "LIKELY CLEAN"
    else:
        verdict = "CLEAN"

    return FusionOutput(
        verdict=verdict,
        combined_score=combined,
        audio_prediction=audio_prediction,
        audio_confidence=audio_confidence,
        csv_prediction=csv_prediction,
        csv_confidence=csv_confidence,
    )
