"""
Generate minimal sample files for testing inference without real field data.

Outputs
-------
sample_data/sample.wav  — 3-second mono sine wave at 440 Hz, 22 050 Hz sample rate
sample_data/sample.csv  — 50 rows × 12 sensor-like numeric columns
"""

import os
import sys


def _require(pkg):
    try:
        return __import__(pkg)
    except ImportError:
        print(f"ERROR: '{pkg}' is not installed.  Run: uv sync")
        sys.exit(1)


def create_sample_wav(output_path: str = "sample_data/sample.wav") -> None:
    np = _require("numpy")
    sf = _require("soundfile")

    sr = 22_050
    duration = 3.0
    t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)

    # Simple chord: 440 Hz + 880 Hz to give MFCC extractor something to chew on
    audio = 0.4 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 880 * t)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    sf.write(output_path, audio, sr)
    print(f"  [wav]  {output_path}  ({duration:.0f}s, {sr} Hz)")


def create_sample_csv(output_path: str = "sample_data/sample.csv") -> None:
    np = _require("numpy")
    pd = _require("pandas")

    rng = np.random.default_rng(seed=42)
    n_rows = 50

    data = {
        "temperature_c":   rng.uniform(18.0, 38.0, n_rows),
        "humidity_pct":    rng.uniform(40.0, 95.0, n_rows),
        "soil_ph":         rng.uniform(5.5, 7.5,  n_rows),
        "nitrogen_ppm":    rng.uniform(10.0, 80.0, n_rows),
        "phosphorus_ppm":  rng.uniform(5.0,  60.0, n_rows),
        "potassium_ppm":   rng.uniform(80.0, 200.0, n_rows),
        "leaf_wetness":    rng.uniform(0.0,  1.0,  n_rows),
        "wind_speed_mps":  rng.uniform(0.0,  12.0, n_rows),
        "solar_rad_wm2":   rng.uniform(0.0, 1000.0, n_rows),
        "co2_ppm":         rng.uniform(380.0, 420.0, n_rows),
        "ndvi_index":      rng.uniform(0.1,  0.9,  n_rows),
        "canopy_temp_c":   rng.uniform(20.0, 40.0, n_rows),
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pd.DataFrame(data).to_csv(output_path, index=False)
    print(f"  [csv]  {output_path}  ({n_rows} rows × {len(data)} columns)")


if __name__ == "__main__":
    print("Generating sample data …")
    create_sample_wav()
    create_sample_csv()
    print("Done.  Files written to sample_data/")
