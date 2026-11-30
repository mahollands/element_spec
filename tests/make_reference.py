"""
Regenerate the reference models used by test_model.py, from the current code.

Only do this after a deliberate change to the models (or line marks/tooltip
text); the tests exist to catch accidental ones. Run from the repository root:
    python -m tests.make_reference
"""
import json
import os.path

import numpy as np

from elspec.lineid import LineMarks
from elspec.model import IonModel
from elspec.params import GlobalParams

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CASES_FILE = os.path.join(DATA_DIR, "reference_cases.json")
MODELS_FILE = os.path.join(DATA_DIR, "reference_models.npz")
N_TEXTS = 5  # Tooltip texts stored per case (for the first marks)

CASES = [
    dict(x01=(3900.0, 4000.0), ion="CaII", emission=False, logA=2.0, wl=0.5, N=500,
         Teff=10000.0, rv=0.0, res=2.0, dx=5.0, wave="air"),
    dict(x01=(3850.0, 4050.0), ion="CaII", emission=False, logA=4.3, wl=0.5, N=500,
         Teff=10000.0, rv=0.0, res=2.0, dx=5.0, wave="air"),
    dict(x01=(4150.0, 4400.0), ion="FeII", emission=False, logA=3.0, wl=1.0, N=1000,
         Teff=7000.0, rv=50.0, res=2.0, dx=5.0, wave="air"),
    dict(x01=(4400.0, 4550.0), ion="MgII", emission=False, logA=2.0, wl=0.5, N=500,
         Teff=15000.0, rv=-30.0, res=1.0, dx=5.0, wave="vac"),
    dict(x01=(4000.0, 4400.0), ion="HI", emission=True, logA=8.0, wl=0.5, N=500,
         Teff=20000.0, rv=0.0, res=2.0, dx=5.0, wave="air"),
    dict(x01=(3800.0, 3900.0), ion="FeI", emission=False, logA=0.0, wl=0.3, N=300,
         Teff=6000.0, rv=0.0, res=0.5, dx=2.0, wave="air"),
]


def compute(case):
    """
    Returns (IonModel, model Spectrum, mark positions, tooltip texts at the
    first N_TEXTS marks)
    """
    im = IonModel(case["ion"], case["emission"], case["logA"], case["wl"], case["N"])
    g = GlobalParams(Teff=case["Teff"], rv=case["rv"], res=case["res"],
                     dx=case["dx"], wave=case["wave"])
    M = im.model(tuple(case["x01"]), g)
    marks = LineMarks(im, M, g)
    positions = marks.positions()
    texts = [marks.describe_near(x, 0.0) for x in positions[:N_TEXTS]]
    return im, M, positions, texts


def main():
    out = {}
    for i, case in enumerate(CASES):
        im, M, positions, texts = compute(case)
        # Models are stored as float32 to keep the file small
        out[f"{i}_grid"] = np.array([M.x[0], M.x[-1], len(M)])
        out[f"{i}_y"] = M.y.astype(np.float32)
        out[f"{i}_marks"] = positions
        out[f"{i}_texts"] = np.array(texts, dtype=str)
        out[f"{i}_nlines"] = im.n_lines
    np.savez_compressed(MODELS_FILE, **out)
    with open(CASES_FILE, "w") as F:
        json.dump(CASES, F, indent=1)
    print(f"Wrote {len(CASES)} cases to {MODELS_FILE}")


if __name__ == "__main__":
    main()
