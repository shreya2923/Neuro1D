# NEUROSENSE DATASET CONVERTER — CONVERTS RAW CSV TO NANOVNA DOMAIN

import os
import numpy as np
import pandas as pd

INPUT_DIR = "datasets_main"
OUTPUT_DIR = "datasets_nanovna_domain"

TARGET_POINTS = 101

FILES = {
    "Normal": "Normal_E.csv",
    "Hemorrhage": "Hemorrhage_E.csv",
    "Tumor": "Tumor_E.csv",
    "Ischemia": "Ischemia_E.csv"
}

os.makedirs(OUTPUT_DIR, exist_ok=True)


def build_sweeps(df):

    sweeps = []

    for sid, group in df.groupby("Sample_ID"):

        group = group.sort_values("Frequency(Hz)")

        freq = group["Frequency(Hz)"].values
        mag = group["S21_Magnitude"].values

        if len(freq) < 20:
            continue

        # Convert to LogMag
        logmag = 20 * np.log10(np.abs(mag) + 1e-12)

        # Fixed frequency grid
        new_freq = np.linspace(freq.min(), freq.max(), TARGET_POINTS)

        interp = np.interp(new_freq, freq, logmag)

        # NO NORMALIZATION HERE
        sweeps.append(interp)

    return np.array(sweeps)


for cname, fname in FILES.items():

    print(f"\nProcessing {cname}")

    path = os.path.join(INPUT_DIR, fname)
    df = pd.read_csv(path)

    sweeps = build_sweeps(df)

    print("Valid sweeps:", len(sweeps))

    np.random.shuffle(sweeps)

    save_path = os.path.join(
        OUTPUT_DIR,
        f"{cname}_NV.csv"
    )

    pd.DataFrame(sweeps).to_csv(save_path, index=False)

    print("Saved →", save_path)

print("\n✅ DATASET CONVERSION COMPLETE")