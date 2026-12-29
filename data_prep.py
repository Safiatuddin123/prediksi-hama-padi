"""Pengolahan data wereng dan pembagian berdasarkan tahun input serta target."""
from pathlib import Path
import pandas as pd

FITUR = ["MaxT", "MinT", "RH1(%)", "RH2(%)", "RF(mm)", "WS(kmph)"]
KELOMPOK = ["Location", "Collection Type"]
WAKTU = ["Observation Year", "Standard Week"]
BATAS_TAHUN = 2009


def bagi_data(path_csv: Path):
    data = pd.read_csv(path_csv)
    data = data[data["PEST NAME"] == "Brownplanthopper"]
    data = data.sort_values(KELOMPOK + WAKTU).copy()
    kelompok = data.groupby(KELOMPOK)
    nilai_berikutnya = kelompok["Pest Value"].shift(-1)
    data["tahun_target"] = kelompok["Observation Year"].shift(-1)
    data["target"] = (nilai_berikutnya > 0).astype(int)
    data = data[nilai_berikutnya.notna()].dropna(subset=FITUR + ["tahun_target"])

    # Target untuk data latih juga harus berada dalam periode latih.
    latih = data[
        (data["Observation Year"] <= BATAS_TAHUN)
        & (data["tahun_target"] <= BATAS_TAHUN)
    ].copy()
    # Input uji dimulai setelah batas tahun.
    uji = data[data["Observation Year"] > BATAS_TAHUN].copy()
    if latih.empty or uji.empty:
        raise ValueError("Data latih atau data uji kosong. Periksa CSV dan batas tahun.")
    return latih, uji