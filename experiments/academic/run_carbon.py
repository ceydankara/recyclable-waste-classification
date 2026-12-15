"""Carbon inventory for the published GPU measurements.

The original notebooks recorded GPU energy only (power draw integrated over
training time) on a Colab Tesla T4. CPU, RAM and datacenter cooling were not
measured and are not estimated here. The Turkish grid factor is applied as a
hypothetical scenario: nothing in the project shows that the Colab accelerator
was powered by the Turkish grid.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results"

# Ember Monthly Electricity Data, Türkiye, "Total generation" rows.
# January–October 2026 is the latest stretch in the file retrieved 2026-12-13
# (host Last-Modified 2026-12-01). Ember's yearly series has no closed 2026
# figure. Intensity is generation-weighted, not a mean of monthly intensities:
# 111.759 MtCO2e / 302.289 TWh = 369.709 gCO2e/kWh.
# This is not a Turkish government reporting factor, and it is not a full year.
FACTOR_G_PER_KWH = 369.709
FACTOR_YEAR = 2026
FACTOR_PERIOD = "2026-01..2026-10"
FACTOR_SOURCE = (
    "Ember Monthly Electricity Data, Türkiye total generation, "
    "Jan-Oct 2026, generation-weighted (retrieved 2026-12-13)"
)
FACTOR_URL = (
    "https://files.ember-energy.org/public-downloads/generation/outputs/"
    "release_generation_monthly_global.csv"
)


def kg_from_wh(wh: float) -> float:
    return wh / 1000.0 * FACTOR_G_PER_KWH / 1000.0


def main():
    out = RESULTS / "carbon_footprint"
    out.mkdir(parents=True, exist_ok=True)
    gpu = pd.read_csv(RESULTS / "egitim_suresi_ve_gpu.csv")
    search = pd.read_csv(RESULTS / "deney_kaynak_kullanimi.csv")
    rows = []
    for _, r in gpu.iterrows():
        wh = float(r.gpu_enerji_Wh)
        rows.append(
            {
                "asama": "final_egitim",
                "model": r.Model,
                "cihaz": r.cihaz,
                "gpu_enerji_Wh": wh,
                "gpu_enerji_kWh": wh / 1000.0,
                "senaryo": "varsayimsal_turkiye_sebekesi",
                "faktor_gCO2e_per_kWh": FACTOR_G_PER_KWH,
                "faktor_yili": FACTOR_YEAR,
                "faktor_donemi": FACTOR_PERIOD,
                "kgCO2e_varsayimsal": kg_from_wh(wh),
                "olculen_kapsam": "yalnizca_GPU",
            }
        )
    for _, r in search.iterrows():
        wh = float(r.gpu_enerji_Wh)
        rows.append(
            {
                "asama": r.asama,
                "model": r.model,
                "cihaz": r.cihaz,
                "gpu_enerji_Wh": wh,
                "gpu_enerji_kWh": wh / 1000.0,
                "senaryo": "varsayimsal_turkiye_sebekesi",
                "faktor_gCO2e_per_kWh": FACTOR_G_PER_KWH,
                "faktor_yili": FACTOR_YEAR,
                "faktor_donemi": FACTOR_PERIOD,
                "kgCO2e_varsayimsal": kg_from_wh(wh),
                "olculen_kapsam": "yalnizca_GPU",
            }
        )
    table = pd.DataFrame(rows)
    total_wh = float(table.gpu_enerji_Wh.sum())
    table.to_csv(out / "orijinal_gpu_karbon.csv", index=False)
    summary = {
        "toplam_gpu_Wh": round(total_wh, 2),
        "toplam_gpu_kWh": round(total_wh / 1000.0, 5),
        "toplam_kgCO2e_varsayimsal": round(kg_from_wh(total_wh), 6),
        "faktor": FACTOR_SOURCE,
        "faktor_url": FACTOR_URL,
        "faktor_donemi": FACTOR_PERIOD,
        "uyari": (
            "Katsayı Ocak-Ekim 2026 üretim ağırlıklıdır; Kasım ve Aralık bu dosyada yoktur, tam yıl değildir. "
            "Colab Tesla T4'ün Türkiye elektrik şebekesinden beslendiği iddia edilmez. "
            "Katsayı yalnızca konum bilinmediği için etiketlenen varsayımsal senaryodur. "
            "CPU, RAM ve soğutma ölçülmemiştir."
        ),
    }
    pd.DataFrame([summary]).to_csv(out / "orijinal_ozet.csv", index=False)
    print(table[["asama", "model", "gpu_enerji_Wh", "kgCO2e_varsayimsal"]].to_string(index=False))
    print(summary)


if __name__ == "__main__":
    main()
