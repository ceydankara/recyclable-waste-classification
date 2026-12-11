"""Statistical analysis that does not refit models on the test set.

Bootstrap confidence intervals and McNemar tests use the published test
predictions in results/test_tahminleri.csv. ROC and precision-recall curves are
computed only when 5-fold out-of-fold probabilities exist. Those curves describe
the development-set cross-validation, not the original Colab checkpoints.
The original files stored only the winning-class confidence, which is not enough
for a multiclass ROC.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from sklearn.metrics import accuracy_score, f1_score as sklearn_f1, precision_score, recall_score

CLASSES = ["Cardboard", "Glass", "Metal", "Paper", "Plastic"]
RESULTS = Path(__file__).resolve().parents[2] / "results"


def metric_dict(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(sklearn_f1(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(sklearn_f1(y_true, y_pred, average="weighted", zero_division=0)),
    }

OUT = RESULTS / "statistical_analysis"
PRED = RESULTS / "test_tahminleri.csv"
CV_PRED = RESULTS / "cross_validation" / "predictions"
MODELS = ["EfficientNetB0", "MobileNetV2", "ResNet50", "VGG16"]
N_BOOT = 10000
SEED = 42


def load_published() -> pd.DataFrame:
    df = pd.read_csv(PRED)
    df["y"] = df.label.map({c: i for i, c in enumerate(CLASSES)})
    if df.y.isna().any():
        raise SystemExit("Unexpected label in test predictions")
    return df


def bootstrap_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, rng: np.random.Generator) -> dict:
    n = len(y_true)
    scores = np.empty(N_BOOT, dtype=np.float64)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        scores[i] = sklearn_f1(y_true[idx], y_pred[idx], average="macro", zero_division=0)
    point = float(sklearn_f1(y_true, y_pred, average="macro", zero_division=0))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return {
        "macro_f1": point,
        "boot_mean": float(scores.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_bootstrap": N_BOOT,
        "seed": SEED,
        "n_test": int(n),
    }


def mcnemar(y_true, pred_a, pred_b) -> dict:
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b = int((~correct_a & correct_b).sum())  # A wrong, B correct
    c = int((correct_a & ~correct_b).sum())  # A correct, B wrong
    n_disc = b + c
    if n_disc == 0:
        pvalue = 1.0
    else:
        pvalue = float(binomtest(b, n_disc, 0.5, alternative="two-sided").pvalue)
    return {
        "a_wrong_b_correct": b,
        "a_correct_b_wrong": c,
        "discordant": n_disc,
        "exact_pvalue": pvalue,
    }


def published_analysis():
    df = load_published()
    y = df.y.to_numpy()
    rng = np.random.default_rng(SEED)
    rows = []
    preds = {}
    for model in MODELS:
        pred = df[f"{model}_tahmin"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        preds[model] = pred
        metrics = metric_dict(y, pred)
        boot = bootstrap_macro_f1(y, pred, rng)
        rows.append({"model": model, **metrics, **boot})
    boot_df = pd.DataFrame(rows)
    boot_df.to_csv(OUT / "bootstrap_macro_f1.csv", index=False)

    pairs = []
    for other in MODELS:
        if other == "EfficientNetB0":
            continue
        row = mcnemar(y, preds["EfficientNetB0"], preds[other])
        row.update({"model_a": "EfficientNetB0", "model_b": other})
        pairs.append(row)
    pair_df = pd.DataFrame(pairs)
    pair_df.to_csv(OUT / "mcnemar_efficientnet.csv", index=False)
    return boot_df, pair_df


def oof_curves():
    frames = []
    for model in MODELS:
        parts = [pd.read_csv(CV_PRED / f"{model}_fold{k}.csv") for k in range(5)]
        part = pd.concat(parts, ignore_index=True)
        if part.rel_path.duplicated().any():
            raise SystemExit(f"Duplicate out-of-fold rows for {model}")
        part["model"] = model
        frames.append(part)
    # Same images in every model; check the first.
    base_paths = frames[0].rel_path.tolist()
    for part in frames[1:]:
        if part.rel_path.tolist() != base_paths:
            # Order may differ by fold concatenation if fold loops match. They should.
            raise SystemExit("Out-of-fold path order differs across models")
    y = frames[0].y_true.to_numpy()
    y_bin = label_binarize(y, classes=list(range(len(CLASSES))))
    auc_rows = []
    ap_rows = []
    fig_roc, ax_roc = plt.subplots(figsize=(7, 5.5))
    fig_pr, ax_pr = plt.subplots(figsize=(7, 5.5))
    colors = ["#1b4f72", "#196f3d", "#b9770e", "#6c3483"]
    for model, part, color in zip(MODELS, frames, colors):
        proba = part[[f"p_{c}" for c in CLASSES]].to_numpy()
        auc_rows.append(
            {
                "model": model,
                "split": "development_out_of_fold",
                "roc_auc_macro_ovr": float(roc_auc_score(y, proba, multi_class="ovr", average="macro")),
                "roc_auc_weighted_ovr": float(roc_auc_score(y, proba, multi_class="ovr", average="weighted")),
            }
        )
        fpr, tpr, _ = roc_curve(y_bin.ravel(), proba.ravel())
        ax_roc.plot(fpr, tpr, color=color, label=f"{model} micro {roc_auc_score(y_bin, proba, average='micro'):.3f}")
        for i, cls in enumerate(CLASSES):
            ap = float(average_precision_score(y_bin[:, i], proba[:, i]))
            ap_rows.append({"model": model, "class": cls, "average_precision": ap, "support": int(y_bin[:, i].sum())})
            if cls == "Glass":
                prec, rec, _ = precision_recall_curve(y_bin[:, i], proba[:, i])
                ax_pr.plot(rec, prec, color=color, label=f"{model} AP={ap:.3f}")
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.set_title("Out-of-fold micro-average ROC (geliştirme kümesi)")
    ax_roc.legend(fontsize=8)
    fig_roc.tight_layout()
    fig_roc.savefig(OUT / "roc_oof_micro.png", dpi=150)
    plt.close(fig_roc)
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Glass sınıfı precision-recall (out-of-fold)")
    ax_pr.set_xlim(0, 1)
    ax_pr.set_ylim(0, 1)
    ax_pr.legend(fontsize=8)
    fig_pr.tight_layout()
    fig_pr.savefig(OUT / "pr_glass_oof.png", dpi=150)
    plt.close(fig_pr)

    # Per-class ROC for EfficientNet, the reference model.
    eff = frames[0]
    proba = eff[[f"p_{c}" for c in CLASSES]].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for i, cls in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], proba[:, i])
        auc = roc_auc_score(y_bin[:, i], proba[:, i])
        ax.plot(fpr, tpr, label=f"{cls} {auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_title("EfficientNetB0 sınıf bazında ROC (out-of-fold)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "roc_efficientnet_oof_sinif.png", dpi=150)
    plt.close(fig)

    pd.DataFrame(auc_rows).to_csv(OUT / "roc_auc_oof.csv", index=False)
    pd.DataFrame(ap_rows).to_csv(OUT / "average_precision_oof.csv", index=False)
    note = OUT / "roc_kapsami.txt"
    note.write_text(
        "ROC ve precision-recall eğrileri, 830 geliştirme görüntüsünün 5-fold "
        "out-of-fold olasılıklarından üretildi. Test kümesi bu hesapta yoktur. "
        "Orijinal Colab modellerinin tam olasılık vektörleri kaydedilmediği için "
        "yayınlanan test tahminlerinden ROC-AUC hesaplanamaz. Early stopping, "
        "skorlanan doğrulama fold'unun kaybına baktığı için bu eğriler hafif iyimser olabilir.\n",
        encoding="utf-8",
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    boot, pairs = published_analysis()
    print(boot[["model", "macro_f1", "ci95_low", "ci95_high"]].to_string(index=False))
    print(pairs.to_string(index=False))
    expected = [CV_PRED / f"{model}_fold{k}.csv" for model in MODELS for k in range(5)]
    if all(p.exists() for p in expected):
        oof_curves()
        print("OOF ROC/PR written")
    else:
        (OUT / "roc_kapsami.txt").write_text(
            "Out-of-fold ROC henüz üretilmedi: 5-fold olasılık dosyaları eksik. "
            "Orijinal test tahminlerinde yalnızca kazanan sınıfın güven skoru vardır; "
            "bu skorla multiclass ROC-AUC hesaplanmadı.\n",
            encoding="utf-8",
        )
        print("OOF files incomplete; ROC skipped")


if __name__ == "__main__":
    main()
