"""Frozen-CNN features classified with an SVM.

Features are ImageNet GAP vectors. The SVM is fit on the development training
split only. C (and the RBF grid) is chosen by validation macro F1. The locked
test set is scored once after that choice. Linear SVM is the pre-specified
primary comparison; RBF is a secondary check and is not used to pick a winner
from the test set.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from common import (
    CLASSES,
    RESULTS,
    ROOT,
    SEED,
    build_model,
    confusion,
    holdout_frames,
    metric_dict,
)

OUT = RESULTS / "svm_comparison"
FEATURE_DIR = OUT / "features"
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
RBF_C = [0.1, 1.0, 10.0]
RBF_GAMMA = ["scale", 0.01]


def load_images(frame: pd.DataFrame) -> np.ndarray:
    paths = [str(ROOT / p) for p in frame.rel_path]

    def _decode(path):
        img = tf.io.read_file(path)
        img = tf.io.decode_image(img, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, (224, 224), method="bilinear")
        return tf.cast(img, tf.float32) / 255.0

    ds = tf.data.Dataset.from_tensor_slices(paths)
    ds = ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE).batch(32)
    return np.concatenate([batch.numpy() for batch in ds], axis=0)


def extract_all(name: str, images: dict[str, np.ndarray], n_train: int, n_val: int) -> dict[str, np.ndarray]:
    cache = FEATURE_DIR / f"{name}.npy"
    expected = n_train + n_val + len(images["test"])
    all_feats = np.load(cache) if cache.exists() else None
    if all_feats is None or len(all_feats) != expected:
        model, _ = build_model(name, seed=SEED)
        gap = tf.keras.Model(model.input, model.get_layer("gap").output)
        stacked = np.concatenate([images["train"], images["val"], images["test"]], axis=0)
        all_feats = gap.predict(stacked, batch_size=32, verbose=0).astype(np.float32)
        FEATURE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(cache, all_feats)
        tf.keras.backend.clear_session()
    return {
        "train": all_feats[:n_train],
        "val": all_feats[n_train:n_train + n_val],
        "test": all_feats[n_train + n_val:],
    }


def pick_linear(x_train, y_train, x_val, y_val):
    rows = []
    best = None
    for c in C_GRID:
        clf = LinearSVC(C=c, class_weight="balanced", dual="auto", max_iter=5000, random_state=SEED)
        clf.fit(x_train, y_train)
        pred = clf.predict(x_val)
        score = metric_dict(y_val, pred)["macro_f1"]
        rows.append({"kernel": "linear", "C": c, "gamma": "", "val_macro_f1": score})
        if best is None or score > best[0]:
            best = (score, c, clf)
    return best[1], rows


def pick_rbf(x_train, y_train, x_val, y_val):
    rows = []
    best = None
    for c in RBF_C:
        for gamma in RBF_GAMMA:
            clf = SVC(kernel="rbf", C=c, gamma=gamma, class_weight="balanced", random_state=SEED)
            clf.fit(x_train, y_train)
            pred = clf.predict(x_val)
            score = metric_dict(y_val, pred)["macro_f1"]
            rows.append({"kernel": "rbf", "C": c, "gamma": str(gamma), "val_macro_f1": score})
            if best is None or score > best[0]:
                best = (score, c, gamma, clf)
    return best[1], best[2], rows


def evaluate(name, kernel, clf, x_test, y_test, params):
    pred = clf.predict(x_test)
    metrics = metric_dict(y_test, pred)
    cm = confusion(y_test, pred)
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(OUT / f"confusion_{name}_{kernel}.csv")
    return {"backbone": name, "kernel": kernel, **params, **metrics, "n_test": int(len(y_test))}


def plot_comparison(svm_df: pd.DataFrame):
    published = pd.read_csv(RESULTS / "model_karsilastirma.csv")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    labels = []
    values = []
    colors = []
    for _, row in published.iterrows():
        labels.append(f"{row.Model}\nCNN")
        values.append(row["F1 (macro)"])
        colors.append("#1b4f72")
    linear = svm_df[svm_df.kernel == "linear"]
    for _, row in linear.iterrows():
        labels.append(f"{row.backbone}\nSVM")
        values.append(row.macro_f1)
        colors.append("#b9770e")
    ax.bar(np.arange(len(values)), values, color=colors)
    ax.set_xticks(np.arange(len(values)), labels, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Test macro F1")
    ax.set_title("Yayınlanan CNN test sonucu ve dondurulmuş özellik + linear SVM")
    fig.tight_layout()
    fig.savefig(OUT / "svm_cnn_karsilastirma.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, val, test = holdout_frames()
    print({k: len(v) for k, v in [("train", train), ("val", val), ("test", test)]}, flush=True)
    frames = {"train": train, "val": val, "test": test}
    images = {k: load_images(v) for k, v in frames.items()}
    y = {k: v.label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy() for k, v in frames.items()}
    search_rows = []
    test_rows = []
    for name in ["MobileNetV2", "ResNet50", "VGG16", "EfficientNetB0"]:
        print(f"=== features {name} ===", flush=True)
        raw = extract_all(name, images, len(train), len(val))
        scaler = StandardScaler()
        x_train = scaler.fit_transform(raw["train"])
        x_val = scaler.transform(raw["val"])
        x_test = scaler.transform(raw["test"])
        c_linear, linear_rows = pick_linear(x_train, y["train"], x_val, y["val"])
        for row in linear_rows:
            row["backbone"] = name
            search_rows.append(row)
        linear = LinearSVC(C=c_linear, class_weight="balanced", dual="auto", max_iter=5000, random_state=SEED)
        linear.fit(x_train, y["train"])
        test_rows.append(evaluate(name, "linear", linear, x_test, y["test"], {"C": c_linear, "gamma": ""}))
        c_rbf, gamma, rbf_rows = pick_rbf(x_train, y["train"], x_val, y["val"])
        for row in rbf_rows:
            row["backbone"] = name
            search_rows.append(row)
        rbf = SVC(kernel="rbf", C=c_rbf, gamma=gamma, class_weight="balanced", random_state=SEED)
        rbf.fit(x_train, y["train"])
        test_rows.append(evaluate(name, "rbf", rbf, x_test, y["test"], {"C": c_rbf, "gamma": gamma}))
        print(test_rows[-2], flush=True)
        print(test_rows[-1], flush=True)
    search_df = pd.DataFrame(search_rows)
    test_df = pd.DataFrame(test_rows)
    search_df.to_csv(OUT / "svm_dogrulama_aramasi.csv", index=False)
    test_df.to_csv(OUT / "svm_test_metrikleri.csv", index=False)
    plot_comparison(test_df)
    note = (
        "Özellikler ImageNet ağırlıklarıyla, fine-tuning olmadan çıkarılmıştır. "
        "StandardScaler yalnızca eğitim bölünmesine oturtulmuştur. "
        "Geliştirme kümesinin train/val kesiti seed=42 ile yeniden üretilmiştir; "
        "orijinal split.csv depoda olmadığı için Colab doğrulama kümesiyle aynı olduğu iddia edilmez. "
        "Test kümesi yayınlanan 147 görüntüdür ve C seçiminde kullanılmamıştır. "
        "Birincil SVM lineerdir.\n"
    )
    (OUT / "protokol.txt").write_text(note, encoding="utf-8")
    print(test_df.to_string(index=False))


if __name__ == "__main__":
    main()
