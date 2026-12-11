"""Grad-CAM for one EfficientNetB0 trained on the locked hold-out protocol.

The published Colab weights are not in the repository, so this is a new training
run. Test images are used only after early stopping has finished on the
validation split. They are not used to choose the architecture or hyperparameters.
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from common import CLASSES, RESULTS, ROOT, SEED, holdout_frames, metric_dict
from run_cv import train_fold

OUT = RESULTS / "gradcam"
MODEL_PATH = OUT / "efficientnetb0_holdout.keras"


def load_split_images(frame: pd.DataFrame) -> np.ndarray:
    paths = [str(ROOT / p) for p in frame.rel_path]

    def _decode(path):
        img = tf.io.read_file(path)
        img = tf.io.decode_image(img, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, (224, 224), method="bilinear")
        return tf.cast(img, tf.float32) / 255.0

    ds = tf.data.Dataset.from_tensor_slices(paths).map(_decode, num_parallel_calls=tf.data.AUTOTUNE).batch(32)
    return np.concatenate([b.numpy() for b in ds], axis=0)


def last_conv_layer(model):
    base = next(layer for layer in model.layers if "efficientnet" in layer.name)
    for layer in reversed(base.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer
    raise RuntimeError("EfficientNetB0 has no Conv2D layer")


def gradcam(model, image: np.ndarray, class_index: int) -> np.ndarray:
    conv = last_conv_layer(model)
    grad_model = tf.keras.Model(model.inputs, [conv.output, model.output])
    img = tf.constant(image[None, ...])
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img, training=False)
        score = preds[:, class_index]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)
    cam = tf.maximum(cam, 0)
    cam = cam[0] / (tf.reduce_max(cam[0]) + 1e-8)
    cam = tf.image.resize(cam[..., None], (224, 224))[..., 0]
    return cam.numpy()


def overlay(image: np.ndarray, cam: np.ndarray) -> np.ndarray:
    heat = plt.cm.jet(cam)[..., :3]
    return np.clip(0.55 * image + 0.45 * heat, 0, 1)


def save_pair(image, cam, title, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.3))
    axes[0].imshow(image)
    axes[0].set_title("Görüntü")
    axes[1].imshow(overlay(image, cam))
    axes[1].set_title("Grad-CAM")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def choose_examples(frame: pd.DataFrame, proba: np.ndarray) -> pd.DataFrame:
    pred = proba.argmax(axis=1)
    conf = proba.max(axis=1)
    y = frame.label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    work = frame.copy()
    work["y_true"] = y
    work["y_pred"] = pred
    work["confidence"] = conf
    work["correct"] = pred == y
    chosen = []
    for i, cls in enumerate(CLASSES):
        ok = work[(work.y_true == i) & work.correct]
        if len(ok):
            chosen.append(ok.sort_values("confidence", ascending=False).iloc[0])
    wrong = work[~work.correct].sort_values("confidence", ascending=False)
    # Keep a diverse set of high-confidence mistakes, at most two per true class.
    per_class = {c: 0 for c in CLASSES}
    for _, row in wrong.iterrows():
        cls = CLASSES[int(row.y_true)]
        if per_class[cls] >= 2:
            continue
        chosen.append(row)
        per_class[cls] += 1
        if sum(per_class.values()) >= 8:
            break
    return pd.DataFrame(chosen)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, val, test = holdout_frames()
    y_train = train.label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    y_val = val.label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    y_test = test.label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    if MODEL_PATH.exists():
        model = tf.keras.models.load_model(MODEL_PATH)
        seconds = None
    else:
        print("Training EfficientNetB0 for Grad-CAM", flush=True)
        x_train = load_split_images(train)
        x_val = load_split_images(val)
        t0 = time.perf_counter()
        model, seconds, history, weights, restored, e1, e2 = train_fold(
            "EfficientNetB0", x_train, y_train, x_val, y_val, seed=SEED, epoch_cap=None
        )
        seconds = time.perf_counter() - t0
        model.save(MODEL_PATH)
        pd.DataFrame(history).to_csv(OUT / "history.csv", index=False)
        pd.DataFrame(
            [
                {
                    "train_seconds": round(seconds, 1),
                    "epochs_head": e1,
                    "epochs_finetune": e2,
                    "stage1_weights_restored": restored,
                    **{f"class_weight_{c}": weights[i] for i, c in enumerate(CLASSES)},
                }
            ]
        ).to_csv(OUT / "egitim_kaydi.csv", index=False)
    x_test = load_split_images(test)
    proba = model.predict(x_test, batch_size=32, verbose=0)
    pred = proba.argmax(axis=1)
    metrics = metric_dict(y_test, pred)
    pd.DataFrame([{**metrics, "n_test": len(test), "note": "yeniden_egitim_gradcam_modeli"}]).to_csv(
        OUT / "test_metrikleri.csv", index=False
    )
    print(metrics, flush=True)
    layer = last_conv_layer(model)
    (OUT / "conv_katmani.txt").write_text(
        f"Son evrişim katmanı: {layer.name}\n"
        "Grad-CAM, tahmin edilen sınıfın softmax çıktısına göre hesaplanır ve negatif katkılar sıfırlanır.\n",
        encoding="utf-8",
    )
    chosen = choose_examples(test, proba)
    rows = []
    for n, row in enumerate(chosen.itertuples(index=False), start=1):
        idx = test.index[test.rel_path == row.rel_path][0]
        # test was reset, use positional match
        pos = int(np.where(test.rel_path.to_numpy() == row.rel_path)[0][0])
        true_name = CLASSES[int(row.y_true)]
        pred_name = CLASSES[int(row.y_pred)]
        cam = gradcam(model, x_test[pos], int(row.y_pred))
        tag = "dogru" if row.correct else "yanlis"
        fname = f"{n:02d}_{tag}_{true_name}_tahmin_{pred_name}.png"
        title = f"{tag}: gerçek {true_name}, tahmin {pred_name} ({row.confidence:.2f})"
        save_pair(x_test[pos], cam, title, OUT / "ornekler" / fname)
        rows.append(
            {
                "file": fname,
                "rel_path": row.rel_path,
                "true": true_name,
                "pred": pred_name,
                "confidence": round(float(row.confidence), 4),
                "correct": bool(row.correct),
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "secilen_ornekler.csv", index=False)
    print(f"Saved {len(rows)} Grad-CAM figures", flush=True)


if __name__ == "__main__":
    main()
