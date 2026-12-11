"""Stratified 5-fold cross-validation on the 830 development images.

The 147 published test images are excluded. Each fold builds a new model from
ImageNet weights. Augmentation, when the recipe has any, lives inside the model
and Keras applies it only while training. Class weights are computed from that
fold's training labels.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold

from common import (
    CLASSES,
    PROTOCOLS,
    RESULTS,
    SEED,
    build_model,
    class_weights,
    compile_model,
    confusion,
    dump_json,
    GpuSampler,
    load_locked,
    metric_dict,
    open_finetune,
)

OUT = RESULTS / "cross_validation"
CACHE = OUT / "cache" / "dev_images_float32.npy"
PRED = OUT / "predictions"
HIST = OUT / "history"
CM_DIR = OUT / "confusion_matrices"


def load_dev_images(dev: pd.DataFrame) -> np.ndarray:
    if CACHE.exists() and CACHE.stat().st_size > 0:
        images = np.load(CACHE, mmap_mode="r")
        if len(images) == len(dev):
            print(f"Loaded cached images {images.shape}", flush=True)
            return images
    paths = dev.rel_path.tolist()

    def _decode(path):
        img = tf.io.read_file(path)
        img = tf.io.decode_image(img, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, (224, 224), method="bilinear")
        return tf.cast(img, tf.float32) / 255.0

    root = Path(__file__).resolve().parents[2]
    full = [str(root / p) for p in paths]
    ds = tf.data.Dataset.from_tensor_slices(full)
    ds = ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE).batch(32)
    parts = [batch.numpy() for batch in ds]
    images = np.concatenate(parts, axis=0).astype(np.float32)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.save(CACHE, images)
    print(f"Cached images {images.shape} -> {CACHE}", flush=True)
    return images


def epoch_callbacks(patience: int, stage: int):
    def _log(epoch, logs):
        logs = logs or {}
        print(
            f"  stage {stage} epoch {epoch + 1} loss={logs.get('loss', 0):.4f} "
            f"val_loss={logs.get('val_loss', 0):.4f} val_acc={logs.get('val_accuracy', 0):.4f}",
            flush=True,
        )

    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
        tf.keras.callbacks.LambdaCallback(on_epoch_end=_log),
    ]


def train_fold(name: str, x_train, y_train, x_val, y_val, seed: int, epoch_cap: int | None):
    proto = PROTOCOLS[name]
    model, base = build_model(name, seed=seed)
    weights = class_weights(y_train)
    head_epochs = proto["epochs_head"] if epoch_cap is None else min(proto["epochs_head"], epoch_cap)
    ft_epochs = proto["epochs_finetune"] if epoch_cap is None else min(proto["epochs_finetune"], epoch_cap)
    t0 = time.perf_counter()
    if proto["augmentation"] is None:
        # Frozen backbone and no augmentation: stage 1 depends only on GAP features.
        # Training the head on those features matches the full-model stage 1.
        gap = tf.keras.Model(model.input, model.get_layer("gap").output)
        f_train = gap.predict(x_train, batch_size=32, verbose=0)
        f_val = gap.predict(x_val, batch_size=32, verbose=0)
        dense_init = model.get_layer("predictions").get_weights()
        head_in = tf.keras.Input((f_train.shape[1],))
        head_x = tf.keras.layers.Dropout(proto["dropout"])(head_in)
        head_out = tf.keras.layers.Dense(len(CLASSES), activation="softmax", name="predictions")(head_x)
        head = tf.keras.Model(head_in, head_out)
        head.get_layer("predictions").set_weights(dense_init)
        compile_model(head, proto["lr"])
        h1 = head.fit(
            f_train,
            y_train,
            validation_data=(f_val, y_val),
            epochs=head_epochs,
            batch_size=proto["batch_size"],
            class_weight=weights,
            callbacks=epoch_callbacks(proto["patience"], 1),
            verbose=0,
        )
        model.get_layer("predictions").set_weights(head.get_layer("predictions").get_weights())
    else:
        compile_model(model, proto["lr"])
        h1 = model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=head_epochs,
            batch_size=proto["batch_size"],
            class_weight=weights,
            callbacks=epoch_callbacks(proto["patience"], 1),
            verbose=0,
        )
    stage1_weights = model.get_weights()
    stage1_best = float(min(h1.history["val_loss"]))
    open_finetune(base, proto["finetune_layers"], proto["freeze_bn_on_finetune"])
    compile_model(model, proto["finetune_lr"])
    h2 = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=ft_epochs,
        batch_size=proto["batch_size"],
        class_weight=weights,
        callbacks=epoch_callbacks(proto["patience"], 2),
        verbose=0,
    )
    stage2_best = float(min(h2.history["val_loss"]))
    restored = False
    if proto["restore_stage1_if_worse"] and stage1_best < stage2_best:
        model.set_weights(stage1_weights)
        restored = True
    seconds = time.perf_counter() - t0
    history = []
    for stage, hist in ((1, h1.history), (2, h2.history)):
        for i in range(len(hist["loss"])):
            history.append(
                {
                    "stage": stage,
                    "epoch": i + 1,
                    "loss": hist["loss"][i],
                    "accuracy": hist["accuracy"][i],
                    "val_loss": hist["val_loss"][i],
                    "val_accuracy": hist["val_accuracy"][i],
                }
            )
    return model, seconds, history, weights, restored, len(h1.history["loss"]), len(h2.history["loss"])


def save_confusion(cm: np.ndarray, title: str, path: Path):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summarize(fold_df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "train_seconds"]
    rows = []
    for model, part in fold_df.groupby("model"):
        row = {"model": model, "folds": len(part), "total_train_seconds": round(float(part.train_seconds.sum()), 1)}
        for metric in metrics:
            values = part[metric].astype(float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"{metric}_min"] = float(values.min())
            row[f"{metric}_max"] = float(values.max())
        rows.append(row)
    order = {name: i for i, name in enumerate(PROTOCOLS)}
    out = pd.DataFrame(rows)
    return out.sort_values("model", key=lambda s: s.map(order))


def plot_summary(summary: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(summary))
    means = summary.macro_f1_mean.to_numpy()
    stds = summary.macro_f1_std.to_numpy()
    ax.bar(x, means, yerr=stds, color="#2a6f4e", capsize=4, ecolor="#1b1b1b")
    ax.set_xticks(x, summary.model, rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Macro F1")
    ax.set_title("5-fold doğrulama macro F1 (ortalama ± standart sapma)")
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, min(0.97, m + s + 0.03), f"{m:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="One MobileNet fold, one epoch per stage.")
    parser.add_argument("--models", nargs="*", default=list(PROTOCOLS))
    args = parser.parse_args(argv)
    models = ["MobileNetV2"] if args.smoke else args.models
    epoch_cap = 1 if args.smoke else None

    OUT.mkdir(parents=True, exist_ok=True)
    PRED.mkdir(parents=True, exist_ok=True)
    HIST.mkdir(parents=True, exist_ok=True)
    CM_DIR.mkdir(parents=True, exist_ok=True)
    dump_json(
        OUT / "protokol.json",
        {
            "seed": SEED,
            "n_splits": 5,
            "validation": "StratifiedKFold shuffle random_state=42 on development images only",
            "test_images_excluded": 147,
            "framework": f"tensorflow {tf.__version__}",
            "device": "CPU",
            "gpu_available_to_tensorflow": bool(tf.config.list_physical_devices("GPU")),
            "gpu_note": (
                "TensorFlow 2.11 and later does not use a GPU on native Windows. "
                "nvidia-smi readings collected during training are the laptop GPU's observed draw, "
                "not accelerator energy for these runs."
            ),
            "stage1_note": (
                "ResNet50, VGG16 and EfficientNetB0 have augmentation disabled in the selected recipe. "
                "Their frozen-backbone stage is trained on GAP features from one forward pass. "
                "This is the same optimization as the head, not a different model. "
                "MobileNetV2 keeps augmentation inside the network, so its stage 1 runs on images."
            ),
            "protocols": PROTOCOLS,
            "smoke": args.smoke,
        },
    )
    locked = load_locked()
    dev = locked[locked.split == "dev"].reset_index(drop=True)
    if len(dev) != 830:
        raise SystemExit(f"Expected 830 development images, found {len(dev)}")
    test_n = int((locked.split == "test").sum())
    if test_n != 147:
        raise SystemExit(f"Expected 147 test images, found {test_n}")
    images = load_dev_images(dev)
    y = dev.label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_rows = []
    done_path = OUT / "fold_metrics.csv"
    if done_path.exists() and not args.smoke:
        fold_rows = pd.read_csv(done_path).to_dict("records")
        print(f"Resuming from {len(fold_rows)} completed folds", flush=True)

    def already(model, fold):
        return any(r["model"] == model and int(r["fold"]) == fold for r in fold_rows)

    sampler = GpuSampler().start()
    try:
        for fold, (tr, va) in enumerate(skf.split(np.zeros(len(dev)), y)):
            if args.smoke and fold > 0:
                break
            dist = pd.DataFrame({"label": dev.label.to_numpy()[tr]}).label.value_counts().reindex(CLASSES)
            print(f"Fold {fold} train class counts: {dist.to_dict()}", flush=True)
            for name in models:
                if already(name, fold):
                    print(f"Skip {name} fold {fold}", flush=True)
                    continue
                print(f"=== {name} fold {fold} ===", flush=True)
                model, seconds, history, weights, restored, e1, e2 = train_fold(
                    name, images[tr], y[tr], images[va], y[va], seed=SEED + fold, epoch_cap=epoch_cap
                )
                proba = model.predict(images[va], batch_size=32, verbose=0)
                pred = proba.argmax(axis=1)
                metrics = metric_dict(y[va], pred)
                cm = confusion(y[va], pred)
                pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(CM_DIR / f"{name}_fold{fold}.csv")
                save_confusion(cm, f"{name} fold {fold}", CM_DIR / f"{name}_fold{fold}.png")
                pred_df = dev.iloc[va][["rel_path", "label", "source"]].copy()
                pred_df["fold"] = fold
                pred_df["y_true"] = y[va]
                pred_df["y_pred"] = pred
                for i, cls in enumerate(CLASSES):
                    pred_df[f"p_{cls}"] = proba[:, i]
                PRED.mkdir(parents=True, exist_ok=True)
                pred_df.to_csv(PRED / f"{name}_fold{fold}.csv", index=False)
                HIST.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(history).to_csv(HIST / f"{name}_fold{fold}.csv", index=False)
                row = {
                    "model": name,
                    "fold": fold,
                    "n_train": int(len(tr)),
                    "n_val": int(len(va)),
                    "epochs_head": e1,
                    "epochs_finetune": e2,
                    "stage1_weights_restored": restored,
                    "train_seconds": round(seconds, 1),
                    **{f"class_weight_{c}": round(weights[i], 4) for i, c in enumerate(CLASSES)},
                    **metrics,
                }
                fold_rows.append(row)
                pd.DataFrame(fold_rows).to_csv(done_path, index=False)
                print(f"{name} fold {fold} macroF1={metrics['macro_f1']:.4f} acc={metrics['accuracy']:.4f} {seconds:.0f}s", flush=True)
                tf.keras.backend.clear_session()
    finally:
        gpu_summary = sampler.stop()
        dump_json(OUT / "gpu_gozlem.json", {"samples_head": sampler.rows[:3], "summary": gpu_summary, "n_samples": len(sampler.rows)})
        if sampler.rows:
            pd.DataFrame(sampler.rows).to_csv(OUT / "gpu_ornekleri.csv", index=False)

    fold_df = pd.DataFrame(fold_rows)
    if args.smoke:
        print(fold_df.to_string(index=False))
        return
    summary = summarize(fold_df)
    summary.to_csv(OUT / "cv_ozet.csv", index=False)
    plot_summary(summary, OUT / "cv_macro_f1.png")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
