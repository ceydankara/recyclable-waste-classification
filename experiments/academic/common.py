"""Shared protocol for the academic extension.

Training recipes are copied from the existing notebooks. They are not unified:
MobileNetV2 comes from notebook 01; ResNet50, VGG16 and EfficientNetB0 use the
hyperparameters selected in notebook 02 (EfficientNetB0 search, augmentation off).
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
LOCKED_SPLIT = RESULTS / "cross_validation" / "locked_split.csv"
HOLDOUT_SPLIT = RESULTS / "cross_validation" / "holdout_dev_split.csv"
CLASSES = ["Cardboard", "Glass", "Metal", "Paper", "Plastic"]
SEED = 42
IMG_SIZE = 224

# Notebook 02, cell 17 output. Applied to ResNet50, VGG16 and EfficientNetB0.
NOTEBOOK02_HP = {
    "lr": 1e-3,
    "batch_size": 16,
    "dropout": 0.5,
    "patience": 3,
    "augmentation": None,
    "epochs_head": 15,
    "epochs_finetune": 10,
    "finetune_lr": 1e-5,
    "freeze_bn_on_finetune": True,
    "restore_stage1_if_worse": True,
}

PROTOCOLS = {
    "MobileNetV2": {
        "source": "01_veri_hazirlama_ve_mobilenetv2.ipynb",
        "preprocess": "minus1_1",
        "lr": 1e-3,
        "batch_size": 32,
        "dropout": 0.3,
        "patience": 5,
        "augmentation": "flip_hv_rotation_zoom_contrast",
        "epochs_head": 15,
        "epochs_finetune": 10,
        "finetune_lr": 1e-5,
        "finetune_layers": 30,
        "freeze_bn_on_finetune": False,
        "restore_stage1_if_worse": False,
    },
    "ResNet50": {**NOTEBOOK02_HP, "source": "02_mimariler_ve_hiperparametre.ipynb", "preprocess": "caffe", "finetune_layers": 30},
    "VGG16": {**NOTEBOOK02_HP, "source": "02_mimariler_ve_hiperparametre.ipynb", "preprocess": "caffe", "finetune_layers": 4},
    "EfficientNetB0": {**NOTEBOOK02_HP, "source": "02_mimariler_ve_hiperparametre.ipynb", "preprocess": "zero_255", "finetune_layers": 30},
}


def load_locked() -> pd.DataFrame:
    df = pd.read_csv(LOCKED_SPLIT)
    missing = [c for c in CLASSES if c not in set(df.label)]
    if missing:
        raise RuntimeError(f"Missing classes in locked split: {missing}")
    return df


def holdout_frames(df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Original test set plus a new stratified 683/147 split of the 830 development images.

    split.csv from the Colab run is not in the repository, so the development
    train/validation cut is recreated at the same sizes. It is not claimed to be
    the identical image list as the original validation fold.
    """
    if HOLDOUT_SPLIT.exists():
        parts = pd.read_csv(HOLDOUT_SPLIT)
    else:
        df = load_locked() if df is None else df
        dev = df[df.split == "dev"].reset_index(drop=True)
        test = df[df.split == "test"].reset_index(drop=True)
        train, val = train_test_split(dev, test_size=147, stratify=dev.label, random_state=SEED)
        parts = pd.concat(
            [train.assign(holdout="train"), val.assign(holdout="val"), test.assign(holdout="test")],
            ignore_index=True,
        )
        HOLDOUT_SPLIT.parent.mkdir(parents=True, exist_ok=True)
        parts.to_csv(HOLDOUT_SPLIT, index=False)
    return (
        parts[parts.holdout == "train"].reset_index(drop=True),
        parts[parts.holdout == "val"].reset_index(drop=True),
        parts[parts.holdout == "test"].reset_index(drop=True),
    )


def class_weights(labels: np.ndarray) -> dict[int, float]:
    weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=labels)
    return {int(i): float(w) for i, w in enumerate(weights)}


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))


@tf.keras.utils.register_keras_serializable(package="waste")
class CaffePreprocess(tf.keras.layers.Layer):
    """0-1 RGB to the caffe BGR mean-subtracted input used by Keras ResNet50 and VGG16."""

    def call(self, x):
        x = tf.reverse(x, axis=[-1]) * 255.0
        mean = tf.constant([103.939, 116.779, 123.68], dtype=x.dtype)
        return x - mean


def make_augment():
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="augmentation",
    )


def build_model(name: str, seed: int = SEED):
    proto = PROTOCOLS[name]
    tf.keras.backend.clear_session()
    tf.random.set_seed(seed)
    backbones = {
        "MobileNetV2": tf.keras.applications.MobileNetV2,
        "ResNet50": tf.keras.applications.ResNet50,
        "VGG16": tf.keras.applications.VGG16,
        "EfficientNetB0": tf.keras.applications.EfficientNetB0,
    }
    base = backbones[name](input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = inputs
    if proto["augmentation"]:
        x = make_augment()(x)
    if proto["preprocess"] == "minus1_1":
        x = tf.keras.layers.Rescaling(2.0, offset=-1.0, name="to_minus1_1")(x)
    elif proto["preprocess"] == "caffe":
        x = CaffePreprocess(name="caffe_preprocess")(x)
    elif proto["preprocess"] == "zero_255":
        x = tf.keras.layers.Rescaling(255.0, name="to_0_255")(x)
    else:
        raise ValueError(proto["preprocess"])
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(proto["dropout"])(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax", name="predictions")(x)
    model = tf.keras.Model(inputs, outputs, name=f"{name.lower()}_waste")
    return model, base


def compile_model(model, lr: float):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def open_finetune(base, n_open: int, freeze_bn: bool):
    base.trainable = True
    cutoff = len(base.layers) - n_open
    for i, layer in enumerate(base.layers):
        trainable = i >= cutoff
        if freeze_bn and isinstance(layer, tf.keras.layers.BatchNormalization):
            trainable = False
        layer.trainable = trainable


def callbacks(patience: int):
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]


class GpuSampler:
    """Samples nvidia-smi. On this machine TensorFlow cannot place ops on the GPU."""

    def __init__(self, interval: float = 2.0):
        self.interval = interval
        self.rows: list[dict] = []
        self._stop = threading.Event()
        self._thread = None
        self.t0 = None

    def start(self):
        self.t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        while not self._stop.is_set():
            self.rows.append(self._sample())
            self._stop.wait(self.interval)

    def _sample(self) -> dict:
        stamp = round(time.perf_counter() - (self.t0 or time.perf_counter()), 2)
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=power.draw,utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
            ).strip().splitlines()[0]
            power, util, mem = [float(p.strip()) for p in out.split(",")]
            return {"t_s": stamp, "power_W": power, "util_pct": util, "memory_MiB": mem, "ok": True}
        except Exception as exc:  # noqa: BLE001
            return {"t_s": stamp, "power_W": None, "util_pct": None, "memory_MiB": None, "ok": False, "error": str(exc)}

    def stop(self) -> dict:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        ok = [r for r in self.rows if r.get("ok") and r["power_W"] is not None]
        if not ok:
            return {"gpu_samples": 0}
        power = np.array([r["power_W"] for r in ok], dtype=float)
        util = np.array([r["util_pct"] for r in ok], dtype=float)
        return {
            "gpu_samples": len(ok),
            "gpu_power_mean_W": round(float(power.mean()), 2),
            "gpu_power_max_W": round(float(power.max()), 2),
            "gpu_util_mean_pct": round(float(util.mean()), 2),
            "gpu_memory_max_MiB": round(float(max(r["memory_MiB"] for r in ok)), 1),
        }


def dump_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
