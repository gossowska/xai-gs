from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from confusion_histograms import save_test_histograms
from metrics import confusion_matrix_with_log, print_confusion_matrix
from small_cnn_shared import (
    load_g_band_images,
    load_labels,
    load_normalization_stats,
)


MODEL_NAME = "small_cnn"
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RUNS_DIR = ROOT_DIR / "runs" / MODEL_NAME


def latest_run_dir():
    run_dirs = sorted(p for p in RUNS_DIR.iterdir() if p.is_dir())
    if not run_dirs:
        raise FileNotFoundError(f"No saved runs found in {RUNS_DIR}")
    return run_dirs[-1]


RUN_DIR = latest_run_dir()
MODEL_PATH = RUN_DIR / "final.keras"
STATS_PATH = RUN_DIR / "normalization_stats.npz"
LOGS_DIR = RUN_DIR / "logs"
CONF_VERBOSE_PATH = LOGS_DIR / "conf_verbose"


train_min, train_max = load_normalization_stats(STATS_PATH)
test_images_raw = np.load(DATA_DIR / "sdss_test_images.npy")[:, 1:2, :, :]
test_images = load_g_band_images(DATA_DIR / "sdss_test_images.npy", train_min, train_max)
test_labels = load_labels(DATA_DIR / "sdss_test_labels.npy")
test_dataset = tf.data.Dataset.from_tensor_slices((test_images, test_labels)).batch(32)

model = keras.models.load_model(MODEL_PATH)
loss, accuracy = model.evaluate(test_dataset)
predictions = model.predict(test_images, verbose=0)
y_true = test_labels.astype(int)
y_pred = (predictions[:, 0] >= 0.5).astype(int)
cm = confusion_matrix_with_log(y_true, y_pred, predictions[:, 0], CONF_VERBOSE_PATH)
save_test_histograms(test_images_raw, y_true, y_pred, predictions[:, 0], ROOT_DIR / "last_test_histograms")

print("Loss:", loss)
print("Accuracy:", accuracy)
print_confusion_matrix(cm)
