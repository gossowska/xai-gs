from pathlib import Path
import sys

import numpy as np
import tensorflow as tf
from tensorflow import keras

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from confusion_histograms import save_test_histograms
from metrics import binary_balanced_accuracy_score, binary_f1_score, binary_precision_score, binary_recall_score, confusion_matrix_with_log, print_confusion_matrix, write_confusion_stats_csv, write_model_summary_csv
from preprocessing import load_normalization_stats
from ex_balanced.read_training_data import load_training_data


MODEL_NAME = "ex_balanced"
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
CONF_STATS_PATH = LOGS_DIR / "conf_stats.csv"
ACC_STATS_PATH = LOGS_DIR / "acc_stats"
SUMMARY_PATH = LOGS_DIR / "summary.csv"


x_train_raw, y_train_raw, x_test_raw, y_test_raw = load_training_data()
train_min, train_max = load_normalization_stats(STATS_PATH)

g_test_raw = x_test_raw[:, 1:2, :, :]
test_images = (g_test_raw - train_min) / (train_max - train_min)
test_images = np.transpose(test_images, (0, 2, 3, 1))
test_dataset = tf.data.Dataset.from_tensor_slices((test_images, y_test_raw)).batch(32)

model = keras.models.load_model(MODEL_PATH)
model.summary()
write_model_summary_csv(model, SUMMARY_PATH)
loss, accuracy = model.evaluate(test_dataset)
predictions = model.predict(test_images, verbose=0)
y_true = y_test_raw.astype(int)
y_pred = (predictions[:, 0] >= 0.5).astype(int)
cm = confusion_matrix_with_log(y_true, y_pred, predictions[:, 0], g_test_raw, CONF_VERBOSE_PATH)
write_confusion_stats_csv(y_true, y_pred, g_test_raw, CONF_STATS_PATH)
save_test_histograms(g_test_raw, y_true, y_pred, predictions[:, 0], ROOT_DIR / "last_test_histograms")

print("Loss:", loss)
print("Accuracy:", accuracy)
print("Balanced accuracy:", binary_balanced_accuracy_score(y_true, y_pred))
print("Precision:", binary_precision_score(y_true, y_pred))
print("Recall:", binary_recall_score(y_true, y_pred))
print("F1:", binary_f1_score(y_true, y_pred))
print_confusion_matrix(cm)

LOGS_DIR.mkdir(parents=True, exist_ok=True)
with ACC_STATS_PATH.open("w", encoding="utf-8") as f:
    f.write("metric,value\n")
    f.write(f"loss,{loss:.2f}\n")
    f.write(f"accuracy,{accuracy:.2f}\n")
    f.write(f"balanced_accuracy,{binary_balanced_accuracy_score(y_true, y_pred):.2f}\n")
    f.write(f"precision,{binary_precision_score(y_true, y_pred):.2f}\n")
    f.write(f"recall,{binary_recall_score(y_true, y_pred):.2f}\n")
    f.write(f"f1,{binary_f1_score(y_true, y_pred):.2f}\n")
