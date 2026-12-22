from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf
from tensorflow import keras

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from model import make_model_5
from preprocessing import get_normalization_stats, save_normalization_stats
from ex_balanced.read_training_data import load_training_data


MODEL_NAME = "ex_balanced"
RUNS_DIR = ROOT_DIR / "runs" / MODEL_NAME
RUN_ID = f"{datetime.now().strftime('%Y%m%dT%H%M%S_%f')}_{MODEL_NAME}"
RUN_DIR = RUNS_DIR / RUN_ID

RANDOM_SEED = 13
VALIDATION_FRACTION = 0.2
BATCH_SIZE = 16
EPOCHS = 25
LEARNING_RATE = 12e-4


RUN_DIR.mkdir(parents=True, exist_ok=False)
STATS_PATH = RUN_DIR / "normalization_stats.npz"
CHECKPOINT_PATH = RUN_DIR / "epoch_{epoch:02d}.keras"
FINAL_MODEL_PATH = RUN_DIR / "final.keras"

x_train_raw, y_train_raw, x_test_raw, y_test_raw = load_training_data()

if len(y_train_raw) < 2:
    raise ValueError("Need at least 2 samples to create train/validation splits")

indices = np.random.default_rng(RANDOM_SEED).permutation(len(y_train_raw))
validation_size = int(round(len(y_train_raw) * VALIDATION_FRACTION))
validation_size = max(1, min(validation_size, len(y_train_raw) - 1))
validation_indices = indices[:validation_size]
training_indices = indices[validation_size:]

g_train_raw = x_train_raw[training_indices, 1:2, :, :]
g_validation_raw = x_train_raw[validation_indices, 1:2, :, :]

train_min, train_max = get_normalization_stats(g_train_raw)
save_normalization_stats(STATS_PATH, train_min, train_max)

g_train = (g_train_raw - train_min) / (train_max - train_min)
g_validation = (g_validation_raw - train_min) / (train_max - train_min)

x_train = np.transpose(g_train, (0, 2, 3, 1))
x_validation = np.transpose(g_validation, (0, 2, 3, 1))

y_train = y_train_raw[training_indices]
y_validation = y_train_raw[validation_indices]

train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(
    buffer_size=len(x_train),
    seed=RANDOM_SEED,
    reshuffle_each_iteration=True,
).batch(BATCH_SIZE)
validation_dataset = tf.data.Dataset.from_tensor_slices((x_validation, y_validation)).batch(BATCH_SIZE)

model = make_model_5()
model.compile(
    optimizer=keras.optimizers.Adam(LEARNING_RATE),
    loss=keras.losses.BinaryCrossentropy(from_logits=False),
    metrics=[keras.metrics.BinaryAccuracy(name="acc")],
)
model.fit(
    train_dataset,
    epochs=EPOCHS,
    callbacks=[keras.callbacks.ModelCheckpoint(filepath=str(CHECKPOINT_PATH))],
    validation_data=validation_dataset,
)

model.save(FINAL_MODEL_PATH)
