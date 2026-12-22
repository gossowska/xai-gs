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
from preprocessing import (
    get_normalization_stats,
    load_g_band_images,
    load_labels,
    save_normalization_stats,
)


MODEL_NAME = "small_cnn"
DATA_DIR = ROOT_DIR / "data"
RUNS_DIR = ROOT_DIR / "runs" / MODEL_NAME
RUN_ID = f"{datetime.now().strftime('%Y%m%dT%H%M%S_%f')}_{MODEL_NAME}"
RUN_DIR = RUNS_DIR / RUN_ID

RANDOM_SEED = 13
VALIDATION_FRACTION = 0.2
BATCH_SIZE = 4
EPOCHS = 25
LEARNING_RATE = 3e-4


training_images = np.load(DATA_DIR / "sdss_training_images.npy")
training_labels = load_labels(DATA_DIR / "sdss_training_labels.npy")

RUN_DIR.mkdir(parents=True, exist_ok=False)
STATS_PATH = RUN_DIR / "normalization_stats.npz"
CHECKPOINT_PATH = RUN_DIR / "epoch_{epoch:02d}.keras"
FINAL_MODEL_PATH = RUN_DIR / "final.keras"

if len(training_labels) < 2:
    raise ValueError("Need at least 2 samples to create train/validation splits")

indices = np.random.default_rng(RANDOM_SEED).permutation(len(training_labels))
validation_size = int(round(len(training_labels) * VALIDATION_FRACTION))
validation_size = max(1, min(validation_size, len(training_labels) - 1))
validation_indices = indices[:validation_size]
training_indices = indices[validation_size:]

g_band_training = training_images[training_indices, 1:2, :, :]
train_min, train_max = get_normalization_stats(g_band_training)
save_normalization_stats(STATS_PATH, train_min, train_max)

x_all = load_g_band_images(DATA_DIR / "sdss_training_images.npy", train_min, train_max)
x_train = x_all[training_indices]
x_validation = x_all[validation_indices]
y_train = training_labels[training_indices]
y_validation = training_labels[validation_indices]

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
