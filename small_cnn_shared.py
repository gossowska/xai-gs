import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def renormalize(array, minimum, maximum):
    return (array - minimum) / (maximum - minimum)


def get_normalization_stats(array):
    return array.min(), array.max()


def load_g_band_images(filename, minimum=None, maximum=None):
    images = np.load(filename)
    x_g = images[:, 1:2, :, :]
    if minimum is None or maximum is None:
        minimum, maximum = get_normalization_stats(x_g)
    x_g = renormalize(x_g, minimum, maximum)
    return np.transpose(x_g, (0, 2, 3, 1))


def load_labels(filename):
    labels = np.load(filename)
    return (labels == 1).astype(np.float32)


def make_model_5():
    inputs = keras.Input(shape=(48, 48, 1))
    x = layers.Conv2D(16, 5, strides=1, padding="valid", activation="relu")(inputs)
    x = layers.MaxPooling2D(2, strides=2, padding="valid")(x)
    x = layers.Conv2D(32, 5, strides=1, padding="valid", activation="relu")(x)
    x = layers.MaxPooling2D(2, strides=2, padding="valid")(x)
    x = layers.Flatten()(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs)


def save_normalization_stats(path, minimum, maximum):
    np.savez(path, minimum=minimum, maximum=maximum)


def load_normalization_stats(path):
    stats = np.load(path)
    return float(stats["minimum"]), float(stats["maximum"])
