from tensorflow import keras
from tensorflow.keras import layers


def make_model_5():
    inputs = keras.Input(shape=(48, 48, 1))
    x = layers.Conv2D(16, 5, strides=1, padding="valid", activation="relu")(inputs)
    x = layers.MaxPooling2D(2, strides=2, padding="valid")(x)
    x = layers.Conv2D(32, 5, strides=1, padding="valid", activation="relu")(x)
    x = layers.MaxPooling2D(2, strides=2, padding="valid")(x)
    x = layers.Flatten()(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs)
