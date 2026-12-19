# I want a CNN that is small and interpretable
# Frist idea: https://medium.com/@myringoleMLGOD/simple-convolutional-neural-network-cnn-for-dummies-in-pytorch-a-step-by-step-guide-6f4109f6df80

from pathlib import Path

import tensorflow as tf

from tensorflow import keras

from tensorflow.keras import layers
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# linear scaling of pixel values using training-set min/max -> 0 - 1
def renormalize(array, minimum, maximum):
    return (array - minimum) / (maximum - minimum)

# "sdss_training_images.npy"
# "sdss_test_images.npy"
def prepare_g_band_images(filename, minimum=None, maximum=None):
    # load images
    # discard all bands but g
    # linear scaling
    # (N, C, D, D) -> (N, D, D, C)
    images = np.load(DATA_DIR / filename) # (100, 5, 48, 48)
    x_g = images[:, 1:2, :, :]
    if minimum is None or maximum is None:
        minimum = x_g.min()
        maximum = x_g.max()
    x_g = renormalize(x_g, minimum, maximum)
    return tf.transpose(x_g, perm=[0, 2, 3, 1])

# "sdss_training_labels.npy"
# "sdss_test_labels.npy"
def prepare_labels(filename):
    labels = np.load(filename)  # training: 1 - s, -1 - g (23-77)
    return (labels == 1).astype(np.float32)

def predict_nth_image(images, m, n):
    image = images[n:n+1]
    prediction = m.predict(image, verbose=0)
    score = float(np.squeeze(prediction))
    print(f"Image #{n}")
    print(f"Score: {score:.4f}")
    return score

# 48x48
# Conv_1 5x5 -> 44x44
# MaxPool -> 22x22
# Conv_2 5x5 -> 18x18
# MaxPool -> 9x9
def make_model_5():
    inputs = keras.Input(shape=(48, 48, 1))
    x = layers.Conv2D(16, 5, strides=1, padding="valid", activation="relu")(inputs)
    x = layers.MaxPooling2D(2, strides=2, padding="valid")(x)
    x = layers.Conv2D(32, 5, strides=1, padding="valid", activation="relu")(x)
    x = layers.MaxPooling2D(2, strides=2, padding="valid")(x)
    x = layers.Flatten()(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs)

# ------ train
x_dataset = tf.data.Dataset.from_tensor_slices((
    prepare_g_band_images("sdss_training_images.npy"),
    prepare_labels("sdss_training_labels.npy")
)) # always the same
x_dataset_validation = x_dataset.take(20).batch(4)
x_dataset_training = x_dataset.skip(20).batch(4)

callbacks = [
    keras.callbacks.ModelCheckpoint("save_at_{epoch}.keras"),
]
model = make_model_5()
model.compile(
    optimizer=keras.optimizers.Adam(3e-4),
    loss=keras.losses.BinaryCrossentropy(from_logits=False),
    metrics=[keras.metrics.BinaryAccuracy(name="acc")],
)
model.fit(
    x_dataset_training,
    epochs=25,
    callbacks=callbacks,
    validation_data=x_dataset_validation,
)

# ------ test
train_images = np.load(DATA_DIR / "sdss_training_images.npy")[:, 1:2, :, :]
train_min = train_images.min()
train_max = train_images.max()
test_images = prepare_g_band_images("sdss_test_images.npy", train_min, train_max)
test_labels = prepare_labels("sdss_test_labels.npy")
loss, accuracy = model.evaluate(test_images, test_labels)
print("Loss:", loss)
print("Accuracy:", accuracy)

score = predict_nth_image(test_images, model, 0)
print(f"This image is {100 * (1 - score):.2f}% g and {100 * score:.2f}% s.")
