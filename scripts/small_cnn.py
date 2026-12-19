from pathlib import Path

# I want a CNN that is small and interpretable
# Frist idea: https://medium.com/@myringoleMLGOD/simple-convolutional-neural-network-cnn-for-dummies-in-pytorch-a-step-by-step-guide-6f4109f6df80
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# linear scaling of pixel values using training-set min/max -> 0 - 1
def renormalize(array, minimum, maximum):
    return (array - minimum) / (maximum - minimum)

training_images = np.load(DATA_DIR / "sdss_training_images.npy") # (100, 5, 48, 48)
training_labels = np.load(DATA_DIR / "sdss_training_labels.npy") # 1 - s, -1 - g (23-77)

x_g = training_images[:, 1:2, :, :] # g band
x_g_min = x_g.min()
x_g_max = x_g.max()
x_g = renormalize(x_g, x_g_min, x_g_max)
x_g = np.transpose(x_g, (0, 2, 3, 1))
print(x_g.shape) # (100, 48, 48, 1)
training_labels = (training_labels == 1).astype(np.float32)
x_dataset = tf.data.Dataset.from_tensor_slices((x_g, training_labels)) # zawsze to samo
x_dataset_validation = x_dataset.take(20)
x_dataset_training = x_dataset.skip(20)

# class Rotate90(tf.keras.layers.Layer):
#   def call(self, x, training=True):
#     def rotate_one(img):
#       k = tf.random.uniform([], 0, 4, dtype=tf.int32)
#       return tf.switch_case(
#         k,
#         branch_fns=[
#           lambda: img,
#           lambda: tf.image.rot90(img, k=1),
#           lambda: tf.image.rot90(img, k=2),
#           lambda: tf.image.rot90(img, k=3),
#         ],
#       )
#
#     def aug():
#         # return tf.map_fn(rotate_one, x)
#         return rotate_one(x)
#
#     return tf.cond(tf.cast(training, tf.bool), aug, lambda: x)
#
# data_augmentation_layers = [
#     layers.RandomFlip(),
#     Rotate90(),
# ]
#
# def data_augmentation(images):
#   for layer in data_augmentation_layers:
#     images = layer(images)
#   return images

# pre-aug
# plt.figure(figsize=(10, 10))
# for i, (image, label) in enumerate(x_dataset_training.take(9)):
#         ax = plt.subplot(3, 3, i + 1)
#         plt.imshow(np.array(image), cmap="gray")
#         plt.title(str(label.numpy()))
#         plt.axis("off")
#         print(image.shape)
# plt.savefig("filename.png")
#
# augmented_train_ds = x_dataset_training.map(lambda x, y: (data_augmentation(x), y))
# plt.figure(figsize=(10, 10))
# for i, (image, label) in enumerate(augmented_train_ds.take(9)):
#         ax = plt.subplot(3, 3, i + 1)
#         plt.imshow(np.array(image), cmap="gray")
#         plt.title(str(label.numpy()))
#         plt.axis("off")
#         print(image.shape)
# plt.savefig("filename_aug.png")

# i removed shuffle:
#x_dataset = tf.data.Dataset.from_tensor_slices((x_g, training_labels)).shuffle(100).batch(1)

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

print(make_model_5().summary())

x_dataset_training = x_dataset_training.batch(4)
x_dataset_validation = x_dataset_validation.batch(4)

epochs = 25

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
    epochs=epochs,
    callbacks=callbacks,
    validation_data=x_dataset_validation,
)

test_images = np.load(DATA_DIR / "sdss_test_images.npy")[1:2]
test_labels = np.load(DATA_DIR / "sdss_test_labels.npy")[1:2]

x_g = test_images[:, 1:2, :, :] # g band
x_g = renormalize(x_g, x_g_min, x_g_max)
x_g = np.transpose(x_g, (0, 2, 3, 1))
print(x_g.shape) # (100, 48, 48, 1)

test_labels = (test_labels == 1).astype(np.float32)

# img = plt.imshow(test_images)
#
# img_array = keras.utils.img_to_array(img)
# img_array = keras.ops.expand_dims(img_array, 0)  # Create batch axis


predictions = model.predict(x_g)
score = float(predictions[0][0])
print(f"This image is {100 * (1 - score):.2f}% g and {100 * score:.2f}% s.")
print(test_labels)

# input 48x48
# Conv_1 3x3 -> 46x46
# MaxPool -> 23x23
# Conv_2 3x3 -> 21x21
# MaxPool -> 10x10 ?
# Conv_3 3x3 -> 8x8
# MaxPool -> 4x4
# Flatten

# https://keras.io/examples/vision/image_classification_from_scratch/

def predict_for_epoch_n(n):
    model = keras.models.load_model(f"save_at_{n}.keras")
    predictions = model.predict(x_dataset_validation)
    return predictions

loss, accuracy = model.evaluate(x_g, test_labels)

print("Loss:", loss)
print("Accuracy:", accuracy)
#https://keras.io/api/metrics/classification_metrics/
