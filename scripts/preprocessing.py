import numpy as np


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


def save_normalization_stats(path, minimum, maximum):
    np.savez(path, minimum=minimum, maximum=maximum)


def load_normalization_stats(path):
    stats = np.load(path)
    return float(stats["minimum"]), float(stats["maximum"])
