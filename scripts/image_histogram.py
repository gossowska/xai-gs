import numpy as np
from matplotlib import pyplot as plt


def plot_image_histogram(image, bins=120, title=None, x_range=(24, 26), y_range=None):
    values = np.asarray(image).ravel()
    plt.hist(values, bins=bins, range=x_range)
    plt.xlabel("Pixel value")
    plt.ylabel("Count")
    if title is not None:
        plt.title(title)
    plt.xlim(*x_range)
    if y_range is not None:
        plt.ylim(*y_range)
    plt.savefig("histogram_temp.png")
    plt.close()
