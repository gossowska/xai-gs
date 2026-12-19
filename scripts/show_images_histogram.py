from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
IMAGES_PATH = DATA_DIR / "sdss_training_images.npy"

IMAGE_INDICES = [0, 3, 4, 9]
BAND_INDEX = 1  # g band
BINS = 120
X_RANGE = (24, 26)


def main():
    images = np.load(IMAGES_PATH)
    fig, axes = plt.subplots(3, 2, figsize=(10, 10), sharex=True, sharey=True)
    axes = axes.ravel()

    for ax, image_index in zip(axes, IMAGE_INDICES):
        values = images[image_index, BAND_INDEX].ravel()
        ax.hist(values, bins=BINS, range=X_RANGE)
        ax.set_title(f"Image {image_index}")
        ax.set_xlim(*X_RANGE)

    last_used_row_start = ((len(IMAGE_INDICES) - 1) // 2) * 2
    for ax in axes[last_used_row_start:last_used_row_start + 2]:
        ax.set_xlabel("Pixel value")
        ax.tick_params(axis="x", labelbottom=True)

    for ax in axes[len(IMAGE_INDICES):]:
        ax.axis("off")

    fig.supylabel("Count")
    fig.tight_layout()
    fig.savefig("histogram_temp.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
