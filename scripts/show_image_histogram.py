from pathlib import Path

import numpy as np

from image_histogram import plot_image_histogram


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
IMAGES_PATH = DATA_DIR / "sdss_training_images.npy"

IMAGE_INDEX = 7
BAND_INDEX = 1  # g band
BINS = 30


def main():
    images = np.load(IMAGES_PATH)
    image = images[IMAGE_INDEX, BAND_INDEX]
    plot_image_histogram(image, bins=BINS, title=f"Image {IMAGE_INDEX}, band {BAND_INDEX}")


if __name__ == "__main__":
    main()
