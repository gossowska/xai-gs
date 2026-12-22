from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"

f = np.load(DATA_DIR / "sdss_training_images.npy")
print(f.shape)
image = f[4][1:4]
image = np.transpose(image, (1, 2, 0))  # from (3,48,48) to (48,48,3)
image = image / 100
print(image)
plt.imshow(image)
plt.savefig("output.png")
