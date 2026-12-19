from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

test = np.load(DATA_DIR / "sdss_test_labels.npy")
print(test)
