from pathlib import Path

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "data"
STARS_DIR = DATA_DIR / "stars"
GALAXIES_DIR = DATA_DIR / "galaxies"

TRAIN_STARS = 250
TEST_STARS = 50
TRAIN_GALAXIES = 250
TEST_GALAXIES = 50
RANDOM_SEED = 13


def _load_class_samples(class_dir, train_count, test_count, label):
    files = sorted(class_dir.glob("*.npy"))
    if len(files) < train_count + test_count:
        raise ValueError(f"Not enough samples in {class_dir}: need {train_count + test_count}, found {len(files)}")

    rng = np.random.default_rng(RANDOM_SEED)
    indices = rng.permutation(len(files))
    selected = [files[i] for i in indices[: train_count + test_count]]

    train_files = selected[:train_count]
    test_files = selected[train_count:train_count + test_count]

    x_train = np.stack([np.load(path) for path in train_files])
    x_test = np.stack([np.load(path) for path in test_files])
    y_train = np.full((train_count,), label, dtype=np.float32)
    y_test = np.full((test_count,), label, dtype=np.float32)

    return x_train, y_train, x_test, y_test


def load_training_data():
    star_train, star_train_labels, star_test, star_test_labels = _load_class_samples(STARS_DIR, TRAIN_STARS, TEST_STARS, 1.0)
    galaxy_train, galaxy_train_labels, galaxy_test, galaxy_test_labels = _load_class_samples(GALAXIES_DIR, TRAIN_GALAXIES, TEST_GALAXIES, 0.0)

    x_train = np.concatenate([star_train, galaxy_train], axis=0)
    y_train = np.concatenate([star_train_labels, galaxy_train_labels], axis=0)
    x_test = np.concatenate([star_test, galaxy_test], axis=0)
    y_test = np.concatenate([star_test_labels, galaxy_test_labels], axis=0)

    train_order = np.random.default_rng(RANDOM_SEED).permutation(len(y_train))
    test_order = np.random.default_rng(RANDOM_SEED + 1).permutation(len(y_test))
    return x_train[train_order], y_train[train_order], x_test[test_order], y_test[test_order]


if __name__ == "__main__":
    x_train, y_train, x_test, y_test = load_training_data()
    print("train:", x_train.shape, y_train.shape)
    print("test:", x_test.shape, y_test.shape)
