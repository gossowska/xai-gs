import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_test_histograms(images, y_true, y_pred, y_score, output_dir, x_range=(24, 26), bins=120):
    output_dir = Path(output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)

    folders = {
        (0, 0): output_dir / "g_g",
        (0, 1): output_dir / "g_s",
        (1, 0): output_dir / "s_g",
        (1, 1): output_dir / "s_s",
    }
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    for i, (image, true_label, pred_label, score) in enumerate(zip(images, y_true, y_pred, y_score)):
        folder = folders[(int(true_label), int(pred_label))]
        actual = "g" if int(true_label) == 0 else "s"
        predicted = "g" if int(pred_label) == 0 else "s"
        values = np.asarray(image).ravel()

        fig, ax = plt.subplots(figsize=(4, 3))
        ax.hist(values, bins=bins, range=x_range)
        ax.set_xlim(*x_range)
        ax.set_title(f"{i}: {score * 100:.2f}%")
        fig.tight_layout()
        fig.savefig(folder / f"{actual}_{predicted}_{i}.png")
        plt.close(fig)
