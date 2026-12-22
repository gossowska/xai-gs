from pathlib import Path
import csv

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def print_confusion_matrix(cm, labels=(0, 1), names=("g", "s")):
    print("Confusion matrix:")
    print(f"{'':14}pred {names[0]:>2}  pred {names[1]:>2}")
    for label, name, row in zip(labels, names, cm):
        print(f"true {name} ({label})     {row[0]:>6}  {row[1]:>6}")


def binary_f1_score(y_true, y_pred):
    return f1_score(y_true, y_pred)


def binary_balanced_accuracy_score(y_true, y_pred):
    return balanced_accuracy_score(y_true, y_pred)


def binary_precision_score(y_true, y_pred):
    return precision_score(y_true, y_pred)


def binary_recall_score(y_true, y_pred):
    return recall_score(y_true, y_pred)


def confusion_matrix_with_log(y_true, y_pred, y_score, images, log_path, labels=(0, 1)):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    images = np.asarray(images)
    raw_means = images.reshape(images.shape[0], -1).mean(axis=1)
    raw_stds = images.reshape(images.shape[0], -1).std(axis=1)
    raw_mins = images.reshape(images.shape[0], -1).min(axis=1)
    raw_maxs = images.reshape(images.shape[0], -1).max(axis=1)

    with log_path.open("w", encoding="utf-8") as f:
        tn, fp, fn, tp = cm.ravel()
        f.write(f"tn {tn}\n")
        f.write(f"fp {fp}\n")
        f.write(f"fn {fn}\n")
        f.write(f"tp {tp}\n")
        for i, (true_label, pred_label, score, mean, std, min_value, max_value) in enumerate(zip(y_true, y_pred, y_score, raw_means, raw_stds, raw_mins, raw_maxs)):
            if true_label == 1 and pred_label == 1:
                label = "tp"
            elif true_label == 0 and pred_label == 1:
                label = "fp"
            elif true_label == 0 and pred_label == 0:
                label = "tn"
            else:
                label = "fn"
            f.write(
                f"{i} {score * 100:.2f}% {label} "
                f"mean={mean:.6f} std={std:.6f} "
                f"min={min_value:.6f} max={max_value:.6f}\n"
            )

    return cm


def write_confusion_stats_csv(y_true, y_pred, images, csv_path, labels=(0, 1)):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    images = np.asarray(images)
    flattened = images.reshape(images.shape[0], -1)
    raw_means = flattened.mean(axis=1)
    raw_stds = flattened.std(axis=1)
    raw_mins = flattened.min(axis=1)
    raw_maxs = flattened.max(axis=1)

    class_names = ["tp", "fp", "fn", "tn"]
    stats = {
        "average mean": [],
        "average standard deviation": [],
        "average min": [],
        "average max": [],
    }

    for label_name in class_names:
        mask = np.array([_conf_label(t, p) == label_name for t, p in zip(y_true, y_pred)])
        stats["average mean"].append(raw_means[mask].mean() if mask.any() else np.nan)
        stats["average standard deviation"].append(raw_stds[mask].mean() if mask.any() else np.nan)
        stats["average min"].append(raw_mins[mask].mean() if mask.any() else np.nan)
        stats["average max"].append(raw_maxs[mask].mean() if mask.any() else np.nan)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["statistic", *class_names])
        for row_name in ("average mean", "average standard deviation", "average min", "average max"):
            writer.writerow([row_name, *(_format_2(value) for value in stats[row_name])])


def write_model_summary_csv(model, csv_path):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["layer", "type", "output_shape", "params", "trainable"])
        for layer in model.layers:
            writer.writerow([
                layer.name,
                layer.__class__.__name__,
                _layer_output_shape(layer),
                layer.count_params(),
                getattr(layer, "trainable", True),
            ])


def _layer_output_shape(layer):
    shape = getattr(layer, "output_shape", None)
    if shape is not None:
        return str(shape)

    output = getattr(layer, "output", None)
    if output is not None and hasattr(output, "shape"):
        return str(tuple(output.shape))

    return ""


def _format_2(value):
    if np.isnan(value):
        return ""
    return f"{value:.2f}"


def _conf_label(true_label, pred_label):
    if true_label == 1 and pred_label == 1:
        return "tp"
    if true_label == 0 and pred_label == 1:
        return "fp"
    if true_label == 0 and pred_label == 0:
        return "tn"
    return "fn"
