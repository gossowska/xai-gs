from pathlib import Path

from sklearn.metrics import confusion_matrix


def print_confusion_matrix(cm, labels=(0, 1), names=("g", "s")):
    print("Confusion matrix:")
    print(f"{'':14}pred {names[0]:>2}  pred {names[1]:>2}")
    for label, name, row in zip(labels, names, cm):
        print(f"true {name} ({label})     {row[0]:>6}  {row[1]:>6}")


def confusion_matrix_with_log(y_true, y_pred, y_score, log_path, labels=(0, 1)):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("w", encoding="utf-8") as f:
        tn, fp, fn, tp = cm.ravel()
        f.write(f"tn {tn}\n")
        f.write(f"fp {fp}\n")
        f.write(f"fn {fn}\n")
        f.write(f"tp {tp}\n")
        for i, (true_label, pred_label, score) in enumerate(zip(y_true, y_pred, y_score)):
            if true_label == 1 and pred_label == 1:
                label = "tp"
            elif true_label == 0 and pred_label == 1:
                label = "fp"
            elif true_label == 0 and pred_label == 0:
                label = "tn"
            else:
                label = "fn"
            f.write(f"{i} {score * 100:.2f}% {label}\n")

    return cm
