def print_confusion_matrix(cm, labels=(0, 1), names=("g", "s")):
    print("Confusion matrix:")
    print(f"{'':14}pred {names[0]:>2}  pred {names[1]:>2}")
    for label, name, row in zip(labels, names, cm):
        print(f"true {name} ({label})     {row[0]:>6}  {row[1]:>6}")
