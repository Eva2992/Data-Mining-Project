#!/usr/bin/env python3
"""Scikit-learn CART model matching the Python tree used in the Colab figure."""
import csv
import json
import sys
import time

from sklearn.tree import DecisionTreeClassifier

FEATURES = ["Returned", "Rating", "Gender", "DeliveryDays"]
FEATURE_LABELS = {
    "Returned": "Returned_encoded",
    "Rating": "Rating",
    "Gender": "Gender_encoded",
    "DeliveryDays": "DeliveryDays",
}
PREDICT_FEATURES = ["Age", "Gender", "City", "Category", "Qty", "UnitPrice",
                    "DiscountPct", "Payment", "DeliveryDays", "Rating", "Returned"]
NUMERIC = {"Rating", "DeliveryDays"}
ENCODERS = {"Returned": {"No": 0.0, "Yes": 1.0},
            "Gender": {"F": 0.0, "M": 1.0}}
TARGET = "Churned"
POSITIVE = "Yes"
CLASS_NAMES = ["No", POSITIVE]


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Dataset contains no records")

    medians = {}
    imputed = {}
    for name in sorted(NUMERIC):
        values = sorted(float(row[name]) for row in rows if row[name].strip())
        if not values:
            raise ValueError(f"Feature {name} has no numeric values")
        middle = len(values) // 2
        median = values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
        missing = 0
        for row in rows:
            if not row[name].strip():
                row[name] = str(median)
                missing += 1
        medians[name] = median
        if missing:
            imputed[name] = {"missing": missing, "median": median}

    X = [encode_row(row) for row in rows]
    y = [1 if row[TARGET] == POSITIVE else 0 for row in rows]
    ids = [row["OrderID"] for row in rows]
    return X, y, ids, medians, imputed


def encode_row(row):
    values = []
    for name in FEATURES:
        raw = row[name].strip()
        if name in ENCODERS:
            if raw not in ENCODERS[name]:
                raise ValueError(f"Unexpected {name} category: {raw!r}")
            values.append(ENCODERS[name][raw])
        else:
            values.append(float(raw))
    return values


def split_indices(n, test_ratio, seed):
    indices = list(range(n))
    state = seed
    for i in range(n - 1, 0, -1):
        state = (state * 1103515245 + 12345) % 2147483648
        j = state % (i + 1)
        indices[i], indices[j] = indices[j], indices[i]
    n_test = int(n * test_ratio + 0.5)
    return indices[n_test:], indices[:n_test]


def tree_as_dict(model):
    raw = model.tree_

    def convert(index):
        samples = int(raw.n_node_samples[index])
        value = raw.value[index][0]
        total = float(value.sum())
        counts = [int(round(float(count) * samples / total)) for count in value]
        label = CLASS_NAMES[0] if counts[0] >= counts[1] else CLASS_NAMES[1]
        node = {
            "samples": samples,
            "counts": counts,
            "gini": float(raw.impurity[index]),
            "label": label,
            "leaf": bool(raw.children_left[index] == -1),
        }
        if not node["leaf"]:
            feature = FEATURES[raw.feature[index]]
            threshold = float(raw.threshold[index])
            node.update({
                "feature": FEATURE_LABELS[feature],
                "numeric": True,
                "threshold": threshold,
                "value": None,
                "left": convert(raw.children_left[index]),
                "right": convert(raw.children_right[index]),
            })
        return node

    return convert(0)


def confusion_counts(actual, predicted):
    tp = fp = tn = fn = 0
    for truth, guess in zip(actual, predicted):
        if guess == 1 and truth == 1:
            tp += 1
        elif guess == 1:
            fp += 1
        elif truth == 1:
            fn += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def metrics(actual, predicted):
    confusion = confusion_counts(actual, predicted)
    tp, fp, tn, fn = (confusion[key] for key in ("tp", "fp", "tn", "fn"))
    accuracy = (tp + tn) / len(actual) if actual else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}, confusion


def parse_prediction(value, medians):
    values = value.split(",")
    if len(values) != len(PREDICT_FEATURES):
        raise ValueError(f"Prediction requires {len(PREDICT_FEATURES)} comma-separated feature values")
    row = dict(zip(PREDICT_FEATURES, values))
    for name in NUMERIC:
        if not row[name].strip():
            row[name] = str(medians[name])
    return encode_row(row)


def main(argv):
    args = {"--data": "dataset/online_shopping_churn_70.csv", "--max-depth": "3",
            "--min-samples": "2", "--test-ratio": "0.2", "--seed": "42", "--predict": None}
    for i in range(1, len(argv) - 1, 2):
        args[argv[i]] = argv[i + 1]
    max_depth = int(args["--max-depth"])
    min_samples = int(args["--min-samples"])
    test_ratio = float(args["--test-ratio"])
    seed = int(args["--seed"])
    if max_depth < 1 or min_samples < 2 or not 0 < test_ratio < 1:
        raise ValueError("max-depth must be >= 1, min-samples >= 2, and test-ratio between 0 and 1")

    start = time.perf_counter()
    X, y, ids, medians, imputed = load_csv(args["--data"])
    train, test = split_indices(len(X), test_ratio, seed)
    if not train or not test:
        raise ValueError("Train/test split must contain at least one row in each set")

    evaluation_model = DecisionTreeClassifier(
        criterion="gini", max_depth=max_depth, min_samples_split=min_samples, random_state=seed)
    evaluation_model.fit([X[i] for i in train], [y[i] for i in train])
    test_predictions = evaluation_model.predict([X[i] for i in test]).tolist()
    train_predictions = evaluation_model.predict([X[i] for i in train]).tolist()
    score, confusion = metrics([y[i] for i in test], test_predictions)

    # Match the Colab visualization: display a tree fitted to every dataset row.
    full_model = DecisionTreeClassifier(
        criterion="gini", max_depth=max_depth, min_samples_split=min_samples, random_state=seed)
    full_model.fit(X, y)
    tree = tree_as_dict(full_model)
    custom = None
    if args["--predict"]:
        custom = CLASS_NAMES[int(full_model.predict([parse_prediction(args["--predict"], medians)])[0])]

    predictions = [
        {"order_id": ids[row], "actual": CLASS_NAMES[y[row]],
         "predicted": CLASS_NAMES[prediction]}
        for row, prediction in zip(test, test_predictions)
    ]
    elapsed = (time.perf_counter() - start) * 1000
    result = {
        "language": "Python (scikit-learn)",
        "model": "scikit-learn DecisionTreeClassifier (CART, Gini)",
        "features": [FEATURE_LABELS[name] for name in FEATURES],
        "params": {"max_depth": max_depth, "min_samples": min_samples,
                   "test_ratio": test_ratio, "seed": seed},
        "imputed": imputed,
        "train_size": len(train),
        "test_size": len(test),
        "train_accuracy": sum(a == b for a, b in zip([y[i] for i in train], train_predictions)) / len(train),
        "metrics": score,
        "confusion": confusion,
        "feature_importance": {
            FEATURE_LABELS[name]: float(full_model.feature_importances_[i])
            for i, name in enumerate(FEATURES)
        },
        "tree_depth": int(full_model.tree_.max_depth),
        "leaves": int(sum(full_model.tree_.children_left == -1)),
        "tree_scope": "full_dataset",
        "tree_training_size": len(X),
        "evaluation_scope": "holdout",
        "predictions": predictions,
        "custom_prediction": custom,
        "elapsed_ms": elapsed,
        "tree": tree,
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main(sys.argv)
