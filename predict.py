"""Inference script for the saved Breast Cancer Wisconsin SVM model."""

import argparse
import json
from pathlib import Path
from typing import Sequence, Union

import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer

MODEL_PATH = Path(__file__).parent / "breast_cancer_model.pkl"


def load_model(model_path: Path = MODEL_PATH):
    """Load the saved model pipeline and ordered feature names."""
    bundle = joblib.load(model_path)
    feature_names = [str(name) for name in bundle["feature_names"]]
    return bundle["model"], feature_names


def predict_tumor(
    features: Union[dict, pd.Series, Sequence[float]],
    model_path: Path = MODEL_PATH,
) -> str:
    """Predict whether a tumor is 'Malignant' (0) or 'Benign' (1)."""
    model, feature_names = load_model(model_path)

    if isinstance(features, pd.Series):
        features = features.to_dict()

    if isinstance(features, dict):
        missing = [name for name in feature_names if name not in features]
        if missing:
            raise ValueError(f"Missing required features: {missing}")
        row = {name: float(features[name]) for name in feature_names}
        input_df = pd.DataFrame([row], columns=feature_names)
    else:
        values = list(features)
        if len(values) != len(feature_names):
            raise ValueError(
                f"Expected {len(feature_names)} features, got {len(values)}."
            )
        input_df = pd.DataFrame([values], columns=feature_names)

    pred = int(model.predict(input_df)[0])
    return "Malignant" if pred == 0 else "Benign"


def main():
    parser = argparse.ArgumentParser(
        description="Predict breast tumor diagnosis using breast_cancer_model.pkl"
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help="Index of a sample from sklearn's breast cancer dataset to test (default: 0).",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Path to a JSON file containing a dict of 30 feature values or a list of 30 numbers.",
    )
    args = parser.parse_args()

    if args.json is not None:
        with open(args.json, "r", encoding="utf-8") as f:
            features = json.load(f)
        prediction = predict_tumor(features)
        print(f"Predicted diagnosis: {prediction}")
        return

    dataset = load_breast_cancer()
    if not (0 <= args.sample < len(dataset.data)):
        raise ValueError(f"--sample must be between 0 and {len(dataset.data) - 1}.")

    sample_values = dataset.data[args.sample]
    actual = "Malignant" if dataset.target[args.sample] == 0 else "Benign"
    prediction = predict_tumor(sample_values)

    print(f"Sample #{args.sample}")
    print(f"Predicted diagnosis : {prediction}")
    print(f"Actual diagnosis    : {actual}")


if __name__ == "__main__":
    main()
