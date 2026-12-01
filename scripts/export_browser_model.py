"""Export the fitted Ridge pipeline parameters for the static forecast page."""

import argparse
import json
from pathlib import Path

import joblib
from sklearn.linear_model import Ridge


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/model.joblib"
OUTPUT_PATH = ROOT / "docs/model.json"


def browser_parameters(model):
    preprocessor = model.named_steps["preprocessor"]
    ridge = model.named_steps["model"]
    if not isinstance(ridge, Ridge) or ridge.coef_.ndim != 1:
        raise ValueError("Browser forecasts require a fitted single-output Ridge model.")

    numeric = preprocessor.named_transformers_["num"]
    categorical = preprocessor.named_transformers_["cat"]
    scaler = numeric.named_steps["scaler"]
    encoder = categorical.named_steps["onehot"]
    numeric_names = numeric.feature_names_in_
    categorical_names = categorical.feature_names_in_
    numeric_weights = ridge.coef_[preprocessor.output_indices_["num"]]
    categorical_weights = ridge.coef_[preprocessor.output_indices_["cat"]]
    if len(numeric_weights) != len(numeric_names) or len(categorical_weights) != sum(map(len, encoder.categories_)):
        raise ValueError("The fitted feature layout cannot be exported for the browser.")

    groups = {}
    offset = 0
    for name, categories in zip(categorical_names, encoder.categories_, strict=True):
        end = offset + len(categories)
        groups[name] = dict(zip(categories.tolist(), categorical_weights[offset:end].tolist(), strict=True))
        offset = end

    return {
        "intercept": float(ridge.intercept_),
        "numeric": {
            name: {"mean": float(mean), "scale": float(scale), "weight": float(weight)}
            for name, mean, scale, weight in zip(
                numeric_names, scaler.mean_, scaler.scale_, numeric_weights, strict=True
            )
        },
        "categorical": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check that the committed export matches the model.")
    args = parser.parse_args()
    parameters = browser_parameters(joblib.load(MODEL_PATH))
    if args.check:
        if json.loads(OUTPUT_PATH.read_text(encoding="utf-8")) != parameters:
            parser.exit(1, "Browser model is stale. Run python scripts/export_browser_model.py.\n")
    else:
        OUTPUT_PATH.write_text(json.dumps(parameters, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
