import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


DATA_PATH = "egg_data(1).csv"


def load_and_clean_data(path: str) -> pd.DataFrame:
    """Load the egg dataset and clean obvious quality issues."""
    df = pd.read_csv(path)

    # Correct a known typo in the nest category.
    df["NEST"] = df["NEST"].replace({"Swampp": "Swamp"})

    # Remove duplicate target column if present; SPEC is the true label.
    if "SPC" in df.columns:
        df = df.drop(columns=["SPC"])

    # Identify physically impossible measurements.
    invalid_mask = (df["MASS"] <= 0) | (df["VOL"] <= 0)
    if invalid_mask.any():
        print(f"Removing {invalid_mask.sum()} rows with invalid mass/volume values.")
        df = df.loc[~invalid_mask].reset_index(drop=True)

    # Create engineered features that improve model linear separation.
    df["DENSITY"] = df["MASS"] / df["VOL"]
    df["LOG_MASS"] = np.log1p(df["MASS"])
    df["LOG_VOL"] = np.log1p(df["VOL"])
    df["LOG_AGE"] = np.log1p(df["AGE"])
    df["LOG_SPOT"] = np.log1p(df["SPOT"])

    return df


def explore_data(df: pd.DataFrame) -> None:
    """Print summary statistics and class relationships for the dataset."""
    print("=== Dataset Overview ===")
    print(df.head(), end="\n\n")
    print("Rows:", len(df))
    print("Columns:", df.columns.tolist(), end="\n\n")

    print("=== Class Distribution ===")
    print(df["SPEC"].value_counts(), end="\n\n")

    print("=== Nest Distribution ===")
    print(df["NEST"].value_counts(), end="\n\n")

    print("=== Numeric Summary ===")
    print(df[["MASS", "VOL", "AGE", "SPOT", "TEMP"]].describe(), end="\n\n")

    print("=== Median values by SPEC ===")
    print(df.groupby("SPEC")[['MASS', 'VOL', 'AGE', 'SPOT', 'TEMP']].median(), end="\n\n")

    print("=== Correlation with target candidate features ===")
    numeric = ["MASS", "VOL", "AGE", "SPOT", "TEMP", "DENSITY"]
    corr = df[numeric].corr()
    print(corr, end="\n\n")


def create_visualizations(df: pd.DataFrame, output_dir: str = "plots") -> None:
    """Create and save visualizations for data exploration."""
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(8, 5))
    df["SPEC"].value_counts().plot(kind="bar", color=["#4c72b0", "#55a868", "#c44e52"])
    plt.title("Species Distribution")
    plt.ylabel("Count")
    plt.xlabel("Species")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "species_distribution.png"))
    plt.close()

    plt.figure(figsize=(8, 5))
    df["NEST"].value_counts().plot(kind="bar", color="#8172b3")
    plt.title("Nest Type Distribution")
    plt.ylabel("Count")
    plt.xlabel("Nest Type")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "nest_distribution.png"))
    plt.close()

    plt.figure(figsize=(8, 6))
    for spec, group in df.groupby("SPEC"):
        plt.scatter(group["VOL"], group["MASS"], label=spec, alpha=0.7)
    plt.title("Mass vs Volume by Species")
    plt.xlabel("Volume")
    plt.ylabel("Mass")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "mass_vs_volume.png"))
    plt.close()

    plt.figure(figsize=(8, 6))
    for spec, group in df.groupby("SPEC"):
        plt.scatter(group["SPOT"], group["MASS"], label=spec, alpha=0.7)
    plt.title("Spot Count vs Mass by Species")
    plt.xlabel("Spot Count")
    plt.ylabel("Mass")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "spot_vs_mass.png"))
    plt.close()

    corr = df[["MASS", "VOL", "AGE", "SPOT", "TEMP", "DENSITY"]].corr()
    plt.figure(figsize=(8, 6))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(corr)), corr.columns, rotation=45)
    plt.yticks(range(len(corr)), corr.columns)
    plt.colorbar(label="Correlation")
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "feature_correlation.png"))
    plt.close()


def build_model_pipeline() -> Pipeline:
    """Construct the preprocessing and model pipeline."""
    numeric_features = [
        "MASS",
        "VOL",
        "AGE",
        "SPOT",
        "TEMP",
        "DENSITY",
        "LOG_MASS",
        "LOG_VOL",
        "LOG_AGE",
        "LOG_SPOT",
    ]
    categorical_features = ["NEST"]

    numeric_transformer = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(drop="first", sparse_output=False),
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                OneVsRestClassifier(
                    LogisticRegression(max_iter=1000, solver="liblinear")
                ),
            ),
        ]
    )
    return model


def train_and_evaluate(df: pd.DataFrame) -> None:
    """Train the logistic regression model and report accuracy and metrics."""
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["SPEC"])

    feature_columns = [
        "MASS",
        "VOL",
        "AGE",
        "SPOT",
        "TEMP",
        "DENSITY",
        "LOG_MASS",
        "LOG_VOL",
        "LOG_AGE",
        "LOG_SPOT",
        "NEST",
    ]
    X = df[feature_columns]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=42,
        stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp,
    )

    model = build_model_pipeline()
    model.fit(X_train, y_train)

    for name, data, labels in [
        ("Train", X_train, y_train),
        ("Validation", X_val, y_val),
        ("Test", X_test, y_test),
    ]:
        preds = model.predict(data)
        print(f"{name} accuracy: {accuracy_score(labels, preds):.4f}")
        if name == "Test":
            print("\n=== Confusion Matrix ===")
            print(confusion_matrix(labels, preds), end="\n\n")
            print("=== Classification Report ===")
            print(
                classification_report(
                    labels,
                    preds,
                    target_names=label_encoder.classes_,
                    zero_division=0,
                )
            )

    print("=== Model feature importance ===")
    classifier = model.named_steps["classifier"]
    coeffs = np.vstack([est.coef_[0] for est in classifier.estimators_])
    transformed_feature_names = (
        model.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .named_steps["onehot"]
        .get_feature_names_out(["NEST"])
    )
    feature_names = numeric_features = [
        "MASS",
        "VOL",
        "AGE",
        "SPOT",
        "TEMP",
        "DENSITY",
        "LOG_MASS",
        "LOG_VOL",
        "LOG_AGE",
        "LOG_SPOT",
    ] + list(transformed_feature_names)

    for class_idx, class_label in enumerate(label_encoder.classes_):
        print(f"\nTop coefficients for class {class_label}:")
        top_features = sorted(
            zip(feature_names, coeffs[class_idx]),
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:8]
        for feature_name, coef in top_features:
            print(f"  {feature_name}: {coef:.4f}")


if __name__ == "__main__":
    data = load_and_clean_data(DATA_PATH)
    explore_data(data)
    create_visualizations(data)
    train_and_evaluate(data)
