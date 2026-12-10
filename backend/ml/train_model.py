from __future__ import annotations

# Standard-library imports:
# - argparse: lets this script accept command-line arguments
# - json: used to save the evaluation metrics
# - Path: makes file/folder paths easier to work with
import argparse
import json
from pathlib import Path

# Third-party libraries:
# - joblib: saves the trained machine-learning pipeline to a file
# - pandas: loads and cleans the CSV dataset
import joblib
import pandas as pd

# TF-IDF converts text into numerical features that the ML model can understand.
from sklearn.feature_extraction.text import TfidfVectorizer

# Logistic Regression is the binary classification model used for the MVP.
from sklearn.linear_model import LogisticRegression

# Evaluation metrics used to measure how well the model performs.
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

# Used to divide the dataset into training and testing portions.
from sklearn.model_selection import train_test_split

# Pipeline connects TF-IDF preprocessing and Logistic Regression into
# one reusable machine-learning object.
from sklearn.pipeline import Pipeline


# Possible names that the script will automatically recognize
# as the message/text column in a dataset.
TEXT_CANDIDATES = ["message", "text", "content", "body"]

# Possible names that the script will automatically recognize
# as the label/classification column.
LABEL_CANDIDATES = ["label", "target", "class", "category"]


# Labels that should be interpreted as the positive class:
# 1 = scam / phishing / fraudulent.
POSITIVE_LABELS = {
    "1",
    "scam",
    "spam",
    "phishing",
    "fraud",
    "fraudulent",
    "malicious",
    "positive",
}

# Labels that should be interpreted as the negative class:
# 0 = legitimate / safe.
NEGATIVE_LABELS = {
    "0",
    "legitimate",
    "legit",
    "ham",
    "safe",
    "benign",
    "negative",
}


def parse_args():
    # Creates the command-line interface for the training script.
    # This allows us to provide the dataset path and optional settings
    # when running train_model.py from the terminal.
    parser = argparse.ArgumentParser(
        description="Train Scammer Defense TF-IDF + Logistic Regression baseline."
    )

    # Required path to the CSV dataset used for training.
    parser.add_argument("--csv", required=True, help="Path to labeled CSV dataset.")

    # Optional explicit names for the text and label columns.
    # If they are not supplied, detect_column() attempts to infer them.
    parser.add_argument("--text-column", help="Column containing message text.")
    parser.add_argument("--label-column", help="Column containing binary labels.")

    # Percentage of the dataset reserved for testing.
    # Default of 0.20 means 20% test data and 80% training data.
    parser.add_argument("--test-size", type=float, default=0.20)

    # Random seed makes the train/test split reproducible.
    parser.add_argument("--random-state", type=int, default=42)

    # Location where the trained TF-IDF + Logistic Regression
    # pipeline will be saved.
    parser.add_argument(
        "--output",
        default="ml/artifacts/scammer_defense_pipeline.joblib",
        help="Path to save the trained pipeline.",
    )

    # Location where evaluation metrics will be saved as JSON.
    parser.add_argument(
        "--metrics-output",
        default="ml/artifacts/baseline_metrics.json",
        help="Path to save held-out metrics.",
    )

    return parser.parse_args()


def detect_column(df: pd.DataFrame, explicit: str | None, candidates: list[str], kind: str):
    # If the user explicitly supplied a column name,
    # confirm that the column actually exists.
    if explicit:
        if explicit not in df.columns:
            raise ValueError(f"{kind} column '{explicit}' not found. Available: {list(df.columns)}")
        return explicit

    # Normalize column names to lowercase so names such as
    # "Message", "MESSAGE", and "message" can all be detected.
    normalized = {str(col).lower().strip(): col for col in df.columns}

    # Look through the expected candidate names and return
    # the matching original column name.
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]

    # If no matching column can be found, stop training and
    # tell the user to specify the column manually.
    raise ValueError(
        f"Could not infer {kind} column. Pass --{kind}-column explicitly. "
        f"Available columns: {list(df.columns)}"
    )


def normalize_label(value) -> int:
    # Converts different possible dataset labels into a consistent:
    # 0 = legitimate
    # 1 = scam/phishing

    # Missing labels cannot be used for supervised learning.
    if pd.isna(value):
        raise ValueError("Missing label encountered.")

    # Python boolean labels are converted directly to 0 or 1.
    if isinstance(value, bool):
        return int(value)

    # Numeric labels that are already 0 or 1 are preserved.
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)

    # Convert text labels to lowercase so variations such as
    # "Phishing" and "PHISHING" are treated the same.
    label = str(value).strip().lower()

    # Convert known scam-related labels into class 1.
    if label in POSITIVE_LABELS:
        return 1

    # Convert known legitimate labels into class 0.
    if label in NEGATIVE_LABELS:
        return 0

    # Reject labels the script does not understand.
    raise ValueError(
        f"Unsupported label value '{value}'. Expected 0/1 or labels such as "
        "scam/spam/phishing/fraud and legitimate/ham/safe."
    )


def load_dataset(csv_path: str, text_column: str | None, label_column: str | None):
    # Load the CSV dataset into a pandas DataFrame.
    df = pd.read_csv(csv_path)

    # Determine which columns contain the message text and labels.
    text_col = detect_column(df, text_column, TEXT_CANDIDATES, "text")
    label_col = detect_column(df, label_column, LABEL_CANDIDATES, "label")

    # Keep only the two columns needed for model training.
    data = df[[text_col, label_col]].copy()

    # Rename them to standardized names used throughout the script.
    data.columns = ["message", "label"]

    # Remove rows missing a message or label.
    data = data.dropna(subset=["message", "label"])

    # Convert messages to strings and remove leading/trailing whitespace.
    data["message"] = data["message"].astype(str).str.strip()

    # Remove empty messages.
    data = data[data["message"].str.len() > 0]

    # Convert all labels into the standardized 0/1 format.
    data["label"] = data["label"].apply(normalize_label)

    # Exact-text deduplication prevents easy train/test leakage.
    # This prevents the same exact message from appearing in both
    # the training set and test set.
    data = data.drop_duplicates(subset=["message"], keep="first")

    # Binary classification requires examples from both classes.
    if data["label"].nunique() != 2:
        raise ValueError("Dataset must contain both legitimate (0) and scam (1) examples.")

    return data


def build_pipeline():
    # Builds the complete machine-learning pipeline.
    #
    # Step 1: TF-IDF converts message text into numerical features.
    # Step 2: Logistic Regression uses those features to predict
    # whether the message is legitimate or fraudulent.
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    # Convert text to lowercase so words such as
                    # "URGENT" and "urgent" are treated consistently.
                    lowercase=True,

                    # Normalize accented Unicode characters.
                    strip_accents="unicode",

                    # Use both individual words (unigrams)
                    # and pairs of words (bigrams).
                    # Example:
                    # "verify" and "verify account"
                    ngram_range=(1, 2),

                    # Include terms that appear at least once.
                    min_df=1,

                    # Limit the vocabulary to at most 30,000 features.
                    max_features=30000,

                    # Apply sublinear term-frequency scaling so repeated
                    # words have diminishing influence.
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    # Allow enough iterations for the model to converge.
                    max_iter=1500,

                    # Automatically compensate for unequal numbers
                    # of legitimate and scam examples.
                    class_weight="balanced",

                    # Makes training behavior reproducible.
                    random_state=42,
                ),
            ),
        ]
    )


def evaluate(model, x_test, y_test):
    # Generate binary predictions:
    # 0 = legitimate
    # 1 = scam/phishing
    predictions = model.predict(x_test)

    # Generate predicted probabilities for class 1 (scam/phishing).
    # These probabilities are also used to calculate ROC-AUC.
    probabilities = model.predict_proba(x_test)[:, 1]

    # Calculate precision, recall, and F1 score.
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="binary", zero_division=0
    )

    # Collect all evaluation results into a dictionary.
    metrics = {
        # Percentage of all predictions that were correct.
        "accuracy": float(accuracy_score(y_test, predictions)),

        # Of all messages predicted as scams,
        # how many actually were scams?
        "precision": float(precision),

        # Of all actual scam messages,
        # how many did the model successfully detect?
        # This is especially important for Scammer Defense because
        # a false negative could allow a scam to appear legitimate.
        "recall": float(recall),

        # Harmonic mean of precision and recall.
        "f1": float(f1),

        # Measures the model's overall ability to distinguish
        # legitimate messages from scam messages across thresholds.
        "roc_auc": float(roc_auc_score(y_test, probabilities)),

        # Shows:
        # true negatives, false positives,
        # false negatives, and true positives.
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),

        # Number of messages used for final testing.
        "test_examples": int(len(y_test)),
    }

    return metrics


def main():
    # Read the command-line arguments supplied when running the script.
    args = parse_args()

    # Load and clean the dataset.
    data = load_dataset(args.csv, args.text_column, args.label_column)

    # Count how many examples exist in each class.
    label_counts = data["label"].value_counts()

    # Make sure each class contains enough unique examples
    # to perform a train/test split.
    if label_counts.min() < 2:
        raise ValueError(
            "Each class needs at least 2 unique examples. Use a larger dataset before training."
        )

    # Divide the messages and labels into training and test sets.
    #
    # stratify=data["label"] helps preserve approximately the same
    # ratio of legitimate and scam examples in both sets.
    x_train, x_test, y_train, y_test = train_test_split(
        data["message"],
        data["label"],
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=data["label"],
    )

    # Create the TF-IDF + Logistic Regression pipeline.
    model = build_pipeline()

    # Train the model using the training messages and labels.
    model.fit(x_train, y_train)

    # Evaluate the trained model using data that was held out
    # and not used during training.
    metrics = evaluate(model, x_test, y_test)

    # Convert output file locations into Path objects.
    output_path = Path(args.output)
    metrics_path = Path(args.metrics_output)

    # Create the output directories if they do not already exist.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the complete trained pipeline.
    #
    # Because this saves both TF-IDF and Logistic Regression together,
    # the Django backend can later load one artifact and use it directly
    # to classify new messages.
    joblib.dump(model, output_path)

    # Save the evaluation metrics to a JSON file.
    metrics_path.write_text(json.dumps(metrics, indent=2))

    # Print a training summary to the terminal.
    print(f"Training examples: {len(x_train)}")
    print(f"Test examples:     {len(x_test)}")
    print(f"Saved model:       {output_path.resolve()}")
    print(f"Saved metrics:     {metrics_path.resolve()}")
    print(json.dumps(metrics, indent=2))


# This ensures main() only runs when this file is executed directly.
# For example:
# python ml/train_model.py --csv ml/data/sample_messages.csv
if __name__ == "__main__":
    main()