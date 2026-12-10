"""Train the optional multiclass model on actual category labels, not binary labels."""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from train_model import build_pipeline
from training_data import clean_pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--text-column', default='message')
    parser.add_argument('--type-column', default='scam_type')
    parser.add_argument('--output', default='ml/artifacts/scam_type_pipeline.joblib')
    parser.add_argument('--metrics-output', default='ml/artifacts/scam_type_metrics.json')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--evaluate-test', action='store_true', help='Only use after selecting the final model on validation data')
    args = parser.parse_args()
    frame = pd.read_csv(args.csv, usecols=[args.text_column, args.type_column])
    data = clean_pairs(frame, args.text_column, args.type_column, lambda value: str(value).strip().lower())
    data = data[data.label != '']
    counts = data.label.value_counts()
    if len(counts) < 3 or counts.min() < 15 or set(counts.index) <= {'0', '1', 'scam', 'legitimate', 'phishing', 'benign'}:
        raise ValueError('Use at least three meaningful category labels, with 15+ unique examples per category. Binary labels are insufficient.')
    print('Category counts:', counts.to_dict())
    train, holdout = train_test_split(data, test_size=0.30, random_state=args.seed, stratify=data.label)
    val, test = train_test_split(holdout, test_size=0.50, random_state=args.seed, stratify=holdout.label)
    model = build_pipeline()  # LogisticRegression handles multiclass labels automatically.
    model.fit(train.message, train.label)
    labels = list(model.classes_)

    def metrics(part):
        pred = model.predict(part.message)
        probabilities = model.predict_proba(part.message)
        # Report coverage for the illustrative 0.55 abstention threshold separately.
        accepted = probabilities.max(axis=1) >= 0.55
        return {'accuracy': float(accuracy_score(part.label, pred)),
                'macro_f1': float(f1_score(part.label, pred, labels=labels, average='macro', zero_division=0)),
                'classification_report': classification_report(part.label, pred, labels=labels, output_dict=True, zero_division=0),
                'confusion_matrix': confusion_matrix(part.label, pred, labels=labels).tolist(),
                'threshold_coverage': float(accepted.mean()),
                'examples': len(part)}
    report = {'seed': args.seed, 'dataset': Path(args.csv).name, 'classes': labels,
              'class_counts': {str(k): int(v) for k, v in counts.items()},
              'validation': metrics(val)}
    if args.evaluate_test:
        report['test'] = metrics(test)
    output = Path(args.output)
    metrics_path = Path(args.metrics_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output, compress=3)
    metrics_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print('Saved:', output.resolve(), metrics_path.resolve())


if __name__ == '__main__':
    main()
