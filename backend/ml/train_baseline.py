"""Real-data training: reuse your unchanged train_model.py pipeline and metrics."""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from train_model import build_pipeline, evaluate, normalize_label
from training_data import clean_pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--text-column', default='body')
    parser.add_argument('--label-column', default='label')
    parser.add_argument('--language-column', help='Optional language column to filter on')
    parser.add_argument('--language-value', default='en')
    parser.add_argument('--train-per-class', type=int, default=0,
                        help='Optional maximum per training class; validation/test stay untouched')
    parser.add_argument('--output', default='ml/artifacts/scammer_defense_pipeline.joblib')
    parser.add_argument('--metrics-output', default='ml/artifacts/baseline_metrics.json')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--evaluate-test', action='store_true', help='Only use after selecting the final model on validation data')
    args = parser.parse_args()
    if args.train_per_class < 0:
        parser.error('--train-per-class must be nonnegative')
    columns = [args.text_column, args.label_column]
    if args.language_column:
        columns.append(args.language_column)
    frame = pd.read_csv(args.csv, usecols=columns)
    if args.language_column:
        frame = frame[frame[args.language_column].astype(str).str.strip().str.lower() == args.language_value.lower()]
    # This dataset must already have appropriate phishing vs benign labels.
    data = clean_pairs(frame, args.text_column, args.label_column, normalize_label)
    counts = data.label.value_counts()
    print('Cleaned class counts:', counts.to_dict())
    if len(counts) != 2 or counts.min() < 20:
        raise ValueError('Need at least 20 unique examples per class for this three-way split.')
    train, holdout = train_test_split(data, test_size=0.30, stratify=data.label, random_state=args.seed)
    val, test = train_test_split(holdout, test_size=0.50, stratify=holdout.label, random_state=args.seed)
    if args.train_per_class:
        train = pd.concat([group.sample(n=min(len(group), args.train_per_class), random_state=args.seed)
                           for _, group in train.groupby('label')]).sample(frac=1, random_state=args.seed)
    # Fit vocabulary and classifier exclusively on training rows.
    model = build_pipeline()
    model.fit(train.message, train.label)
    report = {'seed': args.seed, 'dataset': Path(args.csv).name,
              'class_counts': {name: {str(k): int(v) for k, v in part.label.value_counts().items()}
                               for name, part in [('train', train), ('validation', val), ('test', test)]},
              'validation': evaluate(model, val.message, val.label)}
    if args.evaluate_test:
        report['test'] = evaluate(model, test.message, test.label)
    output = Path(args.output)
    metrics = Path(args.metrics_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    metrics.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output, compress=3)
    metrics.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print('Saved:', output.resolve(), metrics.resolve())


if __name__ == '__main__':
    main()
