"""Shared data cleanup for the two training scripts (offline only)."""
import pandas as pd


def clean_pairs(frame, text_column, label_column, normalize):
    data = frame[[text_column, label_column]].copy()
    data.columns = ['message', 'label']
    data = data.dropna(subset=['message', 'label'])
    data['message'] = data['message'].astype(str).str.strip()
    data = data[data['message'].str.len() > 0].copy()
    data['label'] = data['label'].apply(normalize)
    # Match the API input length and remove case/whitespace duplicates before splitting.
    data['message'] = data['message'].str.slice(0, 20000).str.strip()
    data['_key'] = data['message'].str.lower().str.replace(r'\s+', ' ', regex=True).str.strip()
    conflicts = data.groupby('_key')['label'].transform('nunique') > 1
    print(f'Rows removed due to conflicting labels: {int(conflicts.sum())}')
    data = data.loc[~conflicts].drop_duplicates('_key').drop(columns='_key')
    return data.reset_index(drop=True)
