"""Local explanations for the fitted binary TF-IDF / Logistic Regression model."""
import re


def explain_prediction(pipeline, message: str, limit: int = 5) -> dict:
    # Logistic regression: log-odds = intercept + sum(TF-IDF_i * coefficient_i).
    vectorizer = pipeline.named_steps['tfidf']
    classifier = pipeline.named_steps['classifier']
    if list(classifier.classes_) != [0, 1]:
        raise ValueError('Explainability expects binary labels 0 and 1.')
    vector = vectorizer.transform([message]).tocsr()
    names = vectorizer.get_feature_names_out()
    weights = classifier.coef_[0]
    contributions = [(str(names[i]), float(x * weights[i]))
                     for i, x in zip(vector.indices, vector.data)]

    def top(positive):
        selected = [(term, score) for term, score in contributions
                    if (score > 0 if positive else score < 0)]
        selected.sort(key=lambda pair: (-abs(pair[1]), pair[0]))
        return [{'term': term, 'contribution': round(score, 6)}
                for term, score in selected[:limit]]

    return {
        'method': 'tfidf_logistic_regression_local_contributions',
        'supports_scam': top(True),
        'supports_legitimate': top(False),
        'recognized_features': int(vector.nnz),
        'intercept': float(classifier.intercept_[0]),
        'scam_log_odds': float(classifier.decision_function(vector)[0]),
        'note': 'Contributions are changes in model log-odds, not probabilities or proof of fraud.',
    }


# Separate educational heuristics; these DO NOT affect the model prediction.
WARNING_PATTERNS = {
    'Urgency or pressure': r'\b(?:urgent(?:ly)?|immediately|act now|within \d+ (?:minutes?|hours?)|last chance)\b',
    'Account threat': r'\b(?:suspend(?:ed|sion)?|permanent(?:ly)? (?:clos(?:e|ed|ure)|disabl(?:e|ed))|account (?:locked|closure))\b',
    'Credential or sensitive-information mention': r'\b(?:passwords?|one[- ]time (?:code|password)|verification code|social security number|billing information|bank details)\b',
    'Payment method mention': r'\b(?:gift cards?|wire transfer|cryptocurrency|bitcoin|upfront (?:fee|payment))\b',
    'Prize or reward mention': r'\b(?:lottery|claim your (?:prize|reward)|guaranteed returns?)\b',
    'Link present': r'https?://|www\.|\[URL\]',
}


def warning_signs(message: str) -> list:
    found = []
    for label, pattern in WARNING_PATTERNS.items():
        match = re.search(pattern, message, flags=re.IGNORECASE)
        if match:
            # Return text, not HTML or a clickable link; never visit a submitted URL.
            found.append({'label': label, 'evidence': match.group(0)[:120]})
    return found
