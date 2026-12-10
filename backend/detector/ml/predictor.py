from functools import lru_cache
from pathlib import Path
import logging

import joblib
from django.conf import settings
from .explainability import explain_prediction, warning_signs
from .scam_type import predict_scam_type

logger = logging.getLogger(__name__)


class ModelNotReadyError(RuntimeError):
    pass


def model_path():
    # Supports the renamed project and the original internal setting name.
    configured = getattr(settings, 'SCAMMER_DEFENSE_MODEL_PATH', None)
    if not configured:
        configured = getattr(settings, 'SCAMGUARD_MODEL_PATH', None)
    return Path(configured or Path(settings.BASE_DIR) / 'ml' / 'artifacts' / 'scammer_defense_pipeline.joblib')


@lru_cache(maxsize=1)
def _load_pipeline():
    try:
        return joblib.load(model_path())
    except Exception as exc:
        logger.exception('Binary model could not be loaded')
        raise ModelNotReadyError('The trained model is unavailable. Contact the application maintainer.') from exc


def predict_message(message: str) -> dict:
    pipeline = _load_pipeline()
    probabilities = pipeline.predict_proba([message])[0]
    probability_by_class = {int(label): float(prob) for label, prob in zip(pipeline.classes_, probabilities)}
    predicted_class = int(pipeline.predict([message])[0])
    result = {
        'prediction': 'scam' if predicted_class == 1 else 'legitimate',
        'confidence': round(float(max(probabilities)), 4),
        'scam_probability': round(probability_by_class[1], 4),
        'legitimate_probability': round(probability_by_class[0], 4),
        'model': 'tfidf_logistic_regression',
    }
    # New fields are additive; the existing API contract remains intact.
    result['explanation'] = explain_prediction(pipeline, message)
    result['warning_signs'] = warning_signs(message)
    result.update(predict_scam_type(message, predicted_class == 1))
    return result
