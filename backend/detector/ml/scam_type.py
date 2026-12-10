"""Optional second-stage classifier; absence never blocks binary detection."""
from functools import lru_cache
from pathlib import Path
import logging

import joblib
from django.conf import settings

logger = logging.getLogger(__name__)
BENIGN_LABELS = {'not-malicious', 'not malicious', 'legitimate', 'benign', 'safe', 'ham', 'non-scam'}


def type_model_path():
    return Path(getattr(settings, 'SCAM_TYPE_MODEL_PATH',
                        Path(settings.BASE_DIR) / 'ml' / 'artifacts' / 'scam_type_pipeline.joblib'))


@lru_cache(maxsize=1)
def load_type_model():
    # Only load artifacts you trained yourself; joblib can execute code.
    return joblib.load(type_model_path())


def predict_scam_type(message: str, is_scam: bool) -> dict:
    if not is_scam:
        return {'scam_type': None, 'scam_type_confidence': None, 'scam_type_status': 'not_applicable'}
    if not type_model_path().is_file():
        return {'scam_type': None, 'scam_type_confidence': None, 'scam_type_status': 'not_trained'}
    try:
        model = load_type_model()
        probabilities = model.predict_proba([message])[0]
        best = int(probabilities.argmax())
        label = str(model.classes_[best])
        confidence = float(probabilities[best])
        threshold = float(getattr(settings, 'SCAM_TYPE_MIN_CONFIDENCE', 0.55))
        # Abstain instead of forcing a low-confidence category or contradicting the binary alert.
        if confidence < threshold or label.lower() in BENIGN_LABELS:
            return {'scam_type': 'unknown', 'scam_type_confidence': None,
                    'scam_type_status': 'uncertain'}
        return {'scam_type': label, 'scam_type_confidence': round(confidence, 4),
                'scam_type_status': 'classified'}
    except Exception:
        logger.exception('Optional scam-type model unavailable')
        return {'scam_type': None, 'scam_type_confidence': None, 'scam_type_status': 'unavailable'}
