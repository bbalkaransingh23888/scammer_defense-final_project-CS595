from functools import lru_cache
from pathlib import Path

import joblib
from django.conf import settings


class ModelNotReadyError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _load_pipeline():
    model_path = Path(settings.SCAMMER_DEFENSE_MODEL_PATH)
    if not model_path.exists():
        raise ModelNotReadyError(
            f"Scammer Defense model artifact not found at {model_path}. Train the model first."
        )
    return joblib.load(model_path)


def predict_message(message: str) -> dict:
    pipeline = _load_pipeline()

    probabilities = pipeline.predict_proba([message])[0]
    classes = list(pipeline.classes_)
    probability_by_class = {
        int(class_label): float(prob)
        for class_label, prob in zip(classes, probabilities)
    }

    scam_probability = probability_by_class.get(1, 0.0)
    legitimate_probability = probability_by_class.get(0, 0.0)
    predicted_class = int(pipeline.predict([message])[0])

    return {
        "prediction": "scam" if predicted_class == 1 else "legitimate",
        "confidence": round(max(probabilities), 4),
        "scam_probability": round(scam_probability, 4),
        "legitimate_probability": round(legitimate_probability, 4),
        "model": "tfidf_logistic_regression",
    }
