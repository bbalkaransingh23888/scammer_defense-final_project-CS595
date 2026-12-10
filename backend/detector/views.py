from pathlib import Path

from django.conf import settings
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from .serializers import AnalyzeMessageSerializer
from .ml.predictor import ModelNotReadyError, predict_message


class HealthView(APIView):
    def get(self, request):
        model_path = Path(settings.SCAMMER_DEFENSE_MODEL_PATH)
        return Response(
            {
                "status": "ok",
                "model_ready": model_path.exists(),
            }
        )


class AnalyzeMessageView(APIView):
    def post(self, request):
        serializer = AnalyzeMessageSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        try:
            result = predict_message(serializer.validated_data["message"])
        except ModelNotReadyError as exc:
            return Response(
                {
                    "detail": str(exc),
                    "hint": "Run: python ml/train_model.py --csv ml/data/sample_messages.csv",
                },
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        return Response(result, status=status.HTTP_200_OK)
