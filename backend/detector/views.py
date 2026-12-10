from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework.throttling import AnonRateThrottle

from .serializers import AnalyzeMessageSerializer
from .ml.predictor import ModelNotReadyError, _load_pipeline, predict_message
from .ml.scam_type import type_model_path, load_type_model


class AnalysisThrottle(AnonRateThrottle):
    rate = '30/min'


class HealthView(APIView):
    def get(self, request):
        try:
            _load_pipeline()
            ready = True
        except ModelNotReadyError:
            ready = False
        type_ready = False
        if type_model_path().is_file():
            try:
                load_type_model()
                type_ready = True
            except Exception:
                pass
        return Response({'status': 'ok' if ready else 'not_ready',
                         'model_ready': ready, 'scam_type_model_ready': type_ready},
                        status=status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE)


class AnalyzeMessageView(APIView):
    throttle_classes = [AnalysisThrottle]

    def post(self, request):
        serializer = AnalyzeMessageSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        try:
            result = predict_message(serializer.validated_data['message'])
        except ModelNotReadyError as exc:
            return Response({'detail': str(exc)}, status=status.HTTP_503_SERVICE_UNAVAILABLE)
        return Response(result, status=status.HTTP_200_OK)
