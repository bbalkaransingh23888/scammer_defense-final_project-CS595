from rest_framework import serializers


class AnalyzeMessageSerializer(serializers.Serializer):
    message = serializers.CharField(
        allow_blank=False,
        trim_whitespace=True,
        max_length=20000,
    )
