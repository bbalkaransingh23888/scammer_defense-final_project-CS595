from django.urls import path
from .views import AnalyzeMessageView, HealthView

urlpatterns = [
    path("health/", HealthView.as_view(), name="health"),
    path("analyze/", AnalyzeMessageView.as_view(), name="analyze-message"),
]
