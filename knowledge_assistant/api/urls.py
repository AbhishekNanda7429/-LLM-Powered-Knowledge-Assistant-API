from django.urls import path
from .views import IngestDocumentView, AskQuestionView

urlpatterns = [
    path('ingest/', IngestDocumentView.as_view(), name='ingest_document'),
    path('ask-question/', AskQuestionView.as_view(), name='ask_question'),
]