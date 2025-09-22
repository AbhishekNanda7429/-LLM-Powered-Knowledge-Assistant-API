from rest_framework import serializers
from .models import Document

class DocumentSerializer(serializers.ModelSerializer):
    class Meta:
        model = Document
        fields = ['file']

class QuestionSerializer(serializers.Serializer):
    question = serializers.CharField(required=True)