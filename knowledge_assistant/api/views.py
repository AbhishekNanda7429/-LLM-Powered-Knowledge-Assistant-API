from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from .models import Document
from .serializers import DocumentSerializer, QuestionSerializer
import os
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI
from pypdf import PdfReader
from django.conf import settings

# Initialize OpenAI client
openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)

# Initialize Chroma client
chroma_client = chromadb.PersistentClient(path=settings.CHROMA_DB_PATH)
collection_name = "knowledge_base"
try:
    collection = chroma_client.get_collection(name=collection_name)
except:
    collection = chroma_client.create_collection(name=collection_name)

# Use OpenAI embeddings (via langchain style, but directly)
def get_embedding(text):
    response = openai_client.embeddings.create(
        input=text,
        model="text-embedding-ada-002"
    )
    return response.data[0].embedding

class IngestDocumentView(APIView):
    def post(self, request):
        serializer = DocumentSerializer(data=request.data)
        if serializer.is_valid():
            document = serializer.save()
            # Process the document
            self.process_document(document)
            return Response({"message": "Document ingested successfully"}, status=status.HTTP_201_CREATED)
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

    def process_document(self, document):
        file_path = document.file.path
        if file_path.endswith('.pdf'):
            reader = PdfReader(file_path)
            chunks = []
            metadatas = []
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text()
                # Simple chunking: split into paragraphs or fixed size
                paragraph_chunks = text.split('\n\n')  # Basic splitting
                for idx, chunk in enumerate(paragraph_chunks):
                    if chunk.strip():
                        chunks.append(chunk)
                        metadatas.append({
                            "source": os.path.basename(file_path),
                            "page": page_num,
                            "chunk_id": idx
                        })
            # Generate embeddings
            embeddings = [get_embedding(chunk) for chunk in chunks]
            # Add to Chroma
            ids = [f"{metadata['source']}_p{metadata['page']}_c{metadata['chunk_id']}" for metadata in metadatas]
            collection.add(
                documents=chunks,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids
            )
            document.processed = True
            document.save()

class AskQuestionView(APIView):
    def post(self, request):
        serializer = QuestionSerializer(data=request.data)
        if serializer.is_valid():
            question = serializer.validated_data['question']
            # Embed question
            query_embedding = get_embedding(question)
            # Retrieve top chunks
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=5  # Top 5 matches
            )
            contexts = results['documents'][0]
            metadatas = results['metadatas'][0]
            # Build prompt
            context_text = "\n\n".join(contexts)
            prompt = f"""
Based only on the following context, answer the question. Do not add information from outside the context.
If the context does not have the answer, say "I don't know based on the provided knowledge."

Context:
{context_text}

Question: {question}
"""
            # Call OpenAI
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",  # Or gpt-3.5-turbo
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ]
            )
            answer = response.choices[0].message.content.strip()
            # Collect sources
            sources = [f"{meta['source']} - Page {meta['page']}" for meta in metadatas]
            unique_sources = list(set(sources))  # Deduplicate
            return Response({
                "answer": answer,
                "sources": unique_sources
            })
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)