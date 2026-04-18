import os

QDRANT_URL = os.environ.get("QDRANT_URL", "")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")

AZURE_OPENAI_ENDPOINT = os.environ.get("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_API_KEY = os.environ.get("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_DEPLOYMENT = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
AZURE_OPENAI_API_VERSION = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")

COLLECTION_NAME = "pdf_search"
MODEL_NAME = "BAAI/bge-base-en-v1.5"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 5
BATCH_SIZE = 32
MANIFEST_FILE = "manifest.json"
VECTOR_SIZE = 768
PDF_FOLDER = os.environ.get("PDF_FOLDER", "C:/Users/cmiranda/AppProjects/pdfdata")
