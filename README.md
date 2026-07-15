---
title: PDF Semantic Search
emoji: 🔍
colorFrom: purple
colorTo: indigo
sdk: docker
pinned: false
---

# PDF Semantic Search

A FastAPI web application that indexes PDF documents, generates semantic embeddings, and lets you search them with natural language queries.

## Features

- **Semantic Search**: Search PDFs by meaning, not just keywords
- **Incremental Indexing**: Add new PDFs without re-processing the entire corpus
- **Clean UI**: Single-file responsive HTML/CSS/JavaScript frontend
- **Cloud-Ready**: Deploy to Hugging Face Spaces with Docker
- **CPU-Only**: No GPU required — runs on CPU with `BAAI/bge-base-en-v1.5` embeddings model
- **Scalable**: Designed for up to ~2,000 PDF documents

## Tech Stack

- **Backend**: FastAPI (Python 3.9+)
- **Embeddings**: SentenceTransformers (`BAAI/bge-base-en-v1.5`, ~440MB)
- **Vector Store**: Qdrant Cloud (free tier supported)
- **PDF Extraction**: PyMuPDF (fitz)
- **Frontend**: Single-file HTML/CSS/JavaScript with Google Fonts

## Prerequisites

1. Create a free Qdrant Cloud account at [cloud.qdrant.io](https://cloud.qdrant.io)
2. Create a new cluster on the free tier
3. Copy your cluster URL and generate an API key from the dashboard

## Local Development

### 1. Clone and install dependencies

```bash
git clone <your-repo-url>
cd pdfsearch
pip install -r requirements.txt
```

### 2. Set environment variables

**Windows (Command Prompt)**
```cmd
set QDRANT_URL=https://your-cluster-url
set QDRANT_API_KEY=your-api-key
```

**Windows (PowerShell)**
```powershell
$env:QDRANT_URL="https://your-cluster-url"
$env:QDRANT_API_KEY="your-api-key"
```

**Mac / Linux**
```bash
export QDRANT_URL=https://your-cluster-url
export QDRANT_API_KEY=your-api-key
```

### 3. Index your PDFs

```bash
python indexer.py --folder ./your_pdf_folder
```

The indexer will:
- Skip any PDFs already listed in `manifest.json`
- Create the Qdrant collection automatically if needed
- Print progress as each file is processed
- Store indexed filenames with timestamps in `manifest.json`

To add new PDFs later, simply add them to the folder and run the indexer again — only new files will be processed.

To re-index a specific file, remove its entry from `manifest.json` and re-run the indexer.

### 4. Start the server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Open http://localhost:8000 in your browser to use the search interface.

## Deploying to Hugging Face Spaces

### 1. Create a new Space

1. Go to [huggingface.co/spaces](https://huggingface.co/spaces)
2. Click "Create new Space"
3. Choose **Docker** as the SDK
4. Set the Space as **Public** or **Private**
5. Create the Space

### 2. Push your code

```bash
git clone https://huggingface.co/spaces/your-username/your-space-name
cd your-space-name
# Copy all files from this repo (main.py, config.py, indexer.py, static/, Dockerfile, requirements.txt, README.md)
git add .
git commit -m "Initial commit"
git push
```

### 3. Add secrets

In your Space settings, go to **Variables and Secrets** and add:

```
QDRANT_URL=https://your-cluster-url
QDRANT_API_KEY=your-api-key
```

These will be injected as environment variables at runtime.

### 4. Build and deploy

Your Space will automatically build the Docker image and deploy. Once it's running, your PDF search app is live!

The Qdrant collection persists in Qdrant Cloud independently of the Space, so redeploying your Space does not affect your indexed data.

## Project Structure

```
pdfsearch/
├── main.py              # FastAPI app and all API routes
├── indexer.py           # PDF extraction, chunking, embedding, Qdrant upsert
├── config.py            # Configuration constants (reads from env vars)
├── static/
│   └── index.html       # Single-file frontend (HTML/CSS/JS)
├── manifest.json        # Tracks indexed files (auto-created)
├── requirements.txt     # Python dependencies
├── Dockerfile           # Container configuration for Hugging Face Spaces
└── README.md            # This file
```

## API Endpoints

### POST /search
Search for similar chunks in the indexed PDFs.

**Request:**
```json
{
  "query": "machine learning",
  "top_k": 5,
  "source": "document.pdf"  // optional, filter by filename
}
```

**Response:**
```json
[
  {
    "score": 0.8523,
    "source": "document.pdf",
    "page": 3,
    "text": "Machine learning is a subset of artificial intelligence..."
  }
]
```

### GET /status
Get the health status of the search engine.

**Response:**
```json
{
  "model_loaded": true,
  "qdrant_connected": true,
  "total_vectors": 12345
}
```

### GET /sources
Get all unique source filenames currently indexed.

**Response:**
```json
["document1.pdf", "document2.pdf", "document3.pdf"]
```

## Configuration

All configuration is in `config.py`. Key settings:

- `QDRANT_URL` / `QDRANT_API_KEY`: Read from environment variables (required for cloud)
- `COLLECTION_NAME`: "pdf_search"
- `MODEL_NAME`: "BAAI/bge-base-en-v1.5" (sentence transformers model)
- `CHUNK_SIZE`: 500 (words per chunk)
- `CHUNK_OVERLAP`: 100 (word overlap between chunks)
- `TOP_K`: 5 (default search results per query)
- `BATCH_SIZE`: 32 (embeddings per batch, optimized for CPU)
- `VECTOR_SIZE`: 768 (embedding dimension for BAAI/bge-base-en-v1.5)

## Troubleshooting

### "Model not loaded" or "Qdrant not connected"
Check that `QDRANT_URL` and `QDRANT_API_KEY` environment variables are set correctly. The app logs errors at startup.

### Indexer fails on a specific PDF
The indexer logs warnings for individual PDF failures and continues with the next file. Check the console output for details.

### Re-index a single file
Remove its entry from `manifest.json` and run the indexer again. The old vectors will be deleted and new ones created.

### How do I know if my index is working?
Open the app and check the status bar at the top. It shows whether the model is loaded, Qdrant is connected, and how many documents are indexed.

## Performance Notes

- Embedding model: ~80MB, downloads automatically on first run
- CPU-friendly: Optimized batch size of 128 for CPU inference
- No GPU required
- Chunk size of 500 words is tuned for semantic relevance
- Scaling: Designed for up to ~2,000 PDFs (~1M chunks)

## License

MIT
