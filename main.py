import os
import logging
from pathlib import Path
from typing import Optional
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

import config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(title="PDF Semantic Search")

# Add CORS middleware to allow all origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state for model and Qdrant client
model = None
qdrant_client = None
model_loaded = False
qdrant_connected = False

# Indexing state
indexing_status = {"running": False, "message": "idle", "last_run": None}


def initialize_model():
    """Load the SentenceTransformer model."""
    global model, model_loaded
    try:
        logger.info(f"Loading model: {config.MODEL_NAME}")
        model = SentenceTransformer(config.MODEL_NAME)
        model_loaded = True
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}", exc_info=True)
        model_loaded = False


def initialize_qdrant():
    """Connect to Qdrant and create collection if needed."""
    global qdrant_client, qdrant_connected
    try:
        url = config.QDRANT_URL
        api_key = config.QDRANT_API_KEY

        logger.info(f"QDRANT_URL: {url[:50] if url else 'NOT SET'}...")
        logger.info(f"QDRANT_API_KEY: {api_key[:20] if api_key else 'NOT SET'}...")

        if not url or not api_key:
            logger.error("QDRANT_URL or QDRANT_API_KEY environment variables not set")
            qdrant_connected = False
            return

        logger.info(f"Connecting to Qdrant at {url}")
        qdrant_client = QdrantClient(url=url, api_key=api_key)
        logger.info("QdrantClient initialized successfully")

        # Check if collection exists, if not create it
        try:
            collections = qdrant_client.get_collections()
            collection_names = [col.name for col in collections.collections]

            if config.COLLECTION_NAME not in collection_names:
                logger.info(f"Creating collection: {config.COLLECTION_NAME}")
                qdrant_client.create_collection(
                    collection_name=config.COLLECTION_NAME,
                    vectors_config=VectorParams(
                        size=config.VECTOR_SIZE,
                        distance=Distance.COSINE
                    ),
                )
                logger.info("Collection created successfully")
        except Exception as e:
            logger.error(f"Error checking/creating collection: {e}")
            qdrant_connected = False
            return

        qdrant_connected = True
        logger.info("Connected to Qdrant successfully")
    except Exception as e:
        logger.error(f"Failed to connect to Qdrant: {e}")
        qdrant_connected = False


@app.on_event("startup")
def startup_event():
    """Initialize model and Qdrant connection on startup."""
    logger.info("=== Startup Event Started ===")
    initialize_model()
    logger.info(f"Model loaded status: {model_loaded}")
    initialize_qdrant()
    logger.info(f"Qdrant connected status: {qdrant_connected}")
    logger.info("=== Startup Event Completed ===")


# API Models
class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = None
    source: Optional[str] = None


class SearchResult(BaseModel):
    score: float
    source: str
    page: int
    text: str
    summary: Optional[str] = None
    confidence: Optional[int] = None


class AnswerRequest(BaseModel):
    query: str
    source: Optional[str] = None


class AnswerResponse(BaseModel):
    answer: str
    results: list[SearchResult]
    related: list[str] = []


class StatusResponse(BaseModel):
    model_loaded: bool
    qdrant_connected: bool
    total_vectors: int
    total_documents: int


# Define all routes BEFORE mounting static files

@app.get("/")
async def root():
    """Serve the index.html file at the root path."""
    index_path = Path(__file__).parent / "static" / "index.html"
    return FileResponse(index_path)


@app.post("/search", response_model=list[SearchResult])
async def search(request: SearchRequest):
    """Search for similar chunks in the indexed PDFs."""
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if not qdrant_connected:
        raise HTTPException(status_code=503, detail="Qdrant not connected")

    try:
        # Embed the query
        query_vector = model.encode(
            request.query,
            normalize_embeddings=True
        ).tolist()

        # Determine top_k
        top_k = request.top_k if request.top_k else config.TOP_K

        # Build filter for source if specified
        query_filter = None
        if request.source:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="source",
                        match=MatchValue(value=request.source)
                    )
                ]
            )

        # Search Qdrant using REST API directly
        import httpx
        search_body = {
            "vector": query_vector,
            "limit": top_k,
            "with_payload": True,
            "score_threshold": 0.30,
        }
        if query_filter:
            search_body["filter"] = query_filter.model_dump()

        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                f"{config.QDRANT_URL}/collections/{config.COLLECTION_NAME}/points/search",
                json=search_body,
                headers={"api-key": config.QDRANT_API_KEY},
            )
            response.raise_for_status()
            result_data = response.json()
            search_results = result_data.get('result', [])

        # Format results — skip chunks with too little text
        results = []
        for point in search_results:
            payload = point.get("payload", {})
            if len(payload.get("text", "")) < 120:
                continue
            results.append(SearchResult(
                score=round(float(point.get("score", 0)), 4),
                source=payload.get("source", ""),
                page=payload.get("page", 0),
                text=payload.get("text", "")
            ))

        return results
    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _strip_code_fences(raw: str) -> str:
    """Remove markdown code fences from LLM JSON responses."""
    raw = raw.strip()
    if raw.startswith("```"):
        lines = raw.split("\n")
        # Drop first line (```json or ```)
        lines = lines[1:]
        # Drop last line if it's a closing fence
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw = "\n".join(lines)
    return raw.strip()


@app.post("/answer", response_model=AnswerResponse)
async def answer(request: AnswerRequest):
    """Run semantic search then synthesize a direct answer via Azure OpenAI."""
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if not qdrant_connected:
        raise HTTPException(status_code=503, detail="Qdrant not connected")
    if not config.AZURE_OPENAI_ENDPOINT or not config.AZURE_OPENAI_API_KEY:
        raise HTTPException(status_code=503, detail="Azure OpenAI not configured")

    try:
        from openai import AzureOpenAI

        # Semantic search for top chunks
        query_vector = model.encode(f"Represent this sentence for searching relevant passages: {request.query}", normalize_embeddings=True).tolist()

        query_filter = None
        if request.source:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            query_filter = Filter(must=[FieldCondition(key="source", match=MatchValue(value=request.source))])

        import httpx
        search_body = {"vector": query_vector, "limit": 12, "with_payload": True, "score_threshold": 0.30}
        if query_filter:
            search_body["filter"] = query_filter.model_dump()

        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{config.QDRANT_URL}/collections/{config.COLLECTION_NAME}/points/search",
                json=search_body,
                headers={"api-key": config.QDRANT_API_KEY},
            )
            resp.raise_for_status()
            search_results = resp.json().get("result", [])

        results = [
            SearchResult(
                score=round(float(p.get("score", 0)), 4),
                source=p.get("payload", {}).get("source", ""),
                page=p.get("payload", {}).get("page", 0),
                text=p.get("payload", {}).get("text", ""),
            )
            for p in search_results
            if len(p.get("payload", {}).get("text", "")) >= 120
        ]

        if not results:
            return AnswerResponse(answer="No relevant content found for your query.", results=[], related=[])

        # Build context for LLM
        context_parts = []
        for i, r in enumerate(results, 1):
            context_parts.append(f"[{i}] Source: {r.source}, Page {r.page}\n{r.text}")
        context = "\n\n".join(context_parts)

        az_client = AzureOpenAI(
            azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
            api_key=config.AZURE_OPENAI_API_KEY,
            api_version=config.AZURE_OPENAI_API_VERSION,
        )

        import json as json_lib

        # Single call: score + summarise every chunk, answer, and return related queries
        completion = az_client.chat.completions.create(
            model=config.AZURE_OPENAI_DEPLOYMENT,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a document search assistant. Given a query and document excerpts, do three things:\n\n"
                        "1. For EACH excerpt assign a confidence score (0-100) for how relevant it is to the query, "
                        "and write a one-sentence summary (max 20 words) of what it says about the query. "
                        "Score 0 for excerpts that only mention the topic word in passing (org charts, name lists, schedules). "
                        "Score 40-100 for excerpts that substantively discuss the topic.\n\n"
                        "2. Write a concise 2-4 sentence answer to the query using only the high-scoring excerpts. "
                        "Reference document names where helpful. "
                        "If no excerpts score above 35, set answer to 'No relevant content found.'\n\n"
                        "3. Suggest 3-4 related follow-up search queries that a user might want to search for next, "
                        "based on the query and document content. Keep each query short (under 8 words).\n\n"
                        "Respond with ONLY valid JSON in this exact shape:\n"
                        '{"answer":"...","chunks":[{"index":1,"summary":"...","confidence":75},...],"related":["query1","query2","query3"]}'
                    ),
                },
                {
                    "role": "user",
                    "content": f"Query: {request.query}\n\nExcerpts:\n{context}",
                },
            ],
            max_completion_tokens=700,
            temperature=0.1,
        )

        raw = completion.choices[0].message.content.strip()
        raw = _strip_code_fences(raw)

        related_queries: list[str] = []
        answer_text = "Results found — see documents below."

        try:
            parsed = json_lib.loads(raw)
            answer_text = parsed.get("answer", "No relevant content found.")
            for item in parsed.get("chunks", []):
                idx = item.get("index", 0) - 1
                if 0 <= idx < len(results):
                    results[idx].summary = item.get("summary")
                    results[idx].confidence = item.get("confidence")
            # Keep only chunks with confidence >= 35
            results = [r for r in results if (r.confidence or 0) >= 35]
            # Extract related queries
            related_raw = parsed.get("related", [])
            if isinstance(related_raw, list):
                related_queries = [str(q) for q in related_raw if isinstance(q, str) and q.strip()][:4]
        except Exception as e:
            logger.warning(f"LLM parse error: {e} — using raw results")
            answer_text = "Results found — see documents below."

        return AnswerResponse(answer=answer_text, results=results, related=related_queries)

    except Exception as e:
        logger.error(f"Answer error: {e}")
        raise HTTPException(status_code=500, detail=f"Answer generation failed: {str(e)}")


@app.get("/status", response_model=StatusResponse)
async def status():
    """Get the status of the search engine."""
    total_vectors = 0
    total_documents = 0

    if qdrant_connected:
        try:
            collection_info = qdrant_client.get_collection(config.COLLECTION_NAME)
            total_vectors = collection_info.points_count

            sources = set()
            offset = None
            while True:
                points, next_offset = qdrant_client.scroll(
                    collection_name=config.COLLECTION_NAME,
                    limit=200,
                    offset=offset,
                    with_payload=["source"],
                )
                for p in points:
                    src = p.payload.get("source")
                    if src:
                        sources.add(src)
                offset = next_offset
                if next_offset is None or len(points) < 200:
                    break
            total_documents = len(sources)
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")

    return StatusResponse(
        model_loaded=model_loaded,
        qdrant_connected=qdrant_connected,
        total_vectors=total_vectors,
        total_documents=total_documents,
    )


@app.get("/sources")
async def get_sources():
    """Get all unique source filenames in the index."""
    if not qdrant_connected:
        raise HTTPException(status_code=503, detail="Qdrant not connected")

    try:
        # Scroll through all points to collect unique sources
        sources = set()
        offset = 0
        batch_size = 100

        while True:
            points, next_offset = qdrant_client.scroll(
                collection_name=config.COLLECTION_NAME,
                limit=batch_size,
                offset=offset,
                with_payload=True,
            )

            if not points:
                break

            for point in points:
                source = point.payload.get("source")
                if source:
                    sources.add(source)

            offset = next_offset
            if next_offset is None or len(points) < batch_size:
                break

        return sorted(list(sources))
    except Exception as e:
        logger.error(f"Error getting sources: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/topics")
async def get_topics():
    """Generate meaningful topics from document content using Azure OpenAI."""
    if not qdrant_connected:
        raise HTTPException(status_code=503, detail="Qdrant not connected")
    if not config.AZURE_OPENAI_ENDPOINT or not config.AZURE_OPENAI_API_KEY:
        return []

    try:
        from openai import AzureOpenAI
        import random

        # Sample up to 30 chunks spread across documents
        all_points, _ = qdrant_client.scroll(
            collection_name=config.COLLECTION_NAME,
            limit=200,
            with_payload=True,
        )
        if not all_points:
            return []

        sample = random.sample(all_points, min(30, len(all_points)))
        snippets = [p.payload.get("text", "")[:300] for p in sample if p.payload.get("text")]
        combined = "\n---\n".join(snippets)

        az_client = AzureOpenAI(
            azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
            api_key=config.AZURE_OPENAI_API_KEY,
            api_version=config.AZURE_OPENAI_API_VERSION,
        )

        completion = az_client.chat.completions.create(
            model=config.AZURE_OPENAI_DEPLOYMENT,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a document analyst. Given excerpts from a collection of PDF documents, "
                        "identify 8 to 10 meaningful, specific topic areas that a user might want to search for. "
                        "Topics should reflect the actual subject matter (e.g. 'ERP Migration', 'Data Governance', 'Budget Planning'). "
                        "Avoid generic words like 'Review', 'Phase', 'Instance', or people's names. "
                        "Return ONLY a JSON array of short topic strings, e.g.: "
                        '[\"ERP Migration\", \"Project Planning\", \"Data Discovery\"]'
                    ),
                },
                {
                    "role": "user",
                    "content": f"Document excerpts:\n{combined}",
                },
            ],
            max_completion_tokens=150,
            temperature=0.3,
        )

        import json as json_lib
        raw = completion.choices[0].message.content.strip()
        raw = _strip_code_fences(raw)
        topics = json_lib.loads(raw)
        return [t for t in topics if isinstance(t, str)][:10]

    except Exception as e:
        logger.error(f"Error generating topics: {e}")
        return []


@app.get("/reindex/status")
async def reindex_status():
    return indexing_status


@app.post("/reindex")
async def reindex(background_tasks: BackgroundTasks):
    """Trigger a background re-index of the PDF folder."""
    if indexing_status["running"]:
        return {"message": "Indexing already in progress"}
    background_tasks.add_task(run_indexing)
    return {"message": "Indexing started"}


def run_indexing():
    from datetime import datetime, timezone
    global indexing_status
    indexing_status = {"running": True, "message": "Scanning for new PDFs...", "last_run": None}
    try:
        import json
        import uuid
        import fitz
        from qdrant_client.models import PointStruct, VectorParams
        from pathlib import Path

        folder = config.PDF_FOLDER
        manifest_path = Path(config.MANIFEST_FILE)
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

        pdf_files = sorted(Path(folder).rglob("*.pdf"))
        new_files = [p for p in pdf_files if p.name not in manifest]

        if not new_files:
            indexing_status = {"running": False, "message": "No new PDFs found", "last_run": datetime.now(timezone.utc).isoformat()}
            return

        total = len(new_files)
        indexed = 0

        for pdf_path in new_files:
            filename = pdf_path.name
            indexing_status["message"] = f"Indexing {filename} ({indexed + 1}/{total})..."

            try:
                doc = fitz.open(str(pdf_path))
                chunks = []
                for page_num in range(len(doc)):
                    text = doc[page_num].get_text().strip()
                    if not text:
                        continue
                    words = text.split()
                    stride = config.CHUNK_SIZE - config.CHUNK_OVERLAP
                    for ci, start in enumerate(range(0, len(words), stride)):
                        chunk_words = words[start:start + config.CHUNK_SIZE]
                        if not chunk_words:
                            break
                        chunks.append({"text": " ".join(chunk_words), "source": filename, "page": page_num + 1, "chunk_index": ci})
                        if start + config.CHUNK_SIZE >= len(words):
                            break
                doc.close()

                if not chunks:
                    continue

                texts = [c["text"] for c in chunks]
                embeddings = model.encode(texts, batch_size=config.BATCH_SIZE, normalize_embeddings=True, show_progress_bar=False)

                points = [
                    PointStruct(
                        id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c['source']}::{c['page']}::{c['chunk_index']}")),
                        vector=embeddings[i].tolist(),
                        payload={"source": c["source"], "page": c["page"], "chunk_index": c["chunk_index"], "text": c["text"]},
                    )
                    for i, c in enumerate(chunks)
                ]
                qdrant_client.upsert(collection_name=config.COLLECTION_NAME, points=points)

                manifest[filename] = datetime.now(timezone.utc).isoformat()
                manifest_path.write_text(json.dumps(manifest, indent=2))
                indexed += 1

            except Exception as e:
                logger.error(f"Error indexing {filename}: {e}")

        indexing_status = {
            "running": False,
            "message": f"Done — {indexed} new PDF{'s' if indexed != 1 else ''} indexed",
            "last_run": datetime.now(timezone.utc).isoformat(),
        }

    except Exception as e:
        logger.error(f"Indexing error: {e}")
        indexing_status = {"running": False, "message": f"Error: {e}", "last_run": None}


@app.get("/test")
async def test_route():
    """Test endpoint to verify routing works."""
    return {"status": "ok"}


@app.get("/pdfs/{filename}")
async def get_pdf(filename: str):
    """Serve PDF files from the pdfdata folder."""
    logger.info(f"get_pdf() called with filename: {filename}")
    try:
        pdf_folder = config.PDF_FOLDER
        logger.info(f"PDF_FOLDER config: {pdf_folder}")
        pdf_path = Path(pdf_folder) / filename
        logger.info(f"Attempting to serve PDF: {pdf_path}")

        if not pdf_path.exists():
            logger.error(f"PDF not found at path: {pdf_path}")
            raise HTTPException(status_code=404, detail=f"PDF not found: {filename}")

        if not pdf_path.is_file():
            logger.error(f"Path is not a file: {pdf_path}")
            raise HTTPException(status_code=400, detail="Invalid file path")

        return FileResponse(
            path=pdf_path,
            media_type="application/pdf",
            filename=filename
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error serving PDF: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# Mount static files LAST (after all routes)
app.mount("/static", StaticFiles(directory="static"), name="static")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
