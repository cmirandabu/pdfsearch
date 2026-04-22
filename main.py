import os
import re
import time
import asyncio
import logging
from pathlib import Path
from typing import Optional
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException, BackgroundTasks, File, UploadFile, Request
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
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

# Topics cache
_topics_cache: dict = {"topics": [], "timestamp": 0.0}
TOPICS_CACHE_TTL = 600  # 10 minutes

# Galaxy cache
_galaxy_cache: dict = {"data": None, "timestamp": 0.0}
_galaxy_computing = False
_galaxy_executor = ThreadPoolExecutor(max_workers=1)
GALAXY_CACHE_TTL = 86400  # 24 hours

# Trends cache
_trends_cache: dict = {"data": None, "timestamp": 0.0}
_trends_computing = False
TRENDS_CACHE_TTL = 86400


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
    url: Optional[str] = None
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
                text=payload.get("text", ""),
                url=payload.get("url") or None,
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
                url=p.get("payload", {}).get("url") or None,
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


@app.post("/answer/stream")
async def answer_stream(request: AnswerRequest):
    """Semantic search + streaming AI answer via SSE."""
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if not qdrant_connected:
        raise HTTPException(status_code=503, detail="Qdrant not connected")
    if not config.AZURE_OPENAI_ENDPOINT or not config.AZURE_OPENAI_API_KEY:
        raise HTTPException(status_code=503, detail="Azure OpenAI not configured")

    import json as json_lib
    import httpx

    query_vector = model.encode(
        f"Represent this sentence for searching relevant passages: {request.query}",
        normalize_embeddings=True
    ).tolist()

    query_filter = None
    if request.source:
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        query_filter = Filter(must=[FieldCondition(key="source", match=MatchValue(value=request.source))])

    search_body = {"vector": query_vector, "limit": 10, "with_payload": True, "score_threshold": 0.30}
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
            url=p.get("payload", {}).get("url") or None,
        )
        for p in search_results
        if len(p.get("payload", {}).get("text", "")) >= 120
    ]

    async def generate():
        from openai import AsyncAzureOpenAI

        if not results:
            yield f"data: {json_lib.dumps({'type': 'results', 'results': [], 'related': []})}\n\n"
            yield f"data: {json_lib.dumps({'type': 'token', 'text': 'No relevant content found for your query.'})}\n\n"
            yield f"data: {json_lib.dumps({'type': 'done'})}\n\n"
            return

        context = "\n\n".join(
            f"[{i}] Source: {r.source}, Page {r.page}\n{r.text}"
            for i, r in enumerate(results, 1)
        )
        results_dicts = [r.model_dump() for r in results]

        az_client = AsyncAzureOpenAI(
            azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
            api_key=config.AZURE_OPENAI_API_KEY,
            api_version=config.AZURE_OPENAI_API_VERSION,
        )

        buffer = ""
        header_done = False
        scored_results = results_dicts[:]

        try:
            stream = await az_client.chat.completions.create(
                model=config.AZURE_OPENAI_DEPLOYMENT,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a document search assistant. Respond in EXACTLY this two-part format:\n\n"
                            'PART 1 — output only this JSON (no markdown fences):\n'
                            '{"chunks":[{"index":1,"confidence":75,"summary":"one sentence max 20 words"},...],"related":["query1","query2","query3"]}\n\n'
                            "PART 2 — output exactly this separator on its own line, then your answer:\n"
                            "---ANSWER---\n"
                            "2-4 sentence answer using only excerpts with confidence >= 35. "
                            "Do not reference chunk numbers, indexes, or confidence scores in your answer. "
                            "If none qualify, write: No relevant content found."
                        ),
                    },
                    {"role": "user", "content": f"Query: {request.query}\n\nExcerpts:\n{context}"},
                ],
                max_completion_tokens=500,
                temperature=0.1,
                stream=True,
            )

            async for chunk in stream:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content or ""
                if not content:
                    continue

                if not header_done:
                    buffer += content
                    if "---ANSWER---" in buffer:
                        parts = buffer.split("---ANSWER---", 1)
                        header_raw = _strip_code_fences(parts[0].strip())
                        remaining = parts[1].lstrip("\n")
                        header_done = True
                        related: list[str] = []
                        try:
                            parsed = json_lib.loads(header_raw)
                            related = [str(q) for q in parsed.get("related", []) if isinstance(q, str)][:4]
                            for item in parsed.get("chunks", []):
                                idx = item.get("index", 0) - 1
                                if 0 <= idx < len(scored_results):
                                    scored_results[idx]["summary"] = item.get("summary")
                                    scored_results[idx]["confidence"] = item.get("confidence")
                            scored_results = [r for r in scored_results if (r.get("confidence") or 0) >= 35]
                        except Exception:
                            pass
                        yield f"data: {json_lib.dumps({'type': 'results', 'results': scored_results, 'related': related})}\n\n"
                        if remaining:
                            yield f"data: {json_lib.dumps({'type': 'token', 'text': remaining})}\n\n"
                else:
                    yield f"data: {json_lib.dumps({'type': 'token', 'text': content})}\n\n"

        except Exception as e:
            logger.error(f"Stream error: {e}")
            yield f"data: {json_lib.dumps({'type': 'error', 'message': str(e)})}\n\n"

        yield f"data: {json_lib.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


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
    """Generate topics sorted by frequency across the full index, cached for 10 minutes."""
    global _topics_cache

    now = time.time()
    if _topics_cache["topics"] and (now - _topics_cache["timestamp"]) < TOPICS_CACHE_TTL:
        return _topics_cache["topics"]

    if not qdrant_connected:
        raise HTTPException(status_code=503, detail="Qdrant not connected")
    if not config.AZURE_OPENAI_ENDPOINT or not config.AZURE_OPENAI_API_KEY:
        return []

    try:
        from openai import AzureOpenAI
        import json as json_lib

        # Scroll 300 chunks for frequency analysis
        all_points, _ = qdrant_client.scroll(
            collection_name=config.COLLECTION_NAME,
            limit=300,
            with_payload=True,
        )
        if not all_points:
            return []

        stop_words = {
            'the','a','an','and','or','but','in','on','at','to','for','of','with',
            'by','from','as','is','was','are','were','be','been','being','have',
            'has','had','do','does','did','will','would','could','should','may',
            'might','can','this','that','these','those','it','its','we','they',
            'you','he','she','not','no','so','if','then','when','where','which',
            'who','how','what','all','also','more','than','into','through','about',
            'up','out','each','other','new','used','use','using','based','including',
            'following','page','section','figure','table','chapter','see','one',
            'two','three','four','five','per','any','said','such','their','our',
            'your','its','been','will','very','just','only','both','each','same',
        }

        bigram_counter: Counter = Counter()
        trigram_counter: Counter = Counter()

        for point in all_points:
            text = point.payload.get("text", "").lower()
            words = re.findall(r'\b[a-z][a-z-]{2,}\b', text)
            words = [w for w in words if w not in stop_words]
            for i in range(len(words) - 1):
                bigram_counter[f"{words[i]} {words[i+1]}"] += 1
            for i in range(len(words) - 2):
                trigram_counter[f"{words[i]} {words[i+1]} {words[i+2]}"] += 1

        top_phrases = (
            [(p, c) for p, c in trigram_counter.most_common(20)] +
            [(p, c) for p, c in bigram_counter.most_common(25)]
        )
        freq_lines = "\n".join(f'"{p}": {c} chunks' for p, c in top_phrases[:40])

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
                        "You are a document analyst. Given phrase frequency counts from a PDF collection, "
                        "identify 8-10 meaningful topic categories users would search for. "
                        "Group related phrases into one clean topic name. "
                        "Sort topics from MOST frequent to LEAST frequent based on the counts. "
                        "Be specific (e.g. 'Machine Learning Models', 'ERP Migration', 'Data Governance'). "
                        "Avoid generic words like 'document', 'page', 'section', 'review', or people's names. "
                        "Return ONLY a JSON array, most frequent first: "
                        '["Topic One", "Topic Two", ...]'
                    ),
                },
                {
                    "role": "user",
                    "content": f"Phrase frequencies from {len(all_points)} document chunks:\n{freq_lines}",
                },
            ],
            max_completion_tokens=150,
            temperature=0.2,
        )

        raw = completion.choices[0].message.content.strip()
        raw = _strip_code_fences(raw)
        topics = json_lib.loads(raw)
        result = [t for t in topics if isinstance(t, str)][:10]

        _topics_cache = {"topics": result, "timestamp": now}
        return result

    except Exception as e:
        logger.error(f"Error generating topics: {e}")
        return []


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a PDF, save it to PDF_FOLDER, and index it immediately."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if not qdrant_connected:
        raise HTTPException(status_code=503, detail="Qdrant not connected")

    import json
    import uuid
    import fitz
    from datetime import datetime, timezone
    from qdrant_client.models import PointStruct

    filename = Path(file.filename).name  # strip any directory components
    dest = Path(config.PDF_FOLDER) / filename

    content = await file.read()
    dest.write_bytes(content)
    logger.info(f"Saved uploaded PDF: {dest}")

    try:
        doc = fitz.open(str(dest))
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
            return {"message": "PDF saved but no text could be extracted (scanned PDF?)", "filename": filename, "chunks": 0}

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

        manifest_path = Path(config.MANIFEST_FILE)
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        manifest[filename] = datetime.now(timezone.utc).isoformat()
        manifest_path.write_text(json.dumps(manifest, indent=2))

        logger.info(f"Indexed {filename}: {len(chunks)} chunks")
        return {"message": "Successfully indexed", "filename": filename, "chunks": len(chunks)}

    except Exception as e:
        logger.error(f"Error indexing uploaded PDF {filename}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to index PDF: {str(e)}")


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


@app.get("/trends")
async def trends_page():
    return FileResponse(Path(__file__).parent / "static" / "trends.html")


def _run_trends(source_texts: dict) -> dict:
    import re as _re
    import json as _json
    import urllib.request as _ureq
    import urllib.parse as _uparse
    from collections import Counter, defaultdict
    from concurrent.futures import ThreadPoolExecutor, as_completed

    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _vader = SentimentIntensityAnalyzer()
    except ImportError:
        _vader = None

    STOP = {
        'the','a','an','and','or','but','of','in','on','at','to','for','with','by',
        'from','as','is','are','was','were','be','been','have','has','had','that',
        'this','these','those','which','who','not','no','we','our','their','its',
        'also','may','can','will','one','two','three','all','more','than','into',
        'about','each','such','both','when','where','used','using','use','based',
        'found','shown','study','studies','patient','patients','result','results',
        'method','methods','figure','table','page','vol','doi','however','although',
        'because','between','during','after','before','within','among','across',
        'time','year','years','significantly','significant','including','following',
        'compared','associated','group','groups','data','number','total','mean',
        'average','rate','rates','level','levels','type','types','high','low',
        'new','case','cases','conclusion','conclusions',
    }
    year_re = _re.compile(r'(?<!\d)(19[89]\d|20[0-3]\d)(?!\d)')
    doi_re = _re.compile(r'\b10\.\d{4,9}/\S+')

    kw_year: defaultdict = defaultdict(Counter)
    kw_year_sents: defaultdict = defaultdict(lambda: defaultdict(list))
    paper_meta: dict = {}

    for src, text in source_texts.items():
        m = year_re.search(src)
        if not m:
            continue
        year = m.group(1)
        doi_m = doi_re.search(text)
        doi = doi_m.group(0).rstrip('.,;)') if doi_m else ''
        lines = [l.strip() for l in text.split('\n') if len(l.strip()) > 20]
        title = lines[0][:100] if lines else ''
        vs = _vader.polarity_scores(text[:600])['compound'] if _vader else 0.0
        paper_meta[src] = {'year': year, 'title': title, 'doi': doi, 'vs': vs}
        words = _re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
        words = [w for w in words if w not in STOP]
        seen = set()
        for j in range(len(words) - 1):
            bg = f"{words[j]} {words[j+1]}"
            kw_year[bg][year] += 1
            if bg not in seen:
                kw_year_sents[bg][year].append(vs)
                seen.add(bg)

    total = Counter({kw: sum(c.values()) for kw, c in kw_year.items()})
    top_kws = [kw for kw, _ in total.most_common(12)]
    all_years = sorted({y for c in kw_year.values() for y in c})
    matrix = {kw: {y: kw_year[kw].get(y, 0) for y in all_years} for kw in top_kws}

    sentiment = {}
    for kw in top_kws:
        sentiment[kw] = {}
        for y in all_years:
            v = kw_year_sents[kw].get(y, [])
            sentiment[kw][y] = round(sum(v) / len(v), 3) if v else 0.0

    top_set = set(top_kws)
    kw_year_papers: defaultdict = defaultdict(lambda: defaultdict(list))
    for src, text in source_texts.items():
        if src not in paper_meta:
            continue
        year = paper_meta[src]['year']
        words = _re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
        words = [w for w in words if w not in STOP]
        seen_kw = set()
        for j in range(len(words) - 1):
            bg = f"{words[j]} {words[j+1]}"
            if bg in top_set and bg not in seen_kw:
                kw_year_papers[bg][year].append(src)
                seen_kw.add(bg)

    to_fetch = list({s for kw in top_kws for yr in all_years for s in kw_year_papers[kw].get(yr, [])})[:200]

    def _fetch_oa(src):
        title = paper_meta[src].get('title', '')
        if not title:
            return src, 0
        try:
            q = _uparse.quote(title[:80])
            url = f'https://api.openalex.org/works?filter=title.search:{q}&select=cited_by_count&per_page=1'
            with _ureq.urlopen(url, timeout=4) as r:
                res = _json.loads(r.read()).get('results', [])
            return src, res[0].get('cited_by_count', 0) if res else 0
        except:
            return src, 0

    def _fetch_cr(src):
        doi = paper_meta[src].get('doi', '')
        if not doi:
            return src, 0
        try:
            enc = _uparse.quote(f'https://doi.org/{doi}', safe='')
            url = f'https://api.eventdata.crossref.org/v1/events?obj-id={enc}&rows=0'
            with _ureq.urlopen(url, timeout=4) as r:
                return src, _json.loads(r.read()).get('message', {}).get('total-results', 0)
        except:
            return src, 0

    paper_cit: dict = {}
    paper_buzz: dict = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        oa_futs = [ex.submit(_fetch_oa, s) for s in to_fetch]
        cr_futs = [ex.submit(_fetch_cr, s) for s in to_fetch]
        for fut in as_completed(oa_futs):
            src, count = fut.result()
            paper_cit[src] = count
        for fut in as_completed(cr_futs):
            src, count = fut.result()
            paper_buzz[src] = count

    def _agg_avg(mapping, kw, y):
        vals = [mapping.get(s, 0) for s in kw_year_papers[kw].get(y, [])]
        return round(sum(vals) / len(vals), 1) if vals else 0

    citations = {kw: {y: _agg_avg(paper_cit, kw, y) for y in all_years} for kw in top_kws}
    buzz = {kw: {y: sum(paper_buzz.get(s, 0) for s in kw_year_papers[kw].get(y, [])) for y in all_years} for kw in top_kws}

    return {"keywords": top_kws, "years": all_years, "matrix": matrix,
            "sentiment": sentiment, "citations": citations, "buzz": buzz}


@app.get("/trends/data")
async def get_trends_data():
    global _trends_cache, _trends_computing
    now = time.time()
    if _trends_cache["data"] is not None and (now - _trends_cache["timestamp"]) < TRENDS_CACHE_TTL:
        return _trends_cache["data"]
    if _trends_computing:
        return JSONResponse(status_code=202, content={"status": "computing"})
    if not qdrant_connected:
        raise HTTPException(status_code=503, detail="Qdrant not connected")
    _trends_computing = True
    try:
        best: dict = {}
        offset = None
        while True:
            points, next_offset = qdrant_client.scroll(
                collection_name=config.COLLECTION_NAME,
                limit=500, offset=offset,
                with_payload=True, with_vectors=False,
            )
            for p in points:
                src = p.payload.get("source", "")
                ci = p.payload.get("chunk_index", 9999)
                text = p.payload.get("text", "")
                if src and (src not in best or ci < best[src][0]):
                    best[src] = (ci, text)
            if next_offset is None or len(points) < 500:
                break
            offset = next_offset
        source_texts = {src: txt for src, (_, txt) in best.items()}
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(_galaxy_executor, _run_trends, source_texts)
        _trends_cache = {"data": result, "timestamp": time.time()}
        return result
    finally:
        _trends_computing = False


@app.post("/insights")
async def get_insights(req: Request):
    import json as _j
    body = await req.json()
    question = body.get("question", "").strip()
    sources = list(body.get("sources", []))[:60]
    cluster_name = body.get("cluster_name", "this cluster")

    if not question:
        raise HTTPException(status_code=400, detail="question required")
    if not config.AZURE_OPENAI_ENDPOINT or not config.AZURE_OPENAI_API_KEY:
        raise HTTPException(status_code=503, detail="Azure OpenAI not configured")
    if not qdrant_connected:
        raise HTTPException(status_code=503, detail="Qdrant not connected")

    from qdrant_client.models import Filter, FieldCondition, MatchAny

    pts, _ = qdrant_client.scroll(
        collection_name=config.COLLECTION_NAME,
        scroll_filter=Filter(must=[FieldCondition(key="source", match=MatchAny(any=sources))]),
        limit=400,
        with_payload=True,
        with_vectors=False,
    )
    seen_src: dict = {}
    chunks = []
    for p in pts:
        src = p.payload.get("source", "")
        ci = p.payload.get("chunk_index", 9999)
        if ci < 3 and seen_src.get(src, 0) < 2:
            chunks.append(p.payload.get("text", ""))
            seen_src[src] = seen_src.get(src, 0) + 1

    if not chunks:
        raise HTTPException(status_code=404, detail="No content found for these papers")

    context = "\n\n---\n\n".join(chunks[:50])[:14000]

    async def stream():
        try:
            from openai import AzureOpenAI
            client = AzureOpenAI(
                azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
                api_key=config.AZURE_OPENAI_API_KEY,
                api_version=config.AZURE_OPENAI_API_VERSION,
            )
            resp = client.chat.completions.create(
                model=config.AZURE_OPENAI_DEPLOYMENT,
                messages=[
                    {"role": "system", "content": "You are a medical affairs research analyst. Be brief and direct. 3-5 bullet points max. No preamble, no summary sentence at the end. Only what the evidence shows."},
                    {"role": "user", "content": f"Research cluster: '{cluster_name}'\n\nQuestion: {question}\n\nContext from {len(chunks)} paper excerpts:\n{context}"},
                ],
                stream=True,
                max_tokens=350,
                temperature=0.2,
            )
            for chunk in resp:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    yield f"data: {_j.dumps({'t': delta})}\n\n"
        except Exception as e:
            yield f"data: {_j.dumps({'error': str(e)})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


@app.get("/galaxy")
async def galaxy_page():
    return FileResponse(Path(__file__).parent / "static" / "galaxy.html")


def _run_umap(vectors, sources, urls, chunk_counts, texts):
    import re as _re
    import numpy as np
    from umap import UMAP
    from sklearn.cluster import KMeans
    from collections import Counter

    X = np.array(vectors, dtype=np.float32)
    n_neighbors = min(15, len(X) - 1)
    embedding = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=0.1,
        metric="cosine",
        random_state=42,
    ).fit_transform(X)

    n_clusters = min(15, max(2, len(X) // 80))
    labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(embedding)

    # Extract meaningful bigrams from paper text (far better than filename parsing)
    TEXT_STOP = {
        'the', 'a', 'an', 'and', 'or', 'but', 'of', 'in', 'on', 'at', 'to',
        'for', 'with', 'by', 'from', 'as', 'is', 'are', 'was', 'were', 'be',
        'been', 'being', 'have', 'has', 'had', 'that', 'this', 'these', 'those',
        'which', 'who', 'not', 'no', 'we', 'our', 'their', 'its', 'it', 'he',
        'she', 'they', 'also', 'may', 'can', 'will', 'one', 'two', 'three',
        'all', 'more', 'than', 'into', 'through', 'about', 'each', 'such',
        'both', 'when', 'where', 'how', 'what', 'used', 'using', 'use',
        'based', 'found', 'shown', 'study', 'studies', 'patient', 'patients',
        'result', 'results', 'method', 'methods', 'conclusion', 'conclusions',
        'figure', 'table', 'page', 'vol', 'doi', 'however', 'although',
        'because', 'between', 'during', 'after', 'before', 'within', 'among',
        'across', 'time', 'year', 'years', 'significantly', 'significant',
        'including', 'following', 'compared', 'associated', 'group', 'groups',
        'data', 'number', 'total', 'mean', 'average', 'rate', 'rates',
        'level', 'levels', 'type', 'types', 'high', 'low', 'new', 'case',
    }

    cluster_bigrams: dict = {}
    for i, text in enumerate(texts):
        cid = int(labels[i])
        words = _re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
        words = [w for w in words if w not in TEXT_STOP]
        for j in range(len(words) - 1):
            bigram = f"{words[j]} {words[j + 1]}"
            cluster_bigrams.setdefault(cid, Counter())[bigram] += 1

    unique_labels = sorted(set(int(l) for l in labels))
    cluster_meta = []
    for cid in unique_labels:
        mask = [i for i in range(len(sources)) if int(labels[i]) == cid]
        cx = float(np.mean([embedding[i, 0] for i in mask]))
        cy = float(np.mean([embedding[i, 1] for i in mask]))
        top_keywords = [phrase for phrase, _ in cluster_bigrams.get(cid, Counter()).most_common(8)]
        cluster_meta.append({
            "id": cid,
            "keywords": top_keywords,
            "paper_count": len(mask),
            "centroid_x": cx,
            "centroid_y": cy,
        })

    points = [
        {
            "source": sources[i],
            "label": _re.sub(r'\.pdf$', '', sources[i], flags=_re.IGNORECASE).replace('_', ' '),
            "url": urls[i] or None,
            "x": float(embedding[i, 0]),
            "y": float(embedding[i, 1]),
            "cluster": int(labels[i]),
        }
        for i in range(len(sources))
    ]

    top_papers = sorted(
        [
            {
                "source": sources[i],
                "chunk_count": chunk_counts[i],
                "cluster": int(labels[i]),
                "url": urls[i] or None,
            }
            for i in range(len(sources))
        ],
        key=lambda x: x["chunk_count"],
        reverse=True,
    )[:20]

    # Extract publication years from filenames (e.g. "Smith_2021.pdf")
    year_counts: dict = {}
    for src in sources:
        years = _re.findall(r'(?<!\d)(19[89]\d|20[0-3]\d)(?!\d)', src)
        if years:
            y = years[0]
            year_counts[y] = year_counts.get(y, 0) + 1
    year_distribution = [{"year": y, "count": c} for y, c in sorted(year_counts.items())]

    return {
        "points": points,
        "clusters": cluster_meta,
        "top_papers": top_papers,
        "year_distribution": year_distribution,
    }


@app.get("/galaxy/data")
async def get_galaxy_data(refresh: bool = False):
    global _galaxy_cache, _galaxy_computing

    now = time.time()
    if not refresh and _galaxy_cache["data"] is not None and (now - _galaxy_cache["timestamp"]) < GALAXY_CACHE_TTL:
        return _galaxy_cache["data"]

    if _galaxy_computing:
        return JSONResponse(status_code=202, content={"status": "computing"})

    if not qdrant_connected:
        raise HTTPException(status_code=503, detail="Qdrant not connected")

    _galaxy_computing = True
    try:
        # Scroll all points (no vectors) — pick lowest chunk_index per source, count chunks
        best: dict = {}  # source -> (id, chunk_index, url)
        source_counts: dict = {}  # source -> total chunk count
        offset = None
        while True:
            points, next_offset = qdrant_client.scroll(
                collection_name=config.COLLECTION_NAME,
                limit=500,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                src = p.payload.get("source", "")
                ci = p.payload.get("chunk_index", 9999)
                url = p.payload.get("url") or ""
                if src:
                    source_counts[src] = source_counts.get(src, 0) + 1
                    if src not in best or ci < best[src][1]:
                        best[src] = (str(p.id), ci, url)
            if next_offset is None or len(points) < 500:
                break
            offset = next_offset

        if len(best) < 5:
            return []

        sources = list(best.keys())
        ids = [best[s][0] for s in sources]
        urls_list = [best[s][2] for s in sources]

        # Fetch vectors for the selected representative points
        retrieved = qdrant_client.retrieve(
            collection_name=config.COLLECTION_NAME,
            ids=ids,
            with_vectors=True,
            with_payload=True,
        )
        id_to_vec = {str(p.id): (p.vector, (p.payload or {}).get("text", "")) for p in retrieved}

        vectors, final_sources, final_urls, final_texts = [], [], [], []
        for s, pid, url in zip(sources, ids, urls_list):
            if pid in id_to_vec:
                vec, text = id_to_vec[pid]
                vectors.append(vec)
                final_sources.append(s)
                final_urls.append(url)
                final_texts.append(text)

        if len(vectors) < 5:
            return []

        chunk_counts_list = [source_counts.get(s, 1) for s in final_sources]
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            _galaxy_executor, _run_umap, vectors, final_sources, final_urls, chunk_counts_list, final_texts
        )

        _galaxy_cache = {"data": result, "timestamp": time.time()}
        return result

    finally:
        _galaxy_computing = False


# Mount static files LAST (after all routes)
app.mount("/static", StaticFiles(directory="static"), name="static")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
