import os
import re
import time
import logging
from pathlib import Path
from typing import Optional
from collections import Counter
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException, BackgroundTasks, File, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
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


# Mount static files LAST (after all routes)
app.mount("/static", StaticFiles(directory="static"), name="static")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
