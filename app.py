"""FastAPI backend for the portfolio RAG assistant.

Exposes a POST ``/ask`` endpoint that answers recruiters' questions about
the candidate using the RAG pipeline defined in :mod:`rag`.

Run with::

    uvicorn app:app --host 0.0.0.0 --port 8000

Interactive API docs are available at ``/docs``.
"""

import logging
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agent import PortfolioAgent, build_agent
from config import get_config
from rag import build_pipeline

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Request / response models
# ----------------------------------------------------------------------
class AskRequest(BaseModel):
    """Body of a POST /ask request."""

    question: str = Field(..., min_length=1, description="Recruiter's question about the candidate.")
    top_k: Optional[int] = Field(
        None, ge=1, le=29, description="Number of context chunks to retrieve (optional)."
    )
    session_id: Optional[str] = Field(
        None, description="Conversation id for multi-turn memory (optional)."
    )


class Source(BaseModel):
    """One retrieved context chunk used to answer."""

    text: str
    score: float
    chunk_index: Optional[int] = None
    source: str = ""


class AskResponse(BaseModel):
    """Body of a POST /ask response."""

    question: str
    answer: str
    sources: list[Source]
    model: str
    session_id: str


class HealthResponse(BaseModel):
    """Body of the GET /health response."""

    status: str
    indexed_chunks: int
    collection: str
    embedding_model: str
    chat_model: str


# ----------------------------------------------------------------------
# Application lifecycle
# ----------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: initialize the RAG pipeline and build the vector index.

    The server still starts if indexing fails (e.g. bad API key) so the
    error becomes visible through /health and /ask instead of a crash.
    """
    config = get_config()
    if not config.deepseek_api_key:
        logger.error(
            "DEEPSEEK_API_KEY is missing - /ask will fail until it is set "
            "(via environment or a .env file)."
        )

    # Build the RAG index first (the agent's retrieve_portfolio tool reuses it).
    pipeline = build_pipeline(config)
    try:
        app.state.indexed_chunks = pipeline.index()
        logger.info("Index ready with %d chunks.", app.state.indexed_chunks)
    except Exception as exc:  # keep the server up; /ask surfaces the error
        logger.error("Failed to build the index at startup: %s", exc)
        app.state.indexed_chunks = 0
    # Phase 1a: the /ask route now goes through the tool-calling agent.
    app.state.agent = build_agent(config)
    yield


app = FastAPI(
    title="Portfolio RAG Assistant",
    description=(
        "RAG-powered Q&A backend that answers recruiters' questions "
        "about Joe's portfolio."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow the portfolio site to call this API from any origin.
# Restrict this list in production (e.g. to your portfolio domain).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------
@app.get("/", summary="Service info")
def root() -> dict:
    return {
        "service": "Portfolio RAG Assistant",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, summary="Health & index status")
def health() -> HealthResponse:
    config = get_config()
    return HealthResponse(
        status="ok",
        indexed_chunks=getattr(app.state, "indexed_chunks", 0),
        collection=config.collection_name,
        embedding_model=config.embedding_model,
        chat_model=config.chat_model,
    )


@app.post("/ask", response_model=AskResponse, summary="Answer a recruiter question")
def ask(request: AskRequest) -> AskResponse:
    """Answer via the tool-calling agent, with optional multi-turn memory."""
    agent: PortfolioAgent = getattr(app.state, "agent", None)
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent is not initialized.")

    # Accept a client-supplied session id; otherwise start a new conversation.
    session_id = request.session_id or str(uuid.uuid4())

    try:
        result = agent.answer(request.question, session_id=session_id)
    except ValueError as exc:
        # Expected errors (missing index, empty config, ...)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        # Upstream errors (API key invalid, rate limit, network, ...)
        logger.exception("Failed to answer question.")
        raise HTTPException(
            status_code=500, detail=f"Failed to generate an answer: {exc}"
        ) from exc

    return AskResponse(
        question=result["question"],
        answer=result["answer"],
        sources=[Source(**source) for source in result["sources"]],
        model=result["model"],
        session_id=result["session_id"],
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
