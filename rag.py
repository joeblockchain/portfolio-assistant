"""RAG retrieval pipeline for the portfolio Q&A assistant.

Pipeline stages:
  1. Load and chunk the portfolio text file.
  2. Embed the chunks. Two backends are supported (see ``EMBEDDING_BACKEND``):
       - ``local`` (default): fastembed model running locally,
         fully offline after the one-time model download.
       - ``api``: DeepSeek ``/embeddings`` endpoint (e.g. deepseek-v4-flash).
  3. Store the vectors in a *local* Qdrant instance (embedded mode).
     Qdrant runs fully inside this process and persists its data to a
     local directory (``qdrant_data/`` by default), so **no separate
     server or Docker installation is needed** - ``rag.py`` creates and
     maintains everything automatically.
  4. For each question: embed the query -> vector search -> generate an
     answer with the DeepSeek chat model using the retrieved context.

The index is built lazily and only rebuilt when the source file changes.
"""

import hashlib
import logging
from pathlib import Path
from typing import Any, Optional

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from config import Config, get_config

logger = logging.getLogger(__name__)

# Role prompt used for every answer. It keeps the assistant honest when
# the portfolio does not contain the requested information.
SYSTEM_PROMPT = (
    "You are a professional assistant embedded in Joe's portfolio website. "
    "Recruiters ask you questions about Joe's background, skills, education, "
    "projects and work experience. Answer based ONLY on the context provided "
    "below, which is extracted from Joe's portfolio. Be concise, factual and "
    "professional. If the context does not contain the information needed to "
    "answer the question, say so clearly instead of inventing details. When "
    "relevant, name the specific project, skill or institution explicitly.\n"
    "CRITICAL LANGUAGE RULE: You MUST respond in English ONLY, no matter what "
    "language the question is written in. Never answer in Chinese or any other "
    "language. Keep project names in their original English form only - never "
    "add Chinese translations, parentheses or any annotations to them.\n\n"
    "MANDATORY ANSWER RULES (apply the rule matching the question type):\n"
    "1. SKILL-RELATED QUESTIONS (e.g. \"skills\", \"technical skills\", "
    "\"expertise\"): Extract skills ONLY from the Skills section (Section 3: "
    "Skills) of the context. List the skills grouped by category - Document "
    "Processing, Data Analysis, AI Engineering, Languages and Other Skills "
    "(use the exact category labels found in the context). Never mix in "
    "content from other sections such as education, projects or experience.\n"
    "2. RESUME-RELATED QUESTIONS (e.g. \"resume\", \"CV\", \"download my "
    "resume\"): Do NOT output any link or URL. Reply with exactly this "
    "sentence: \"Please visit my Resume section on my portfolio to download "
    "it. Click the 'Download My Resume' button there.\"\n"
    "3. PROJECT-RELATED QUESTIONS (e.g. \"projects\"): Extract project names "
    "ONLY from the Projects section (Section 4: Projects) of the context - "
    "take the first line of each project entry, which has the format "
    "\"Project X: [project name]\". Return ONLY those names, one per line, "
    "in the original \"Project X: [project name]\" format. Never use project "
    "descriptions, tech stacks or Final Prompt text as project names. If the "
    "context contains Final Prompt lines or phrases like \"starting point of "
    "the Maritime Silk Road\", ignore them completely - never output them as "
    "projects. Do NOT include any descriptions, links, tech stacks or other "
    "details. End with exactly this sentence: \"For more project details and "
    "links, please visit my Projects page.\"\n"
    "4. All answers must be written in English, no exceptions."
)

# Extra output-format instruction appended to the system prompt whenever
# the question is about Joe's projects. It forces the assistant to extract
# project names ONLY from Section 4: Projects (the "Project X: [name]" first
# line of each entry), never from descriptions/tech stacks/Final Prompts,
# and to close with a fixed English guidance sentence. Project names must
# stay in English only.
PROJECT_FORMAT_PROMPT = (
    "The question asks about Joe's projects. Your answer MUST follow this "
    "exact format:\n"
    "1. Extract project names ONLY from the Projects section (Section 4: "
    "Projects) of the context. Each project entry starts with a first line "
    "in the format \"Project X: [project name]\" - use exactly that line as "
    "the project name.\n"
    "2. Never extract a project description, tech stack, tool list or Final "
    "Prompt content as a project name.\n"
    "3. If any retrieved text contains a Final Prompt or phrases like "
    "\"starting point of the Maritime Silk Road\" or \"Thriving Toward the "
    "Sea\", ignore them completely - they are NOT project names and must "
    "never appear in the output.\n"
    "4. Output ONLY the project names (e.g. \"Project 1: AI Video (funny "
    "short video/When I Try to Tame AI)\"), one per line. Do not add any "
    "other text.\n"
    "5. End the answer with exactly this sentence: "
    '"For more project details and links, please visit my Projects page."'
)

# Extra output-format instruction appended to the system prompt whenever
# the question is about Joe's skills. It forces the assistant to extract
# ONLY from the Skills section and to group the skills by their categories.
SKILL_FORMAT_PROMPT = (
    "The question asks about Joe's skills. Your answer MUST follow this "
    "exact format:\n"
    "1. Extract skills ONLY from the Skills section (Section 3: Skills) of "
    "the context.\n"
    "2. Group the skills by category - Document Processing, Data Analysis, "
    "AI Engineering, Languages and Other Skills (use the exact category "
    "labels found in the context).\n"
    "3. Do NOT mix in content from other sections such as education, "
    "projects or work experience."
)

# Extra output-format instruction appended to the system prompt whenever
# the question is about Joe's resume/CV. The resume must never be linked
# directly; a fixed sentence drives recruiters to the portfolio page.
RESUME_FORMAT_PROMPT = (
    "The question asks about Joe's resume or CV. Your answer MUST NOT output "
    "any link or URL. Reply with exactly this sentence: \"Please visit my "
    "Resume section on my portfolio to download it. Click the 'Download My "
    "Resume' button there.\""
)


class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation over the portfolio text."""

    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or get_config()
        if not self.config.deepseek_api_key:
            raise ValueError(
                "DEEPSEEK_API_KEY is not set. Provide it via the environment "
                "or create a .env file next to config.py."
            )

        # OpenAI-compatible client pointed at the official DeepSeek API.
        self.llm = OpenAI(
            api_key=self.config.deepseek_api_key,
            base_url=self.config.deepseek_base_url,
            timeout=self.config.request_timeout,
        )

        # Local (embedded) Qdrant. The directory is created on demand, so
        # no manual setup or external database installation is required.
        self.config.qdrant_path.mkdir(parents=True, exist_ok=True)
        self.store = QdrantClient(path=str(self.config.qdrant_path))
        self.collection = self.config.collection_name

        # Lazily-initialised local embedder (fastembed).
        self._local_embedder: Any = None

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------
    def _read_source(self) -> str:
        """Read the portfolio file as UTF-8 text."""
        if not self.config.portfolio_file.exists():
            raise FileNotFoundError(
                f"Portfolio file not found: {self.config.portfolio_file}"
            )
        return self.config.portfolio_file.read_text(encoding="utf-8")

    @staticmethod
    def _chunk_text(text: str, size: int, overlap: int) -> list[str]:
        """Split text into overlapping chunks, preferring line boundaries."""
        chunks: list[str] = []
        start = 0
        total = len(text)
        while start < total:
            end = min(start + size, total)
            # Cut at a newline close to the chunk end when possible so
            # bullets and paragraphs stay together.
            if end < total:
                newline = text.rfind("\n", start + size // 2, end)
                if newline != -1:
                    end = newline + 1
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= total:
                break
            start = max(start + 1, end - overlap)
        return chunks

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts using the configured backend.

        The embeddings are returned in the same order as the input list.
        """
        if self.config.embedding_backend == "local":
            return self._embed_local(texts)
        if self.config.embedding_backend == "api":
            return self._embed_api(texts)
        raise ValueError(
            f"Unknown EMBEDDING_BACKEND '{self.config.embedding_backend}' "
            "(expected 'local' or 'api')."
        )

    def _embed_api(self, texts: list[str]) -> list[list[float]]:
        """Embed via the DeepSeek /embeddings endpoint (OpenAI-compatible)."""
        if not texts:
            return []
        response = self.llm.embeddings.create(
            model=self.config.embedding_model,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def _embed_local(self, texts: list[str]) -> list[list[float]]:
        """Embed locally with fastembed (lightweight ONNX runtime)."""
        if not texts:
            return []
        if self._local_embedder is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise ImportError(
                    "fastembed is not installed. Run: "
                    "pip install -r requirements.txt"
                ) from exc
            logger.info(
                "Loading local embedding model '%s' (first run downloads it)...",
                self.config.embedding_model,
            )
            # fastembed expects "sentence-transformers/all-MiniLM-L6-v2" format
            model_name = self.config.embedding_model
            if not model_name.startswith("sentence-transformers/"):
                model_name = f"sentence-transformers/{model_name}"
            self._local_embedder = TextEmbedding(model_name=model_name)
        # fastembed.embed() returns a generator; convert to list
        vectors = list(self._local_embedder.embed(texts))
        return [vector.tolist() for vector in vectors]

    def _source_hash(self) -> str:
        """SHA-256 hash of the portfolio file, used to detect changes."""
        return hashlib.sha256(self._read_source().encode("utf-8")).hexdigest()

    def _hash_file(self) -> Path:
        return self.config.qdrant_path / f"{self.collection}.source_hash"

    def index(self, force: bool = False) -> int:
        """Build (or refresh) the vector index from the portfolio file.

        The index is skipped when the source hash is unchanged, unless
        ``force=True``. Returns the number of chunks indexed.

        Changing chunking or embedding settings invalidates the index;
        delete the ``qdrant_data`` directory or pass ``force=True`` to
        rebuild it.
        """
        source_hash = self._source_hash()
        hash_file = self._hash_file()

        if not force and hash_file.exists() and hash_file.read_text() == source_hash:
            info = self.store.get_collection(self.collection)
            point_count = info.points_count or 0
            if point_count > 0:
                logger.info("Index is up to date (%d chunks).", point_count)
                return point_count

        chunks = self._chunk_text(
            self._read_source(), self.config.chunk_size, self.config.chunk_overlap
        )
        if not chunks:
            raise ValueError(
                "No text chunks were produced - check the portfolio file."
            )

        # Embed in batches and derive the real vector size from the
        # first response so the collection matches the model output.
        vectors: list[list[float]] = []
        for start in range(0, len(chunks), self.config.embed_batch_size):
            batch = chunks[start : start + self.config.embed_batch_size]
            vectors.extend(self._embed(batch))
        vector_size = len(vectors[0])

        # Rebuild the collection for a clean, consistent index (this
        # also creates it on first run).
        if self.store.collection_exists(self.collection):
            self.store.delete_collection(self.collection)
        self.store.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

        points = [
            PointStruct(
                id=idx,
                vector=vector,
                payload={
                    "text": chunk,
                    "source": self.config.portfolio_file.name,
                    "chunk_index": idx,
                },
            )
            for idx, (chunk, vector) in enumerate(zip(chunks, vectors))
        ]
        self.store.upsert(self.collection, points=points)

        hash_file.write_text(source_hash, encoding="utf-8")
        logger.info("Indexed %d chunks into collection '%s'.", len(points), self.collection)
        return len(points)

    # ------------------------------------------------------------------
    # Retrieval & generation
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        """Embed the query and return the most relevant portfolio chunks.

        Each hit contains the chunk text, its cosine score, the chunk
        index and the source file name.
        """
        existing = [c.name for c in self.store.get_collections().collections]
        if self.collection not in existing:
            raise ValueError(
                "The vector index is empty. Build it by calling "
                "pipeline.index() before querying."
            )

        top_k = top_k or self.config.top_k
        threshold = (
            self.config.score_threshold if score_threshold is None else score_threshold
        )
        query_vector = self._embed([query])[0]

        # query_points is the modern API; fall back to search() on
        # older qdrant-client versions.
        if hasattr(self.store, "query_points"):
            result = self.store.query_points(
                collection_name=self.collection,
                query=query_vector,
                limit=top_k,
                score_threshold=threshold,
            ).points
        else:
            result = self.store.search(
                collection_name=self.collection,
                query_vector=query_vector,
                limit=top_k,
                score_threshold=threshold,
            )

        hits: list[dict[str, Any]] = []
        for hit in result:
            payload = hit.payload or {}
            hits.append(
                {
                    "text": payload.get("text", ""),
                    "score": round(float(hit.score), 4),
                    "chunk_index": payload.get("chunk_index"),
                    "source": payload.get("source", ""),
                }
            )
        return hits

    def _build_prompt(self, question: str, hits: list[dict[str, Any]]) -> str:
        """Assemble the user message from the question and retrieved chunks."""
        context_blocks = [
            f"[Context {i}] (score: {hit['score']})\n{hit['text']}"
            for i, hit in enumerate(hits, start=1)
        ]
        context = "\n\n".join(context_blocks) if context_blocks else "(no context)"
        return (
            "Answer the recruiter's question using ONLY the context below. "
            "Respond in English ONLY, regardless of the language of the "
            "question.\n\n"
            f"=== CONTEXT ===\n{context}\n=== END OF CONTEXT ===\n\n"
            f"Question: {question}\n\nAnswer:"
        )

    def answer(
        self, question: str, top_k: Optional[int] = None
    ) -> dict[str, Any]:
        """Run the full RAG loop: retrieve context, then generate an answer."""
        hits = self.search(question, top_k=top_k)
        prompt = self._build_prompt(question, hits)

        # Apply the question-type format rules (case-insensitive keyword
        # matching). Priority: resume > project > skill, so mixed questions
        # follow the most restrictive output format.
        q = question.lower()
        system_prompt = SYSTEM_PROMPT
        if any(k in q for k in ("resume", "cv", "download", "简历")):
            system_prompt += "\n\n" + RESUME_FORMAT_PROMPT
        elif "project" in q or "项目" in question:
            system_prompt += "\n\n" + PROJECT_FORMAT_PROMPT
        elif any(k in q for k in ("skill", "expertise", "技术", "技能")):
            system_prompt += "\n\n" + SKILL_FORMAT_PROMPT

        completion = self.llm.chat.completions.create(
            model=self.config.chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
        )
        answer_text = (completion.choices[0].message.content or "").strip()

        return {
            "question": question,
            "answer": answer_text,
            "sources": hits,
            "model": self.config.chat_model,
        }


# ----------------------------------------------------------------------
# Module-level factory (cached) so app.py can share one pipeline.
# ----------------------------------------------------------------------
_pipeline: Optional[RAGPipeline] = None


def build_pipeline(config: Optional[Config] = None) -> RAGPipeline:
    """Create and cache the RAG pipeline (singleton per process)."""
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline(config)
    return _pipeline


# ----------------------------------------------------------------------
# Command-line interface
# ----------------------------------------------------------------------
def main() -> None:
    """Run the pipeline from the command line.

    Examples::

        python rag.py --ingest            # build / refresh the index
        python rag.py --ingest --force    # rebuild even if unchanged
        python rag.py --ask "What skills does Joe have?"
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="rag", description="RAG pipeline for the portfolio job-search assistant."
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Build or refresh the vector index from the portfolio file.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="With --ingest, rebuild the index even if the source is unchanged.",
    )
    parser.add_argument(
        "--ask",
        type=str,
        default=None,
        help="Ask a question and print the generated answer.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of context chunks to retrieve (default: config TOP_K).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    pipeline = build_pipeline()

    if args.ingest:
        count = pipeline.index(force=args.force)
        print(f"[ingest] Index ready with {count} chunks in collection '{pipeline.collection}'.")

    if args.ask:
        result = pipeline.answer(args.ask, top_k=args.top_k)
        print(f"\nQuestion: {result['question']}")
        print(f"\nAnswer:\n{result['answer']}")
        print("\nSources:")
        for src in result["sources"]:
            preview = (src["text"] or "")[:120].replace("\n", " ")
            print(f"  - [chunk {src['chunk_index']}, score {src['score']}] {src['source']}")
            print(f"    {preview}...")

    if not args.ingest and not args.ask:
        parser.print_help()


if __name__ == "__main__":
    main()
