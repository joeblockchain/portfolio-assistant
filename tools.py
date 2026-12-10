"""Tool layer for the Portfolio Agent (Phase 1a).

Every tool is a plain Python function that returns a JSON-serialisable dict.
TOOL_SCHEMAS follows the OpenAI-compatible function-calling format that
DeepSeek accepts:

    {"type": "function",
     "function": {"name": ..., "description": ..., "parameters": {...}}}

`parameters` is a JSON Schema object describing the tool's arguments.
The agent sends this list as `tools` with `tool_choice="auto"`.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Optional

from config import Config, get_config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Parsing helpers (read directly from the existing knowledge base)
# ---------------------------------------------------------------------------
def _read_portfolio(config: Config) -> str:
    path = config.portfolio_file
    if not path.exists():
        raise FileNotFoundError(f"Portfolio file not found: {path}")
    return path.read_text(encoding="utf-8")


def _section(text: str, title: str) -> str:
    """Return the body of a `【Section N: <title>】` block."""
    match = re.search(r"【Section \d+:\s*" + re.escape(title) + r"】", text)
    if not match:
        return ""
    start = match.end()
    nxt = re.search(r"【Section \d+:", text[start:])
    end = start + nxt.start() if nxt else len(text)
    return text[start:end].strip()


class ToolRegistry:
    """Owns the tool functions and executes them by name."""

    def __init__(
        self,
        config: Optional[Config] = None,
        pipeline: Any = None,
    ) -> None:
        self.config = config or get_config()
        # Injected so retrieve_portfolio can reuse the existing RAG index.
        self.pipeline = pipeline
        self._tools: dict[str, Callable[..., dict[str, Any]]] = {
            "get_project_list": self.get_project_list,
            "get_all_project_details": self.get_all_project_details,
            "get_project_detail": self.get_project_detail,
            "get_skills": self.get_skills,
            "get_education": self.get_education,
            "get_resume_guide": self.get_resume_guide,
            "get_contact": self.get_contact,
            "retrieve_portfolio": self.retrieve_portfolio,
        }

    # ---- individual tools -------------------------------------------------
    def get_project_list(self) -> dict[str, Any]:
        text = _section(_read_portfolio(self.config), "Projects")
        names = re.findall(r"^Project \d+:\s*(.+)$", text, flags=re.MULTILINE)
        projects = [name.strip() for name in names]
        return {"projects": projects, "count": len(projects)}

    def get_all_project_details(self) -> dict[str, Any]:
        """Parse all six Section 4 projects into structured summaries.

        Returns one dict per project with the keys name / tool / approach /
        outcome / contribution. Fields absent in the source text are returned
        as empty strings rather than omitted, so the shape stays uniform.
        """
        text = _section(_read_portfolio(self.config), "Projects")
        blocks = re.split(r"(?=^Project \d+:\s*)", text, flags=re.MULTILINE)

        def field(block: str, label: str) -> str:
            m = re.search(r"^-\s*" + label + r":\s*(.*)$", block, flags=re.MULTILINE)
            if not m:
                return ""
            value = m.group(1).strip()
            # A field value may continue on following non "- Label:" lines.
            tail_lines = block[m.end():].splitlines()
            for line in tail_lines:
                if re.match(r"^-\s*\w", line) or re.match(r"^Project \d+:", line):
                    break
                if line.strip():
                    value += " " + line.strip()
            return value.strip()

        projects: list[dict[str, str]] = []
        for block in blocks:
            block = block.strip()
            if not block.startswith("Project"):
                continue
            name = block.splitlines()[0].strip()
            projects.append(
                {
                    "name": name,
                    "tool": field(block, "Tool"),
                    "approach": field(block, "Approach"),
                    "outcome": field(block, "Outcome"),
                    "contribution": field(block, "Contribution"),
                }
            )
        return {"projects": projects, "count": len(projects)}

    def get_project_detail(self, project_name: str) -> dict[str, Any]:
        text = _section(_read_portfolio(self.config), "Projects")
        blocks = re.split(r"(?=^Project \d+:\s*)", text, flags=re.MULTILINE)
        needle = (project_name or "").strip().lower()
        for block in blocks:
            block = block.strip()
            if not block.startswith("Project"):
                continue
            first_line = block.splitlines()[0]
            if needle in first_line.lower() or first_line.lower() in needle:
                return {"project": first_line, "details": block}
        return {"error": f"No project matching '{project_name}' was found."}

    def get_skills(self) -> dict[str, Any]:
        return {"skills": _section(_read_portfolio(self.config), "Skills")}

    def get_education(self) -> dict[str, Any]:
        text = _section(_read_portfolio(self.config), "About Me")
        match = re.search(r"Education Background\s*(.*?)(?=Strengths /|\Z)", text, re.DOTALL)
        return {"education": match.group(1).strip() if match else ""}

    def get_resume_guide(self) -> dict[str, Any]:
        # Never expose a direct link; drive the visitor to the portfolio page.
        return {
            "guide": (
                "Please visit my Resume section on my portfolio to download it. "
                "Click the 'Download My Resume' button there."
            )
        }

    def get_contact(self) -> dict[str, Any]:
        # Enabled by default per spec — no config flag required.
        return {"contact": _section(_read_portfolio(self.config), "Contact")}

    def retrieve_portfolio(
        self, query: str, top_k: Optional[int] = None
    ) -> dict[str, Any]:
        if self.pipeline is None:
            return {"error": "Vector index is not available in this agent instance."}
        hits = self.pipeline.search(query, top_k=top_k)
        return {
            "query": query,
            "results": [
                {"text": hit["text"], "score": hit["score"]} for hit in hits
            ],
        }

    # ---- dispatch ---------------------------------------------------------
    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        fn = self._tools.get(name)
        if fn is None:
            logger.warning("[Tool] unknown tool requested: %s", name)
            return {"error": f"Unknown tool: {name}"}
        try:
            result = fn(**arguments)
            logger.info("[Tool] %s(%s) -> ok", name, arguments)
            return result
        except Exception as exc:  # noqa: BLE001 - surface a clean tool error to the model
            logger.exception("[Tool] %s failed", name)
            return {"error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# OpenAI-compatible function-calling schema (DeepSeek accepts this as-is)
# ---------------------------------------------------------------------------
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_project_list",
            "description": (
                "Return the complete list of all project names from Joe's portfolio. "
                "Use this whenever the user asks to list, show, enumerate, or name all "
                "projects, or asks 'what projects has Joe done'. Returns project names only."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_all_project_details",
            "description": (
                "Call this tool whenever the user asks to introduce, describe, "
                "explain or give details about the projects - e.g. 'introduce your "
                "projects', 'tell me about your projects', 'what did your projects "
                "do', 'describe your project work'. It returns every project with "
                "its tool, approach, outcome and contribution. Use this instead of "
                "get_project_list when the user wants substance, not just names."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_project_detail",
            "description": (
                "Return the full details (tools, approach, outcome, links) of one "
                "specific project. Use when the user asks about a named project."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "project_name": {
                        "type": "string",
                        "description": "The project name or a distinguishing keyword.",
                    }
                },
                "required": ["project_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_skills",
            "description": "Return all of Joe's skills grouped by category.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_education",
            "description": "Return Joe's education background.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_resume_guide",
            "description": (
                "Return the guidance sentence for downloading the resume. Use whenever "
                "the user asks for a resume or CV; do NOT output any link directly."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_contact",
            "description": "Return Joe's contact information (email).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "retrieve_portfolio",
            "description": (
                "Semantic search over the portfolio text. Use only for free-form "
                "questions not covered by the specific tools above (e.g. internships)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of context chunks to retrieve.",
                    },
                },
                "required": ["query"],
            },
        },
    },
]
