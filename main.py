import io
import json
import os
import re
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from pypdf import PdfReader

from sandbox import run_code

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VECTORS_PATH = DATA_DIR / "vectors.json"
STATIC_DIR = BASE_DIR / "static"
INDEX_HTML = STATIC_DIR / "index.html"

OLLAMA_BASE_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
LLM_MODEL = "phi3:mini"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 500

app = FastAPI(
    title="Offline-First Exam & Lab Code Evaluator",
    description="100% offline local AI exam prep & lab code evaluator powered by Ollama.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _load_vectors() -> list[dict[str, Any]]:
    _ensure_data_dir()
    if not VECTORS_PATH.exists():
        return []
    try:
        with VECTORS_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _save_vectors(entries: list[dict[str, Any]]) -> None:
    _ensure_data_dir()
    with VECTORS_PATH.open("w", encoding="utf-8") as f:
        json.dump(entries, f)


def _chunk_text(text: str, size: int = CHUNK_SIZE) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    return [cleaned[i : i + size].strip() for i in range(0, len(cleaned), size) if cleaned[i : i + size].strip()]


def _extract_json(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    raise ValueError("Model response did not contain valid JSON.")


async def _ollama_embed(text: str) -> list[float]:
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text},
        )
        resp.raise_for_status()
        data = resp.json()
        embedding = data.get("embedding")
        if not isinstance(embedding, list) or not embedding:
            raise HTTPException(
                status_code=502,
                detail="Ollama returned an empty embedding. Ensure 'nomic-embed-text' is pulled.",
            )
        return embedding


async def _ollama_generate(prompt: str, format_json: bool = False) -> str:
    payload: dict[str, Any] = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False,
    }
    if format_json:
        payload["format"] = "json"
    async with httpx.AsyncClient(timeout=180.0) as client:
        resp = await client.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return str(data.get("response", "")).strip()


def _top_k_chunks(query_embedding: list[float], entries: list[dict[str, Any]], k: int = 3) -> list[dict[str, Any]]:
    valid = [e for e in entries if isinstance(e.get("embedding"), list) and len(e["embedding"]) == len(query_embedding)]
    if not valid:
        return []
    matrix = np.array([e["embedding"] for e in valid], dtype=np.float32)
    q = np.array(query_embedding, dtype=np.float32)
    q_norm = np.linalg.norm(q)
    if q_norm == 0:
        return valid[:k]
    m_norms = np.linalg.norm(matrix, axis=1)
    denom = np.where(m_norms == 0, 1.0, m_norms * q_norm)
    scores = np.dot(matrix, q) / denom
    top_indices = np.argsort(scores)[::-1][:k]
    return [
        {
            "source": valid[idx].get("source", "uploaded.pdf"),
            "text": valid[idx].get("text", ""),
            "score": round(float(scores[idx]), 4),
        }
        for idx in top_indices
    ]


class TestCase(BaseModel):
    input: str = ""
    expected: str = ""


class GenerateRequest(BaseModel):
    topic: str = Field(..., min_length=1)
    language: str = "python"


class RunRequest(BaseModel):
    language: str
    code: str
    test_cases: list[TestCase] = Field(default_factory=list)


class HintRequest(BaseModel):
    problem: str
    code: str
    language: str = "python"
    level: int = Field(1, ge=1, le=3)
    error: str = ""


class GradeRequest(BaseModel):
    problem: str
    code: str
    language: str = "python"
    test_results: Optional[dict[str, Any]] = None


class ExportRequest(BaseModel):
    topic: str
    practice_set: dict[str, Any]
    code: str = ""
    language: str = "python"
    grade_result: Optional[dict[str, Any]] = None


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(INDEX_HTML)


@app.get("/health")
async def health_check() -> dict[str, Any]:
    ollama_reachable = False
    available_models: list[str] = []
    ollama_error = ""

    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            resp.raise_for_status()
            tags_data = resp.json()
            ollama_reachable = True
            available_models = [m.get("name", "") for m in tags_data.get("models", []) if m.get("name")]
    except Exception as exc:
        ollama_error = str(exc)

    def _has_model(target: str) -> bool:
        return any(m == target or m.startswith(f"{target}:") for m in available_models)

    vectors = _load_vectors()
    return {
        "status": "ok" if ollama_reachable else "degraded",
        "ollama_reachable": ollama_reachable,
        "ollama_url": OLLAMA_BASE_URL,
        "ollama_error": ollama_error,
        "models": {
            "phi3_mini": _has_model(LLM_MODEL),
            "nomic_embed_text": _has_model(EMBED_MODEL),
            "available": available_models,
        },
        "compilers": {
            "python": bool(shutil.which("python") or sys.executable),
            "java": bool(shutil.which("javac") and shutil.which("java")),
            "c": bool(shutil.which("gcc")),
        },
        "vector_count": len(vectors),
    }


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)) -> dict[str, Any]:
    filename = file.filename or "syllabus.pdf"
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        reader = PdfReader(io.BytesIO(content))
        pages_text = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse PDF: {exc}") from exc

    full_text = "\n".join(pages_text)
    chunks = _chunk_text(full_text, CHUNK_SIZE)
    if not chunks:
        raise HTTPException(status_code=400, detail="No extractable text found in PDF.")

    existing = _load_vectors()
    new_entries: list[dict[str, Any]] = []
    try:
        for idx, chunk in enumerate(chunks):
            embedding = await _ollama_embed(chunk)
            new_entries.append(
                {
                    "id": f"{uuid.uuid4().hex[:8]}-{idx}",
                    "source": filename,
                    "text": chunk,
                    "embedding": embedding,
                }
            )
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Ollama embedding request failed ({OLLAMA_BASE_URL}): {exc}",
        ) from exc

    combined = existing + new_entries
    _save_vectors(combined)
    return {
        "filename": filename,
        "chunks_added": len(new_entries),
        "total_chunks": len(combined),
    }


@app.post("/generate")
async def generate_practice_set(req: GenerateRequest) -> dict[str, Any]:
    entries = _load_vectors()
    retrieved_chunks: list[dict[str, Any]] = []

    if entries:
        try:
            query_emb = await _ollama_embed(req.topic)
            retrieved_chunks = _top_k_chunks(query_emb, entries, k=3)
        except httpx.HTTPError:
            retrieved_chunks = []

    context_block = (
        "\n\n".join(
            f"[Source: {c['source']} | Similarity: {c['score']}]\n{c['text']}"
            for c in retrieved_chunks
        )
        if retrieved_chunks
        else "No PDF syllabus uploaded yet. Use standard Computer Science & Engineering university curriculum knowledge."
    )

    prompt = f"""You are a Computer Science & Engineering exam and lab setter.
Use the syllabus context below to create an exam practice set for the topic: "{req.topic}".

SYLLABUS CONTEXT:
{context_block}

Return ONLY valid JSON matching this exact schema:
{{
  "topic": "{req.topic}",
  "short_questions": [
    {{"question": "...", "answer": "concise 2-mark answer", "marks": 2}},
    {{"question": "...", "answer": "concise 2-mark answer", "marks": 2}},
    {{"question": "...", "answer": "concise 2-mark answer", "marks": 2}}
  ],
  "long_question": {{
    "question": "detailed 16-mark university exam question",
    "rubric": ["4 marks: ...", "4 marks: ...", "4 marks: ...", "4 marks: ..."],
    "sample_outline": "key points expected in the answer",
    "marks": 16
  }},
  "lab_problem": {{
    "title": "concise lab problem title",
    "description": "clear problem statement reading from stdin and printing to stdout",
    "input_format": "exact stdin format",
    "output_format": "exact stdout format",
    "starter_code": {{
      "python": "def solve():\\n    # read from input()\\n    pass\\n\\nif __name__ == '__main__':\\n    solve()",
      "java": "import java.util.*;\\n\\npublic class Main {{\\n    public static void main(String[] args) {{\\n        Scanner sc = new Scanner(System.in);\\n    }}\\n}}",
      "c": "#include <stdio.h>\\n\\nint main() {{\\n    return 0;\\n}}"
    }},
    "test_cases": [
      {{"input": "sample input 1", "expected": "exact output 1"}},
      {{"input": "sample input 2", "expected": "exact output 2"}},
      {{"input": "sample input 3", "expected": "exact output 3"}}
    ]
  }}
}}
"""

    try:
        raw = await _ollama_generate(prompt, format_json=True)
        parsed = _extract_json(raw)
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Ollama generation failed ({OLLAMA_BASE_URL}): {exc}",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    short_qs = parsed.get("short_questions") or []
    long_q = parsed.get("long_question") or {}
    lab = parsed.get("lab_problem") or {}

    return {
        "topic": parsed.get("topic", req.topic),
        "retrieved_chunks": retrieved_chunks,
        "short_questions": short_qs[:3],
        "long_question": {
            "question": long_q.get("question", f"Explain {req.topic} in detail with examples."),
            "rubric": long_q.get("rubric", ["Definition & Theory (4)", "Algorithm/Architecture (6)", "Complexity/Analysis (4)", "Example (2)"]),
            "sample_outline": long_q.get("sample_outline", ""),
            "marks": 16,
        },
        "lab_problem": {
            "title": lab.get("title", f"{req.topic} Lab Exercise"),
            "description": lab.get("description", ""),
            "input_format": lab.get("input_format", "Standard input"),
            "output_format": lab.get("output_format", "Standard output"),
            "starter_code": lab.get("starter_code", {}),
            "test_cases": (lab.get("test_cases") or [])[:3],
        },
    }


@app.post("/run")
async def run_lab_code(req: RunRequest) -> dict[str, Any]:
    cases = [tc.model_dump() for tc in req.test_cases]
    return run_code(req.language, req.code, cases)


@app.post("/hint")
async def generate_hint(req: HintRequest) -> dict[str, Any]:
    level_instructions = {
        1: "Level 1 (Conceptual): Explain only the high-level concept, data structure, or algorithmic intuition needed. Do NOT mention code lines or syntax, and NEVER write solution code.",
        2: "Level 2 (Bug Focus): Inspect the student's current code and error message, and point out the specific logical bug, boundary condition, or I/O mismatch. Do NOT write fixed solution code.",
        3: "Level 3 (Pseudocode): Provide numbered high-level pseudocode steps to solve the problem. NEVER output complete compilable/runnable solution code in Python, Java, or C.",
    }

    prompt = f"""You are a strict Computer Science lab TA.
Provide a {level_instructions[req.level]}

PROBLEM:
{req.problem}

STUDENT LANGUAGE: {req.language}
STUDENT CODE:
```
{req.code}
```

EXECUTION ERROR / OUTPUT (if any):
{req.error or "None"}

Respond concisely in plain markdown. Never provide full working solution code."""

    try:
        hint_text = await _ollama_generate(prompt, format_json=False)
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Ollama hint request failed ({OLLAMA_BASE_URL}): {exc}",
        ) from exc

    return {"level": req.level, "hint": hint_text}


@app.post("/grade")
async def grade_submission(req: GradeRequest) -> dict[str, Any]:
    test_summary = json.dumps(req.test_results or {}, indent=2)
    prompt = f"""You are a strict university CSE lab evaluator.
Grade the student's {req.language} submission out of 10 across:
- correctness (0 to 5)
- complexity (time and space complexity efficiency, 0 to 3)
- cleanliness (readability, naming, structure, 0 to 2)

PROBLEM:
{req.problem}

STUDENT CODE ({req.language}):
```
{req.code}
```

TEST RUN RESULTS:
{test_summary}

Return ONLY valid JSON matching this schema:
{{
  "total_score": 8,
  "correctness": {{"score": 4, "max": 5, "notes": "..."}},
  "complexity": {{"score": 2, "max": 3, "time": "O(n)", "space": "O(1)", "notes": "..."}},
  "cleanliness": {{"score": 2, "max": 2, "notes": "..."}},
  "feedback": "2-3 sentence summary of strengths and improvements"
}}
"""

    try:
        raw = await _ollama_generate(prompt, format_json=True)
        parsed = _extract_json(raw)
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Ollama grading failed ({OLLAMA_BASE_URL}): {exc}",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return parsed


@app.post("/export")
async def export_revision_sheet(req: ExportRequest) -> Response:
    ps = req.practice_set or {}
    short_qs = ps.get("short_questions", [])
    long_q = ps.get("long_question", {})
    lab = ps.get("lab_problem", {})

    lines = [
        f"# Revision Sheet: {req.topic}",
        "",
        "## Part A — 2-Mark Short Answer Questions",
        "",
    ]

    for idx, item in enumerate(short_qs, start=1):
        lines.append(f"### Q{idx}. {item.get('question', '')} *(2 Marks)*")
        lines.append(f"**Answer:** {item.get('answer', '')}")
        lines.append("")

    lines.extend(
        [
            "## Part B — 16-Mark Long Answer Question",
            "",
            f"**Question:** {long_q.get('question', '')}",
            "",
            "**Marking Rubric:**",
        ]
    )
    for r in long_q.get("rubric", []):
        lines.append(f"- {r}")
    if long_q.get("sample_outline"):
        lines.extend(["", f"**Key Outline:** {long_q.get('sample_outline')}"])

    lines.extend(
        [
            "",
            f"## Part C — Lab Problem: {lab.get('title', 'Coding Exercise')}",
            "",
            lab.get("description", ""),
            "",
            f"- **Input Format:** {lab.get('input_format', '')}",
            f"- **Output Format:** {lab.get('output_format', '')}",
            "",
            "### Test Cases",
        ]
    )

    for idx, tc in enumerate(lab.get("test_cases", []), start=1):
        lines.extend(
            [
                f"**Case {idx}**",
                f"- Input: `{tc.get('input', '')}`",
                f"- Expected: `{tc.get('expected', '')}`",
            ]
        )

    if req.code.strip():
        lines.extend(
            [
                "",
                f"### Submitted Solution ({req.language})",
                f"```{req.language}",
                req.code.rstrip(),
                "```",
            ]
        )

    if req.grade_result:
        lines.extend(
            [
                "",
                "### AI Evaluation",
                f"- **Total Score:** {req.grade_result.get('total_score', 'N/A')} / 10",
                f"- **Feedback:** {req.grade_result.get('feedback', '')}",
            ]
        )

    markdown_body = "\n".join(lines) + "\n"
    slug = re.sub(r"[^a-z0-9]+", "-", req.topic.lower()).strip("-") or "topic"
    headers = {
        "Content-Disposition": f'attachment; filename="revision-sheet-{slug}.md"'
    }
    return Response(content=markdown_body, media_type="text/markdown; charset=utf-8", headers=headers)
