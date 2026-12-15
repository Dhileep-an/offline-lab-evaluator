# Offline-First Exam & Lab Code Evaluator

A 100% offline, privacy-preserving Computer Science exam preparation and lab code evaluation workbench built by **[@Dhileep-an](https://github.com/Dhileep-an)**.

- **Live Preview (GitHub Pages)**: https://dhileep-an.github.io/offline-lab-evaluator/
- **Local AI Engine**: [Ollama](https://ollama.com) (`phi3:mini` for exam generation, pedagogical hints & grading; `nomic-embed-text` for PDF RAG embeddings)
- **Lightweight Stack**: FastAPI (`main.py`), `numpy` JSON vector store (`./data/vectors.json`), 5-second subprocess code sandbox (`sandbox.py`), and a single-file Tailwind CSS + vanilla JS frontend (`static/index.html`).

---

## Features

- **Syllabus PDF RAG**: Upload university syllabus or lab PDFs (`pypdf` 500-char chunking + `nomic-embed-text` embeddings + `numpy` cosine similarity).
- **University Exam Generator**: Produces 3 short-answer (2-mark) questions, 1 long-answer (16-mark) question with marking rubric, and 1 lab coding problem with starter code and 3 test cases.
- **5-Second Multi-Language Sandbox**: Compiles and executes **Python**, **Java** (`javac`/`java` with automatic `public class <Name>` detection), and **C** (`gcc`) inside isolated temporary directories.
- **Tiered Hints (No Spoiling)**: Level 1 (conceptual), Level 2 (bug focus), and Level 3 (pseudocode) without revealing complete working solution code.
- **Rubric Grader & Markdown Export**: Scores correctness, time/space complexity, and code cleanliness out of 10, and exports downloadable `.md` revision sheets.

---

## Local Setup (Windows 11)

### 1. Install Prerequisites & Pull Local Ollama Models
Ensure **Python 3.11+**, **JDK (`javac`/`java`)**, **MinGW-w64 (`gcc`)**, and **Ollama** are installed and on `PATH`.

```powershell
ollama pull phi3:mini
ollama pull nomic-embed-text
```

### 2. Create Virtual Environment & Install Dependencies
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Run the Evaluator
```powershell
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Open **http://127.0.0.1:8000** in your browser.

---

## Project Structure

```text
offline-lab-evaluator/
├── .antigravityrules
├── .github/workflows/deploy.yml
├── .gitignore
├── README.md
├── deploy.ps1
├── main.py
├── requirements.txt
├── sandbox.py
└── static/
    └── index.html
```
