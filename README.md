# Academic RAG Search Engine

A Retrieval-Augmented Generation (RAG) semantic search engine for academic research papers built with **LangChain**, **FAISS**, **PyPDF**, and **OpenAI / OpenRouter** embeddings.

---

## Key Features

- **Structured PDF Parsing (`parse_trainer_pdf`):** Extracts per-page text, paper title, abstract, keywords, and publication year metadata from `AI_Research_Paper_10_Pages_Text_Only.pdf` into LangChain `Document` objects (`structured_documents.json`).
- **Dual-Provider Embedding Failover (`create_embeddings`):** Automatically selects **OpenRouter** (with a 4-model failover chain: `openai/text-embedding-3-large`, `nvidia/nemotron-3-embed-1b:free`, `nvidia/llama-nemotron-embed-vl-1b-v2:free`, `liquid/lfm-2.5-embedding-350m:free`) or **OpenAI** (`text-embedding-3-large`) and verifies connectivity before indexing.
- **FAISS Vector Indexing & Recency-First Ranking (`search_academic_papers`):** Retrieves top candidate matches via `similarity_search_with_relevance_scores` and ranks results by publication recency with semantic relevance as the tie-breaker.

---

## Project Structure

```text
Academic-RAG-Search-Engine/
├── main.py                                  # PDF ingestion, FAISS indexing, and semantic search CLI
├── requirements.txt                         # Python dependencies
├── AI_Research_Paper_10_Pages_Text_Only.pdf # Source research paper
├── structured_documents.json                # Parsed structured page records
├── .env.example                             # Environment variable template
├── .gitignore                               # Excludes .env, virtualenvs, and cache files
└── LICENSE                                  # MIT License
```

---

## Setup & Usage

### 1. Clone & create a virtual environment

```bash
git clone https://github.com/priyanshuparewa-cmky/Academic-RAG-Search-Engine.git
cd Academic-RAG-Search-Engine
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API key

Copy `.env.example` to `.env` and add your OpenRouter or OpenAI API key:

```env
OPENROUTER_API_KEY="your-openrouter-api-key"
OPENAI_BASE_URL="https://openrouter.ai/api/v1"
```

### 4. Run semantic search

```bash
python main.py
```
