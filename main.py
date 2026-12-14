import os
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# Load a local .env for testing. The assessment runtime can inject the key directly.
load_dotenv()

# Provider is selected automatically:
# - OPENROUTER_API_KEY -> OpenRouter
# - OPENAI_API_KEY -> OpenAI
# If both are present locally, OPENROUTER_API_KEY takes priority.
OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY")
OPENAI_KEY = os.getenv("OPENAI_API_KEY")

if OPENROUTER_KEY:
    API_KEY = OPENROUTER_KEY
    BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    # OpenRouter model IDs.
    EMBEDDING_MODELS = [
        "openai/text-embedding-3-large",
        "nvidia/nemotron-3-embed-1b:free",
        "nvidia/llama-nemotron-embed-vl-1b-v2:free",
        "liquid/lfm-2.5-embedding-350m:free",
    ]
    PROVIDER = "OpenRouter"
elif OPENAI_KEY:
    API_KEY = OPENAI_KEY
    BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    # Native OpenAI model ID; this avoids sending OpenRouter-specific IDs to OpenAI.
    EMBEDDING_MODELS = ["text-embedding-3-large"]
    PROVIDER = "OpenAI"
else:
    API_KEY = None
    BASE_URL = os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    EMBEDDING_MODELS = [
        "openai/text-embedding-3-large",
        "nvidia/nemotron-3-embed-1b:free",
        "nvidia/llama-nemotron-embed-vl-1b-v2:free",
        "liquid/lfm-2.5-embedding-350m:free",
    ]
    PROVIDER = "Unknown"

PROJECT_DIR = Path(__file__).resolve().parent
PDF_PATH = PROJECT_DIR / "AI_Research_Paper_10_Pages_Text_Only.pdf"


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def parse_trainer_pdf(pdf_path: Path) -> List[Dict[str, Any]]:
    """Convert ONLY the trainer-provided PDF into structured page documents."""
    reader = PdfReader(str(pdf_path))
    pages = [normalize(page.extract_text() or "") for page in reader.pages]
    full_text = "\n".join(pages)

    title_match = re.search(
        r"Artificial Intelligence:\s*Foundations,\s*Applications,\s*Challenges,\s*and Future Directions",
        full_text,
        re.I,
    )
    title = (
        title_match.group(0).replace("\n", " ").strip()
        if title_match else
        "Artificial Intelligence: Foundations, Applications, Challenges, and Future Directions"
    )

    abstract_match = re.search(
        r"Abstract\s*(.*?)\s*Keywords:",
        full_text,
        re.I | re.S,
    )
    abstract = normalize(abstract_match.group(1)) if abstract_match else ""

    keywords_match = re.search(
        r"Keywords:\s*(.*?)\s*1\.\s*Introduction",
        full_text,
        re.I | re.S,
    )
    keywords = normalize(keywords_match.group(1)) if keywords_match else ""

    # The supplied PDF metadata has a 2026 creation date. The paper text does
    # not provide a separate publication date, so no external year is invented.
    creation_date = str(reader.metadata.get("/CreationDate", ""))
    year_match = re.search(r"D:(\d{4})", creation_date)
    publication_year = int(year_match.group(1)) if year_match else 0

    documents = []
    for page_number, page_text in enumerate(pages, start=1):
        if not page_text:
            continue
        documents.append({
            "paper_id": "TRAINER_AI_001",
            "title": title,
            "abstract": abstract,
            "full_text": page_text,
            "keywords": keywords,
            "publication_year": publication_year,
            "source_file": pdf_path.name,
            "page_number": page_number,
        })
    return documents


def build_documents(records: List[Dict[str, Any]]) -> List[Document]:
    """Select the required structured fields for semantic embeddings."""
    docs = []
    for record in records:
        text = "\n".join([
            f"Title: {record.get('title', '')}",
            f"Abstract: {record.get('abstract', '')}",
            f"Keywords: {record.get('keywords', '')}",
            f"Content: {record.get('full_text', '')}",
        ])
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "paper_id": record["paper_id"],
                    "title": record["title"],
                    "publication_year": record.get("publication_year", 0),
                    "source_file": record["source_file"],
                    "page_number": record["page_number"],
                },
            )
        )
    return docs


def create_embeddings() -> Tuple[OpenAIEmbeddings, str]:
    """Create embeddings using the detected provider and fail over safely."""
    if not API_KEY:
        raise RuntimeError(
            "No API key found. For local testing put OPENROUTER_API_KEY or "
            "OPENAI_API_KEY in .env. In the assessment, use the injected "
            "environment variable."
        )

    print(f"API provider: {PROVIDER}")

    last_error = None
    for model_name in EMBEDDING_MODELS:
        try:
            embeddings = OpenAIEmbeddings(
                model=model_name,
                api_key=API_KEY,
                base_url=BASE_URL,
            )

            # Real request: confirms the selected model works before FAISS build.
            embeddings.embed_query("test embedding for academic research")

            print(f"Using embedding model: {model_name}")
            return embeddings, model_name

        except Exception as exc:
            last_error = exc
            print(f"Model failed: {model_name} -> {type(exc).__name__}: {exc}")

    raise RuntimeError(
        f"All available {PROVIDER} embedding model(s) failed. "
        "Check the injected/local API key, endpoint, model access, and network."
    ) from last_error


def build_vector_store(documents: List[Document], embeddings: OpenAIEmbeddings) -> FAISS:
    return FAISS.from_documents(documents, embeddings)


def search_academic_papers(
    vector_store: FAISS,
    query: str,
    top_k: int = 3,
    candidate_multiplier: int = 3,
) -> List[Document]:
    """Semantic candidate retrieval, then recency-first ordering, exact top-k."""
    if top_k <= 0:
        return []

    total = len(vector_store.index_to_docstore_id)
    fetch_k = min(total, max(top_k * candidate_multiplier, top_k))
    if fetch_k == 0:
        return []

    candidates = vector_store.similarity_search_with_relevance_scores(query, k=fetch_k)

    # Requirement: newest relevant documents first.
    # Semantic relevance remains the tie-breaker.
    ranked = sorted(
        candidates,
        key=lambda item: (
            item[0].metadata.get("publication_year", 0),
            item[1],
        ),
        reverse=True,
    )

    return ranked[:top_k]


def main() -> None:
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"Trainer PDF not found: {PDF_PATH}")

    records = parse_trainer_pdf(PDF_PATH)
    if not records:
        raise ValueError("No text could be extracted from the trainer-provided PDF.")

    print(f"Loaded {len(records)} structured documents from the trainer PDF.")
    documents = build_documents(records)
    embeddings, model_used = create_embeddings()
    vector_store = build_vector_store(documents, embeddings)

    query = input(
        "\nEnter an academic search query "
        "(press Enter for 'retrieval augmented generation and AI agents'): "
    ).strip() or "retrieval augmented generation and AI agents"

    raw_k = input("How many results? [3]: ").strip() or "3"
    top_k = max(1, min(int(raw_k), len(documents)))

    results = search_academic_papers(vector_store, query, top_k=top_k)

    assert len(results) == top_k, "Returned count does not match requested top_k."
    years = [doc.metadata.get("publication_year", 0) for doc, _score in results]
    assert years == sorted(years, reverse=True), "Results are not ordered by recency."

    print(f"\nModel used: {model_used}")
    print(f"Query: {query}")
    print(f"Requested results: {top_k}")
    print("=" * 70)
    print("SEARCH RESULTS")
    print("=" * 70)

    for rank, (doc, score) in enumerate(results, start=1):
        print(f"\nResult {rank}")
        print(f"Page: {doc.metadata['page_number']}")
        print(f"Publication Year: {doc.metadata['publication_year']}")
        print(f"Similarity Score: {score:.4f}")
        print(f"Source: {doc.metadata['source_file']}")
        print(f"Content: {doc.page_content[:300]}...")
        print("-" * 70)

    print("RAG academic search completed successfully.")


if __name__ == "__main__":
    main()