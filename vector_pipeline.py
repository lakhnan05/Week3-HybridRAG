import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_community.vectorstores.faiss import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DEFAULT_MD_PATH = Path("data/scraped_schemes.md")
DEFAULT_FAISS_DIR = Path("data/faiss_index_openai")
EMBEDDING_MODEL = "text-embedding-3-small"


def _detect_jurisdiction(text: str, current: str) -> str:
    """Detect jurisdiction boundaries across Tamil Nadu, Kerala, Karnataka, and Central Schemes."""
    lower = re.sub(r"\s+", " ", text).strip().lower()
    if not lower:
        return current
    if "kerala" in lower and "tamil nadu" not in lower:
        return "Kerala"
    if "karnataka" in lower and "tamil nadu" not in lower:
        return "Karnataka"
    if "central" in lower:
        return "Central Schemes"
    if "tamil nadu" in lower or "state level" in lower:
        return "Tamil Nadu"
    return current


def load_data(md_path: Path = DEFAULT_MD_PATH) -> list[Document]:
    """Stage 1: Load Markdown content into a LangChain Document."""
    path = Path(md_path)
    if not path.exists():
        raise FileNotFoundError(f"Markdown file not found: {path}")

    text = path.read_text(encoding="utf-8").strip()
    return [
        Document(
            page_content=text,
            metadata={"source_file": str(path)},
        )
    ]


def split_text(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Stage 2: Split documents into overlapping chunks with jurisdiction metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n| ", "\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(documents)

    current_jurisdiction = "Tamil Nadu"
    for i, chunk in enumerate(chunks, start=1):
        current_jurisdiction = _detect_jurisdiction(chunk.page_content, current_jurisdiction)
        chunk.metadata["chunk_id"] = f"V{i}"
        chunk.metadata["jurisdiction"] = current_jurisdiction

    return chunks


def get_embeddings(model_name: str = EMBEDDING_MODEL) -> OpenAIEmbeddings:
    """Stage 3: Create the OpenAI embeddings model."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is missing in .env")
    return OpenAIEmbeddings(model=model_name, api_key=api_key)


def create_vector_store(
    chunks: list[Document],
    embeddings: OpenAIEmbeddings,
    persist_dir: Path = DEFAULT_FAISS_DIR,
) -> FAISS:
    """Stage 4: Build a FAISS vector store from chunks and save locally."""
    ids = [doc.metadata["chunk_id"] for doc in chunks]
    vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings, ids=ids)
    target = Path(persist_dir)
    target.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(target))
    return vectorstore


def load_vector_store(
    embeddings: OpenAIEmbeddings,
    persist_dir: Path = DEFAULT_FAISS_DIR,
) -> FAISS:
    """Stage 5: Load a previously saved local FAISS vector store."""
    return FAISS.load_local(
        str(persist_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def similarity_search(
    vectorstore: FAISS,
    query: str,
    k: int = 5,
    jurisdiction: str | None = None,
) -> list[dict[str, Any]]:
    """Stage 6: Run similarity search with L2 scores and optional jurisdiction filtering."""
    fetch_k = k * 4 if jurisdiction and jurisdiction != "All" else k
    results = vectorstore.similarity_search_with_score(query, k=fetch_k)

    matches: list[dict[str, Any]] = []
    for doc, score in results:
        jur = doc.metadata.get("jurisdiction", "Unspecified")
        if jurisdiction and jurisdiction != "All" and jur.lower() != jurisdiction.lower():
            continue
        matches.append(
            {
                "chunk_id": doc.metadata.get("chunk_id", ""),
                "jurisdiction": jur,
                "score": round(float(score), 4),
                "content": doc.page_content,
                "metadata": doc.metadata,
            }
        )
        if len(matches) >= k:
            break
    return matches


if __name__ == "__main__":
    # 1. Load
    docs = load_data()
    # 2. Split (with jurisdiction metadata)
    chunks = split_text(docs, chunk_size=1000, chunk_overlap=150)
    # 3. Embeddings
    embeddings = get_embeddings()
    # 4. Vector Store
    store = create_vector_store(chunks, embeddings)
    print(f"Saved {len(chunks)} chunks to {DEFAULT_FAISS_DIR.resolve()}")

    # 5. Similarity Search
    hits = similarity_search(store, "paddy seed subsidy eligibility", k=3)
    for hit in hits:
        print(f"[{hit['chunk_id']}] ({hit['jurisdiction']}) score={hit['score']}")
        print(hit["content"][:200].replace("\n", " "))
        print("-" * 60)