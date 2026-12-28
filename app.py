import os
import re
from pathlib import Path
from typing import Any

import networkx as nx
import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores.faiss import FAISS
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

import graph_pipeline
import scraper
import vector_pipeline

load_dotenv()

DEFAULT_MD_PATH = Path("data/scraped_schemes.md")
DEFAULT_GRAPH_PATH = Path("data/schemes_graph.json")
FAISS_CANDIDATES = [Path("data/faiss_index_openai"), Path("faiss_index_openai")]
JURISDICTIONS = ["All", "Tamil Nadu", "Kerala", "Karnataka", "Central Schemes"]


def _resolve_faiss_dir() -> Path:
    """Return the existing FAISS index directory, defaulting to data/faiss_index_openai."""
    for candidate in FAISS_CANDIDATES:
        if candidate.exists():
            return candidate
    return FAISS_CANDIDATES[0]


def _init_session_state() -> None:
    """Initialize Streamlit session state keys once."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "status_message" not in st.session_state:
        st.session_state.status_message = ""


def _infer_jurisdiction(text: str) -> str:
    """Fallback jurisdiction detector for untagged or legacy chunks."""
    match = re.search(r"\[Jurisdiction:\s*([^\]]+)\]", text, re.IGNORECASE)
    if match:
        return match.group(1).strip()

    lower = text.lower()
    if "kerala" in lower and "tamil nadu" not in lower:
        return "Kerala"
    if "karnataka" in lower and "tamil nadu" not in lower:
        return "Karnataka"
    if "central" in lower:
        return "Central Schemes"
    return "Tamil Nadu"


def _detect_question_jurisdiction(question: str, selected_jurisdiction: str) -> str:
    """Prefer the sidebar selection; infer a jurisdiction from the prompt if set to All."""
    if selected_jurisdiction != "All":
        return selected_jurisdiction
    q_lower = question.lower()
    for name in ("Kerala", "Karnataka", "Central Schemes", "Tamil Nadu"):
        if name.lower() in q_lower:
            return name
    return "All"


def _is_enumeration_query(question: str) -> bool:
    """Detect prompts asking to list or enumerate all schemes/plans."""
    q_lower = question.lower()
    patterns = [
        r"\blist\b",
        r"\ball\s+(schemes|plans|programs|programmes)\b",
        r"\bevery\s+(scheme|plan|program|programme)\b",
        r"\bhow many\s+(schemes|plans|programs|programmes)\b",
    ]
    return any(re.search(pat, q_lower) for pat in patterns)


def _load_artifacts(
    faiss_dir: Path,
    graph_path: Path,
) -> tuple[FAISS | None, nx.DiGraph | None, str | None]:
    """Load persisted FAISS store and NetworkX graph if present."""
    vectorstore: FAISS | None = None
    graph: nx.DiGraph | None = None
    errors: list[str] = []

    if faiss_dir.exists():
        try:
            embeddings = vector_pipeline.get_embeddings()
            vectorstore = vector_pipeline.load_vector_store(embeddings, persist_dir=faiss_dir)
        except Exception as exc:
            errors.append(f"FAISS load error: {exc}")

    if graph_path.exists():
        try:
            graph = graph_pipeline.load_graph(graph_path)
        except Exception as exc:
            errors.append(f"Graph load error: {exc}")

    return vectorstore, graph, " | ".join(errors) if errors else None


def _rebuild_all_artifacts(
    url: str,
    md_path: Path,
    faiss_dir: Path,
    graph_path: Path,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[FAISS, nx.DiGraph]:
    """Scrape HTML -> Markdown, build OpenAI FAISS index, and build NetworkX graph."""
    scraper.scrape_tnau_schemes(url=url, output_path=md_path)

    docs = vector_pipeline.load_data(md_path)
    chunks = vector_pipeline.split_text(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    embeddings = vector_pipeline.get_embeddings()
    vectorstore = vector_pipeline.create_vector_store(chunks, embeddings, persist_dir=faiss_dir)

    graph, _ = graph_pipeline.build_graph_pipeline(md_path=md_path, out_path=graph_path)
    return vectorstore, graph


def _collect_all_jurisdiction_chunks(
    vectorstore: FAISS,
    jurisdiction: str,
) -> list[dict[str, Any]]:
    """Scan all stored FAISS docstore chunks matching a jurisdiction for full listings."""
    docstore_dict = getattr(getattr(vectorstore, "docstore", None), "_dict", {})
    matches: list[dict[str, Any]] = []
    seen_texts: set[str] = set()

    for idx, doc in enumerate(docstore_dict.values(), start=1):
        if not isinstance(doc, Document):
            continue
        meta = doc.metadata or {}
        jur = meta.get("jurisdiction") or _infer_jurisdiction(doc.page_content)
        if jur.lower() != jurisdiction.lower():
            continue

        norm_key = re.sub(r"\s+", " ", doc.page_content).strip()
        if norm_key in seen_texts:
            continue
        seen_texts.add(norm_key)

        matches.append(
            {
                "citation_id": meta.get("chunk_id") or f"V{idx}",
                "jurisdiction": jur,
                "score": "ALL",
                "content": doc.page_content,
            }
        )

    return matches


def _retrieve_vector_hits(
    vectorstore: FAISS | None,
    question: str,
    jurisdiction: str,
    top_k: int,
) -> list[dict[str, Any]]:
    """Retrieve [V#] chunks; return all jurisdiction chunks for enumeration queries."""
    if vectorstore is None:
        return []

    effective_jur = _detect_question_jurisdiction(question, jurisdiction)
    if effective_jur != "All" and _is_enumeration_query(question):
        all_hits = _collect_all_jurisdiction_chunks(vectorstore, effective_jur)
        if all_hits:
            return all_hits

    fetch_k = max(top_k * 6, 30)
    try:
        mmr_docs = vectorstore.max_marginal_relevance_search(
            question,
            k=fetch_k,
            fetch_k=fetch_k * 2,
            lambda_mult=0.45,
        )
        filtered: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for idx, doc in enumerate(mmr_docs, start=1):
            meta = doc.metadata or {}
            jur = meta.get("jurisdiction") or _infer_jurisdiction(doc.page_content)
            if effective_jur != "All" and jur.lower() != effective_jur.lower():
                continue
            cid = meta.get("chunk_id") or f"V{idx}"
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            filtered.append(
                {
                    "citation_id": cid,
                    "jurisdiction": jur,
                    "score": "MMR",
                    "content": doc.page_content,
                }
            )
            if len(filtered) >= top_k:
                break
        if filtered:
            return filtered
    except Exception:
        pass

    raw_hits = vector_pipeline.similarity_search(
        vectorstore,
        question,
        k=top_k * 4 if effective_jur != "All" else top_k,
    )
    fallback: list[dict[str, Any]] = []
    for idx, hit in enumerate(raw_hits, start=1):
        meta = hit.get("metadata", {})
        jur = meta.get("jurisdiction") or _infer_jurisdiction(hit.get("content", ""))
        if effective_jur != "All" and jur.lower() != effective_jur.lower():
            continue
        fallback.append(
            {
                "citation_id": meta.get("chunk_id") or f"V{idx}",
                "jurisdiction": jur,
                "score": hit.get("score"),
                "content": hit.get("content", ""),
            }
        )
        if len(fallback) >= top_k:
            break
    return fallback


def _retrieve_graph_hits(
    graph: nx.DiGraph | None,
    question: str,
    jurisdiction: str,
    top_k: int,
) -> list[dict[str, Any]]:
    """Retrieve [G#] graph edges with provenance."""
    if graph is None:
        return []
    effective_jur = _detect_question_jurisdiction(question, jurisdiction)
    limit = 20 if (effective_jur != "All" and _is_enumeration_query(question)) else top_k
    return graph_pipeline.query_graph(
        graph=graph,
        question=question,
        jurisdiction=effective_jur,
        top_k=limit,
    )


def _format_evidence_context(
    vector_hits: list[dict[str, Any]],
    graph_hits: list[dict[str, Any]],
) -> str:
    """Format retrieved items with exact [V#] and [G#] tags for grounded generation."""
    blocks: list[str] = []

    for hit in vector_hits:
        cid = hit["citation_id"]
        jur = hit["jurisdiction"]
        blocks.append(f"[{cid}] ({jur} | Vector)\n{hit['content']}")

    for hit in graph_hits:
        cid = hit["citation_id"] or "G?"
        jur = hit["jurisdiction"]
        triple = f"{hit['source']} --{hit['relation']}--> {hit['target']}"
        evidence = hit.get("evidence", "")
        blocks.append(f"[{cid}] ({jur} | Graph) {triple}\nEvidence: {evidence}")

    return "\n\n---\n\n".join(blocks)


def _generate_grounded_answer(
    question: str,
    mode_label: str,
    jurisdiction: str,
    vector_hits: list[dict[str, Any]],
    graph_hits: list[dict[str, Any]],
    model_name: str = "gpt-4o-mini",
) -> str:
    """Generate a strictly grounded response using only retrieved [V#] and [G#] evidence."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "OPENAI_API_KEY is not set in `.env`. Inspect the retrieved `[V#]` and `[G#]` sources below."

    context = _format_evidence_context(vector_hits, graph_hits)
    if not context:
        return "No matching records were retrieved for this query and jurisdiction filter."

    llm = ChatOpenAI(model=model_name, temperature=0, api_key=api_key)
    system_prompt = (
    "You are a factual assistant for TNAU Paddy Schemes. "
    "Answer ONLY from the provided [V#] and [G#] evidence blocks. "
    "Treat [V#] and [G#] as a UNION—if a scheme appears in [V#] but not [G#] (or vice versa), "
    "you MUST still include it. Never drop or merge distinct schemes. "
    "Preserve exact citation IDs ([V#], [G#]); never renumber citations or flatten sub-items. "
    "If a detail is missing from the evidence, state that clearly."
    )
    user_prompt = (
        f"Retrieval Mode: {mode_label}\n"
        f"Jurisdiction Filter: {jurisdiction}\n"
        f"Question: {question}\n\n"
        f"Evidence:\n{context}"
    )

    response = llm.invoke([("system", system_prompt), ("human", user_prompt)])
    return str(response.content)


def _render_sources(
    vector_hits: list[dict[str, Any]],
    graph_hits: list[dict[str, Any]],
) -> None:
    """Render collapsible source cards for [V#] and [G#] items."""
    if vector_hits:
        with st.expander(f"Vector Sources ({len(vector_hits)})", expanded=False):
            for hit in vector_hits:
                st.markdown(
                    f"**[{hit['citation_id']}]** · {hit['jurisdiction']} · score: `{hit['score']}`"
                )
                st.code(hit["content"], language="markdown")

    if graph_hits:
        with st.expander(f"Graph Sources ({len(graph_hits)})", expanded=False):
            for hit in graph_hits:
                st.markdown(
                    f"**[{hit['citation_id']}]** · {hit['jurisdiction']} · "
                    f"`{hit['source']}` —*{hit['relation']}*→ `{hit['target']}` (score: `{hit['score']}`)"
                )
                if hit.get("evidence"):
                    st.caption(hit["evidence"])


def main() -> None:
    """Entry point for the Streamlit Hybrid RAG app."""
    st.set_page_config(page_title="TNAU Paddy Schemes Hybrid RAG", layout="wide")
    _init_session_state()

    st.title("TNAU Paddy Schemes — Hybrid RAG")
    st.caption("Standalone-function FAISS (`[V#]`) + NetworkX (`[G#]`) grounded QA")

    faiss_dir_default = _resolve_faiss_dir()

    with st.sidebar:
        st.header("Data & Pipeline")
        source_url = st.text_input("Source URL", value=scraper.DEFAULT_URL)
        md_path = Path(st.text_input("Markdown Path", value=str(DEFAULT_MD_PATH)))
        faiss_dir = Path(st.text_input("FAISS Index Dir", value=str(faiss_dir_default)))
        graph_path = Path(st.text_input("Graph JSON Path", value=str(DEFAULT_GRAPH_PATH)))

        chunk_size = st.slider("Chunk Size", min_value=400, max_value=1600, value=800, step=100)
        chunk_overlap = st.slider("Chunk Overlap", min_value=0, max_value=400, value=100, step=25)
        top_k = st.slider("Top-K per Retriever", min_value=1, max_value=10, value=5)

        if st.button("Scrape & Build Both", type="primary", use_container_width=True):
            with st.spinner("Scraping Markdown, building FAISS index, and building NetworkX graph..."):
                try:
                    _rebuild_all_artifacts(
                        url=source_url,
                        md_path=md_path,
                        faiss_dir=faiss_dir,
                        graph_path=graph_path,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                    st.session_state.status_message = "Rebuilt Markdown, FAISS index, and NetworkX graph."
                except Exception as exc:
                    st.session_state.status_message = f"Rebuild failed: {exc}"

        st.divider()
        st.header("Retrieval Controls")
        use_vector = st.toggle("Vector (FAISS · [V#])", value=True)
        use_graph = st.toggle("Graph (NetworkX · [G#])", value=True)
        jurisdiction = st.selectbox("Jurisdiction", options=JURISDICTIONS, index=0)
        show_sources = st.toggle("Show Sources", value=True)
        model_name = st.text_input("Chat Model", value="gpt-4o-mini")

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []

    if st.session_state.status_message:
        st.info(st.session_state.status_message)

    vectorstore, graph, load_err = _load_artifacts(faiss_dir=faiss_dir, graph_path=graph_path)
    if load_err:
        st.warning(load_err)

    col1, col2, col3 = st.columns(3)
    col1.metric("Markdown Ready", "Yes" if md_path.exists() else "No")
    col2.metric("FAISS Ready", "Yes" if vectorstore is not None else "No")
    col3.metric(
        "Graph Nodes / Edges",
        f"{graph.number_of_nodes()} / {graph.number_of_edges()}" if graph is not None else "0 / 0",
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("show_sources"):
                _render_sources(msg.get("vector_hits", []), msg.get("graph_hits", []))

    question = st.chat_input("Ask about paddy schemes, subsidies, eligibility, or officers...")
    if not question:
        return

    if not use_vector and not use_graph:
        st.error("Enable at least one retriever (Vector or Graph) in the sidebar.")
        return

    mode_label = (
        "Hybrid (Vector + Graph)"
        if (use_vector and use_graph)
        else ("Vector Only" if use_vector else "Graph Only")
    )

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    vector_hits = _retrieve_vector_hits(vectorstore, question, jurisdiction, top_k) if use_vector else []
    graph_hits = _retrieve_graph_hits(graph, question, jurisdiction, top_k) if use_graph else []

    with st.chat_message("assistant"):
        with st.spinner(f"Retrieving via {mode_label}..."):
            answer = _generate_grounded_answer(
                question=question,
                mode_label=mode_label,
                jurisdiction=jurisdiction,
                vector_hits=vector_hits,
                graph_hits=graph_hits,
                model_name=model_name,
            )
        st.markdown(answer)
        if show_sources:
            _render_sources(vector_hits, graph_hits)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "vector_hits": vector_hits,
            "graph_hits": graph_hits,
            "show_sources": show_sources,
        }
    )


if __name__ == "__main__":
    main()