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


def _render_hero_banner() -> None:
    """Render an agriculture-themed hero header with matching high-contrast text."""
    banner_url = (
        "https://images.unsplash.com/photo-1500382017468-9049fed747ef"
        "?auto=format&fit=crop&w=1800&q=80"
    )
    st.markdown(
        f"""
        <style>
            .tnau-hero {{
                position: relative;
                width: 100%;
                padding: 2.2rem 2.4rem;
                margin-bottom: 1.2rem;
                border-radius: 14px;
                overflow: hidden;
                background-image:
                    linear-gradient(
                        105deg,
                        rgba(16, 48, 28, 0.88) 0%,
                        rgba(29, 77, 41, 0.72) 55%,
                        rgba(18, 52, 26, 0.45) 100%
                    ),
                    url("{banner_url}");
                background-size: cover;
                background-position: center 60%;
                box-shadow: 0 6px 18px rgba(16, 48, 28, 0.18);
                border: 1px solid rgba(182, 219, 152, 0.35);
            }}
            .tnau-hero h1 {{
                margin: 0 0 0.35rem 0;
                padding: 0;
                color: #F6FBF2;
                font-size: 2.15rem;
                font-weight: 700;
                letter-spacing: -0.01em;
                text-shadow: 0 2px 6px rgba(0, 0, 0, 0.35);
            }}
            .tnau-hero p {{
                margin: 0;
                color: #DDF0CC;
                font-size: 0.98rem;
                font-weight: 400;
                text-shadow: 0 1px 4px rgba(0, 0, 0, 0.3);
            }}
            .tnau-hero code {{
                background: rgba(246, 251, 242, 0.16);
                color: #F9E79F;
                padding: 0.1rem 0.4rem;
                border-radius: 5px;
                font-size: 0.88rem;
            }}
        </style>
        <div class="tnau-hero">
            <h1>TNAU Paddy Schemes — Hybrid RAG</h1>
            <p>Standalone-function FAISS (<code>[V#]</code>) + NetworkX (<code>[G#]</code>) grounded QA</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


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
    """Prefer the selected jurisdiction; infer one from the prompt if set to All."""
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


@st.cache_resource(show_spinner=False)
def _load_cached_vectorstore(faiss_dir_str: str) -> FAISS | None:
    """Cache the FAISS store across reruns."""
    faiss_dir = Path(faiss_dir_str)
    if not faiss_dir.exists():
        return None
    embeddings = vector_pipeline.get_embeddings()
    return vector_pipeline.load_vector_store(embeddings, persist_dir=faiss_dir)


@st.cache_resource(show_spinner=False)
def _load_cached_graph(graph_path_str: str, mtime_ns: int) -> nx.DiGraph | None:
    """Cache the NetworkX graph keyed by file path and modification time."""
    _ = mtime_ns
    graph_path = Path(graph_path_str)
    if not graph_path.exists():
        return None
    return graph_pipeline.load_graph(graph_path)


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
            vectorstore = _load_cached_vectorstore(str(faiss_dir.resolve()))
        except Exception as exc:
            errors.append(f"FAISS load error: {exc}")

    if graph_path.exists():
        try:
            mtime_ns = graph_path.stat().st_mtime_ns
            graph = _load_cached_graph(str(graph_path.resolve()), mtime_ns)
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
    _load_cached_vectorstore.clear()
    _load_cached_graph.clear()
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
    """Place [G#] first and [V#] second so full vector text is freshest in context."""
    blocks: list[str] = []

    for hit in graph_hits:
        cid = hit["citation_id"] or "G?"
        jur = hit["jurisdiction"]
        triple = f"{hit['source']} --{hit['relation']}--> {hit['target']}"
        evidence = hit.get("evidence", "")
        blocks.append(f"[{cid}] ({jur} | Graph) {triple}\nEvidence: {evidence}")

    for hit in vector_hits:
        cid = hit["citation_id"]
        jur = hit["jurisdiction"]
        blocks.append(f"[{cid}] ({jur} | Vector)\n{hit['content']}")

    return "\n\n---\n\n".join(blocks)


def _generate_grounded_answer(
    question: str,
    mode_label: str,
    jurisdiction: str,
    vector_hits: list[dict[str, Any]],
    graph_hits: list[dict[str, Any]],
    model_name: str = "gpt-4o-mini",
) -> str:
    """Generate a strictly grounded response treating [V#] and [G#] as a UNION."""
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
        f"Jurisdiction Filter: {jurisdiction}\n\n"
        f"=== EVIDENCE START ===\n{context}\n=== EVIDENCE END ===\n\n"
        f"Question: {question}\n\n"
        "Scan EVERY [G#] and [V#] block from top to bottom and list EVERY distinct scheme/plan "
        "found in EITHER block without stopping early."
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
    _render_hero_banner()

    md_path = DEFAULT_MD_PATH
    faiss_dir = _resolve_faiss_dir()
    graph_path = DEFAULT_GRAPH_PATH

    vectorstore, graph, load_err = _load_artifacts(faiss_dir=faiss_dir, graph_path=graph_path)
    if load_err:
        st.warning(load_err)

    # 2-Column Layout: Left (Data & Pipeline + Retrieval Controls) | Right (Chat)
    left_col, chat_col = st.columns([0.75, 2.25], gap="medium")

    with left_col:
        with st.container(border=True):
            st.subheader("Data & Pipeline")
            source_url = st.text_input("Source URL", value=scraper.DEFAULT_URL)
            chunk_size = st.slider(
                "Chunk Size", min_value=400, max_value=1600, value=800, step=100
            )
            chunk_overlap = st.slider(
                "Chunk Overlap", min_value=0, max_value=400, value=100, step=25
            )
            top_k = st.slider("Top-K", min_value=1, max_value=10, value=5)
            if st.button("Scrape & Build Both", type="primary", use_container_width=True):
                with st.spinner(
                    "Scraping Markdown, building FAISS index, and building NetworkX graph..."
                ):
                    try:
                        _rebuild_all_artifacts(
                            url=source_url,
                            md_path=md_path,
                            faiss_dir=faiss_dir,
                            graph_path=graph_path,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                        )
                        st.session_state.status_message = (
                            "Rebuilt Markdown, FAISS index, and NetworkX graph."
                        )
                    except Exception as exc:
                        st.session_state.status_message = f"Rebuild failed: {exc}"

        if st.session_state.status_message:
            st.info(st.session_state.status_message)

        with st.container(border=True):
            st.subheader("Retrieval Controls")
            use_vector = st.toggle("Vector (FAISS · [V#])", value=True)
            use_graph = st.toggle("Graph (NetworkX · [G#])", value=True)
            show_sources = st.toggle("Show Sources", value=True)
            jurisdiction = st.selectbox("Jurisdiction", options=JURISDICTIONS, index=0)

    with chat_col:
        history_box = st.container(height=740, border=True)
        with history_box:
            if not st.session_state.messages:
                st.caption("Ask a question below to start the conversation.")
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    if msg["role"] == "assistant" and msg.get("show_sources"):
                        _render_sources(msg.get("vector_hits", []), msg.get("graph_hits", []))

        # Bottom of Column 2: Chat Input + Clear Chat button side-by-side
        input_col, clear_col = st.columns([5.0, 1.0], vertical_alignment="bottom")
        with input_col:
            question = st.chat_input("Ask about paddy schemes, subsidies, eligibility, or officers...")
        with clear_col:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

        if not question:
            return

        if not use_vector and not use_graph:
            st.error("Enable at least one retriever (Vector or Graph) in Retrieval Controls.")
            return

        mode_label = (
            "Hybrid (Vector + Graph)"
            if (use_vector and use_graph)
            else ("Vector Only" if use_vector else "Graph Only")
        )

        st.session_state.messages.append({"role": "user", "content": question})
        vector_hits = (
            _retrieve_vector_hits(vectorstore, question, jurisdiction, top_k) if use_vector else []
        )
        graph_hits = _retrieve_graph_hits(graph, question, jurisdiction, top_k) if use_graph else []

        with history_box:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner(f"Retrieving via {mode_label}..."):
                    answer = _generate_grounded_answer(
                        question=question,
                        mode_label=mode_label,
                        jurisdiction=jurisdiction,
                        vector_hits=vector_hits,
                        graph_hits=graph_hits,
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
        st.rerun()


if __name__ == "__main__":
    main()