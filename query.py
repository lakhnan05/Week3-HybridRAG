import os
import re
from typing import Any

import networkx as nx
from langchain_community.vectorstores.faiss import FAISS
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

import graph_pipeline
import vector_pipeline

JURISDICTIONS = ["All", "Tamil Nadu", "Kerala", "Karnataka", "Central Schemes"]


def infer_jurisdiction(text: str) -> str:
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


def detect_question_jurisdiction(question: str, selected_jurisdiction: str) -> str:
    """Prefer the selected jurisdiction; infer one from the prompt if set to All."""
    if selected_jurisdiction != "All":
        return selected_jurisdiction
    q_lower = question.lower()
    for name in ("Kerala", "Karnataka", "Central Schemes", "Tamil Nadu"):
        if name.lower() in q_lower:
            return name
    return "All"


def is_enumeration_query(question: str) -> bool:
    """Detect prompts asking to list or enumerate all schemes/plans."""
    q_lower = question.lower()
    patterns = [
        r"\blist\b",
        r"\ball\s+(schemes|plans|programs|programmes)\b",
        r"\bevery\s+(scheme|plan|program|programme)\b",
        r"\bhow many\s+(schemes|plans|programs|programmes)\b",
    ]
    return any(re.search(pat, q_lower) for pat in patterns)


def collect_all_jurisdiction_chunks(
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
        jur = meta.get("jurisdiction") or infer_jurisdiction(doc.page_content)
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


def retrieve_vector_hits(
    vectorstore: FAISS | None,
    question: str,
    jurisdiction: str,
    top_k: int,
) -> list[dict[str, Any]]:
    """Retrieve [V#] chunks; return all jurisdiction chunks for enumeration queries."""
    if vectorstore is None:
        return []

    effective_jur = detect_question_jurisdiction(question, jurisdiction)
    if effective_jur != "All" and is_enumeration_query(question):
        all_hits = collect_all_jurisdiction_chunks(vectorstore, effective_jur)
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
            jur = meta.get("jurisdiction") or infer_jurisdiction(doc.page_content)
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
        jur = meta.get("jurisdiction") or infer_jurisdiction(hit.get("content", ""))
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


def retrieve_graph_hits(
    graph: nx.DiGraph | None,
    question: str,
    jurisdiction: str,
    top_k: int,
) -> list[dict[str, Any]]:
    """Retrieve [G#] graph edges with provenance."""
    if graph is None:
        return []
    effective_jur = detect_question_jurisdiction(question, jurisdiction)
    limit = 20 if (effective_jur != "All" and is_enumeration_query(question)) else top_k
    return graph_pipeline.query_graph(
        graph=graph,
        question=question,
        jurisdiction=effective_jur,
        top_k=limit,
    )


def format_evidence_context(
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


def generate_grounded_answer(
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
        return (
            "OPENAI_API_KEY is not set in `.env`. "
            "Inspect the retrieved `[V#]` and `[G#]` sources below."
        )

    context = format_evidence_context(vector_hits, graph_hits)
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


def run_hybrid_query(
    question: str,
    jurisdiction: str,
    top_k: int,
    use_vector: bool,
    use_graph: bool,
    vectorstore: FAISS | None,
    graph: nx.DiGraph | None,
    model_name: str = "gpt-4o-mini",
) -> dict[str, Any]:
    """Execute retrieval + UNION grounded generation and return structured results."""
    mode_label = (
        "Hybrid (Vector + Graph)"
        if (use_vector and use_graph)
        else ("Vector Only" if use_vector else "Graph Only")
    )
    vector_hits = retrieve_vector_hits(vectorstore, question, jurisdiction, top_k) if use_vector else []
    graph_hits = retrieve_graph_hits(graph, question, jurisdiction, top_k) if use_graph else []
    answer = generate_grounded_answer(
        question=question,
        mode_label=mode_label,
        jurisdiction=jurisdiction,
        vector_hits=vector_hits,
        graph_hits=graph_hits,
        model_name=model_name,
    )
    return {
        "mode_label": mode_label,
        "answer": answer,
        "vector_hits": vector_hits,
        "graph_hits": graph_hits,
    }