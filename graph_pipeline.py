import json
import re
from pathlib import Path
from typing import Any

import networkx as nx

DEFAULT_MD_PATH = Path("data/scraped_schemes.md")
DEFAULT_GRAPH_PATH = Path("data/schemes_graph.json")

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "into", "is", "it", "its", "of", "on", "or", "scheme",
    "schemes", "that", "the", "their", "them", "there", "these", "they",
    "this", "to", "was", "were", "what", "when", "where", "which", "who",
    "will", "with", "would", "you", "your",
}


def _normalize_label(text: str, max_len: int = 120) -> str:
    """Clean whitespace and truncate long labels for readable graph nodes."""
    cleaned = re.sub(r"\s+", " ", text).replace("\\|", "|").strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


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


def _is_markdown_separator(cells: list[str]) -> bool:
    """Return True for GFM alignment rows such as | --- | :---: |."""
    return bool(cells) and all(re.fullmatch(r":?-+:?", c.strip()) for c in cells)


def _split_markdown_row(line: str) -> list[str]:
    """Split a pipe-delimited Markdown table row while respecting escaped pipes."""
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return []
    inner = stripped[1:-1]
    parts = re.split(r"(?<!\\)\|", inner)
    return [re.sub(r"\s+", " ", p.replace("\\|", "|")).strip() for p in parts]


def load_schemes_markdown(md_path: Path = DEFAULT_MD_PATH) -> list[dict[str, Any]]:
    """Parse scraped_schemes.md into structured records keeping jurisdiction & table context."""
    path = Path(md_path)
    if not path.exists():
        raise FileNotFoundError(f"Markdown file not found: {path}")

    raw = path.read_text(encoding="utf-8")
    body = raw.split("\n---\n", 1)[1] if raw.startswith("---\n") and "\n---\n" in raw else raw

    jurisdiction = "Tamil Nadu"
    current_scheme = ""
    table_headers: list[str] = []
    records: list[dict[str, Any]] = []

    for line_no, line in enumerate(body.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue

        if stripped.startswith(("## Jurisdiction:", "### Jurisdiction:")):
            label = stripped.split(":", 1)[1].strip()
            jurisdiction = _detect_jurisdiction(label, label or "Unspecified")
            current_scheme = ""
            table_headers = []
            continue

        if stripped.startswith(("### ", "#### ")):
            heading = re.sub(r"^#{3,4}\s+", "", stripped).strip()
            jurisdiction = _detect_jurisdiction(heading, jurisdiction)
            if "jurisdiction" not in heading.lower():
                current_scheme = heading
            table_headers = []
            continue

        cells = _split_markdown_row(stripped)
        if cells:
            if _is_markdown_separator(cells):
                continue
            if not table_headers and len(cells) >= 2:
                table_headers = cells
                continue

            scheme_name = cells[0] or current_scheme or f"{jurisdiction} Paddy Scheme"
            detail_text = " | ".join(cells[1:]) if len(cells) > 1 else cells[0]
            officer = cells[2] if len(cells) >= 3 else ""

            # Preserve jurisdiction markers if a row explicitly names another state/central block.
            row_jurisdiction = _detect_jurisdiction(scheme_name, jurisdiction)

            records.append(
                {
                    "line_no": line_no,
                    "jurisdiction": row_jurisdiction,
                    "scheme": scheme_name,
                    "headers": table_headers,
                    "cells": cells,
                    "details": detail_text,
                    "officer": officer,
                    "raw_line": stripped,
                }
            )
            continue

        # Non-table text lines (bulleted sub-items or notes) attach to the active scheme.
        jurisdiction = _detect_jurisdiction(stripped, jurisdiction)
        if current_scheme or re.match(r"^[-*]\s+|\d+\.\s+", stripped):
            records.append(
                {
                    "line_no": line_no,
                    "jurisdiction": jurisdiction,
                    "scheme": current_scheme or f"{jurisdiction} Paddy Schemes",
                    "headers": [],
                    "cells": [stripped],
                    "details": stripped,
                    "officer": "",
                    "raw_line": stripped,
                }
            )

    return records


def extract_graph_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize parsed Markdown rows into citation-ready graph triples."""
    triples: list[dict[str, Any]] = []
    for idx, rec in enumerate(records, start=1):
        citation_id = f"G{idx}"
        jurisdiction = rec["jurisdiction"]
        scheme_label = _normalize_label(rec["scheme"], max_len=140)
        details = rec["details"].strip()
        officer = _normalize_label(rec["officer"], max_len=140) if rec["officer"] else ""

        benefit_match = re.search(
            r"(\d+(?:\.\d+)?\s*%|Rs\.?\s*[\d,]+(?:\.\d+)?|subsidy|assistance|grant|kit|seed)",
            details,
            re.IGNORECASE,
        )
        benefit_label = (
            _normalize_label(f"{scheme_label} — {details}", max_len=140)
            if benefit_match and details
            else ""
        )

        triples.append(
            {
                "citation_id": citation_id,
                "line_no": rec["line_no"],
                "jurisdiction": jurisdiction,
                "scheme": scheme_label,
                "benefit": benefit_label,
                "officer": officer,
                "evidence": rec["raw_line"],
            }
        )
    return triples


def build_schemes_graph(triples: list[dict[str, Any]]) -> nx.DiGraph:
    """Build a directed NetworkX knowledge graph with [G#] provenance on edges."""
    graph = nx.DiGraph()

    for triple in triples:
        cid = triple["citation_id"]
        jur = triple["jurisdiction"]
        scheme = triple["scheme"]
        benefit = triple["benefit"]
        officer = triple["officer"]
        evidence = triple["evidence"]

        jur_node = f"jurisdiction::{jur.lower()}"
        scheme_node = f"scheme::{jur.lower()}::{scheme.lower()}"

        graph.add_node(jur_node, label=jur, node_type="jurisdiction", jurisdiction=jur)
        graph.add_node(
            scheme_node,
            label=scheme,
            node_type="scheme",
            jurisdiction=jur,
            evidence=evidence,
        )
        graph.add_edge(
            jur_node,
            scheme_node,
            relation="OFFERS_SCHEME",
            citation_id=cid,
            jurisdiction=jur,
            evidence=evidence,
        )

        if benefit:
            benefit_node = f"benefit::{jur.lower()}::{benefit.lower()}"
            graph.add_node(
                benefit_node,
                label=benefit,
                node_type="benefit",
                jurisdiction=jur,
                evidence=evidence,
            )
            graph.add_edge(
                scheme_node,
                benefit_node,
                relation="PROVIDES_BENEFIT",
                citation_id=cid,
                jurisdiction=jur,
                evidence=evidence,
            )

        if officer:
            officer_node = f"officer::{officer.lower()}"
            graph.add_node(
                officer_node,
                label=officer,
                node_type="officer",
                jurisdiction=jur,
                evidence=evidence,
            )
            graph.add_edge(
                scheme_node,
                officer_node,
                relation="ADMINISTERED_BY",
                citation_id=cid,
                jurisdiction=jur,
                evidence=evidence,
            )

    return graph


def save_graph(graph: nx.DiGraph, out_path: Path = DEFAULT_GRAPH_PATH) -> Path:
    """Persist the NetworkX graph as node-link JSON (safe, human-inspectable)."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = nx.node_link_data(graph)  # type: ignore[arg-type]
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def load_graph(in_path: Path = DEFAULT_GRAPH_PATH) -> nx.DiGraph:
    """Load a persisted NetworkX DiGraph from node-link JSON."""
    path = Path(in_path)
    if not path.exists():
        raise FileNotFoundError(f"Graph JSON not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    graph = nx.node_link_graph(payload, directed=True)  # type: ignore[arg-type]
    return nx.DiGraph(graph)


def build_graph_pipeline(
    md_path: Path = DEFAULT_MD_PATH,
    out_path: Path = DEFAULT_GRAPH_PATH,
) -> tuple[nx.DiGraph, list[dict[str, Any]]]:
    """Run Markdown parse -> triple extraction -> DiGraph build -> JSON save."""
    records = load_schemes_markdown(md_path)
    triples = extract_graph_records(records)
    graph = build_schemes_graph(triples)
    save_graph(graph, out_path=out_path)
    return graph, triples


def _extract_query_terms(question: str) -> list[str]:
    """Tokenize a question into lowercase keywords excluding stop words."""
    tokens = re.findall(r"[a-z0-9]{2,}", question.lower())
    return [tok for tok in tokens if tok not in STOP_WORDS]


def query_graph(
    graph: nx.DiGraph,
    question: str,
    jurisdiction: str = "All",
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Retrieve matching edges and 1-hop context with [G#] citations."""
    terms = _extract_query_terms(question)
    hits: list[dict[str, Any]] = []

    for src, dst, data in graph.edges(data=True):
        jur = data.get("jurisdiction", graph.nodes[src].get("jurisdiction", "Unspecified"))
        if jurisdiction != "All" and jur.lower() != jurisdiction.lower():
            continue

        src_label = graph.nodes[src].get("label", str(src))
        dst_label = graph.nodes[dst].get("label", str(dst))
        relation = data.get("relation", "RELATED_TO")
        evidence = data.get("evidence", "")
        haystack = f"{jur} {src_label} {relation} {dst_label} {evidence}".lower()

        matched_terms = [t for t in terms if re.search(rf"\b{re.escape(t)}\b", haystack)]
        score = len(matched_terms) / len(terms) if terms else 0.0
        if terms and not matched_terms:
            continue

        hits.append(
            {
                "citation_id": data.get("citation_id", ""),
                "jurisdiction": jur,
                "source": src_label,
                "relation": relation,
                "target": dst_label,
                "matched_terms": matched_terms,
                "score": round(score, 4),
                "evidence": evidence,
            }
        )

    hits.sort(key=lambda row: (row["score"], len(row["matched_terms"])), reverse=True)
    return hits[:top_k]


if __name__ == "__main__":
    kg, extracted = build_graph_pipeline()
    print(
        f"Built graph with {kg.number_of_nodes()} nodes and "
        f"{kg.number_of_edges()} edges -> {DEFAULT_GRAPH_PATH.resolve()}"
    )
    sample_hits = query_graph(kg, "paddy seed subsidy eligibility officer", top_k=5)
    for hit in sample_hits:
        print(
            f"[{hit['citation_id']}] ({hit['jurisdiction']}) "
            f"{hit['source']} --{hit['relation']}--> {hit['target']} (score={hit['score']})"
        )