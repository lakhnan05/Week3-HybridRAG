# TNAU Paddy Schemes - Hybrid RAG

An interactive Streamlit application for asking grounded questions about TNAU paddy schemes. It combines:

- **FAISS vector retrieval** for semantic similarity over scraped Markdown.
- **NetworkX graph retrieval** over scheme, jurisdiction, benefit, and officer relationships.
- **OpenAI generation** for answers grounded in retrieved `[V#]` vector and `[G#]` graph citations.

The app supports vector-only, graph-only, and hybrid retrieval, plus jurisdiction filtering and collapsible source evidence.

## Features

- Chat-style question answering with conversation history.
- Jurisdiction filters for All, Tamil Nadu, Kerala, Karnataka, and Central Schemes.
- Configurable FAISS chunk size, overlap, and top-k retrieval.
- Optional source evidence display for `[V#]` and `[G#]` citations.
- In-app scraping and rebuilding of the Markdown, FAISS index, and graph.
- Persisted FAISS and NetworkX artifacts for faster startup.

## Project structure

```text
app.py                  # Streamlit application
query.py                # Retrieval and grounded answer generation
vector_pipeline.py      # Markdown chunking and FAISS vector pipeline
graph_pipeline.py       # Markdown-to-knowledge-graph pipeline
scraper.py              # TNAU webpage scraper
data/
  scraped_schemes.md    # Scraped scheme content
  schemes_graph.json    # Persisted NetworkX graph
faiss_index_openai/     # Persisted FAISS index (or data/faiss_index_openai/)
requirements.txt
```

## Prerequisites

- Python 3.10 or newer
- An OpenAI API key
- Internet access for scraping, embeddings, and answer generation

## Installation

From the repository root:

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create a `.env` file in the repository root:

```dotenv
OPENAI_API_KEY=your_openai_api_key
```

Do not commit `.env` or API keys.

## Run the application

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit. The app loads the existing scraped Markdown, FAISS index, and graph when available.

## Build or refresh the data

The application provides **Scrape & Build Both** controls for rebuilding all artifacts from the configured source URL. The pipeline:

1. Scrapes TNAU paddy scheme content into `data/scraped_schemes.md`.
2. Splits the Markdown into jurisdiction-tagged chunks.
3. Creates OpenAI embeddings and saves a FAISS index.
4. Builds a NetworkX graph and saves it as `data/schemes_graph.json`.

The default source is:

```text
https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html
```

You can also run the pipeline modules directly:

```powershell
python scraper.py
python vector_pipeline.py
python graph_pipeline.py
```

Direct pipeline execution creates or refreshes artifacts using the paths configured in each module.

## Retrieval behavior

- **Vector (FAISS):** retrieves semantically relevant Markdown chunks using OpenAI embeddings.
- **Graph (NetworkX):** retrieves matching graph edges and one-hop context.
- **Hybrid:** combines vector and graph evidence before answer generation.
- **Jurisdiction:** limits retrieval to the selected jurisdiction; All allows cross-jurisdiction search.
- **Citations:** answers preserve source IDs such as `[V1]` and `[G1]` for traceability.

If `OPENAI_API_KEY` is missing, the app reports the configuration issue and does not generate an answer.

## Notes

- The FAISS index contains embeddings and must be rebuilt if the source Markdown or chunk settings change.
- The app accepts an existing index in either `data/faiss_index_openai` or `faiss_index_openai`.
- The source website structure or availability may affect scraping and rebuilding.
