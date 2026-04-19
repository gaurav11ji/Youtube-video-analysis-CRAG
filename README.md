# YouCode 🎬

> **Ask anything about any YouTube video — powered by Corrective RAG (CRAG) + LangGraph + GPT-4o-mini**

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.3.7-green?logo=chainlink&logoColor=white)](https://langchain.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2.50-orange)](https://langchain-ai.github.io/langgraph/)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-412991?logo=openai&logoColor=white)](https://openai.com)
[![FAISS](https://img.shields.io/badge/FAISS-Vector%20Store-blue)](https://faiss.ai)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Research%20%2F%20Jupyter-lightgrey)](.)

---

## Table of Contents

- [Overview](#overview)
- [What is CRAG?](#what-is-crag)
- [CRAG Architecture](#crag-architecture)
- [Pipeline — 9 Steps](#pipeline--9-steps)
- [LangGraph Flow](#langgraph-flow)
- [Key Feature — Out-of-Scope Handling](#key-feature--out-of-scope-handling)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Tech Stack](#tech-stack)
- [Research Paper Reference](#research-paper-reference)
- [Future Roadmap](#future-roadmap)

---

## Overview

**YouCode** is a Retrieval-Augmented Generation (RAG) system built on top of the **Corrective RAG (CRAG)** research paper. It allows users to query any YouTube video by simply providing a video ID. The system fetches the transcript, indexes it into a FAISS vector store, and answers questions using a self-correcting LangGraph pipeline.

Unlike traditional RAG, CRAG introduces a **retrieval evaluator** that scores retrieved chunks and decides whether to use internal knowledge, web search, or both — making it far more accurate and honest about what it knows.

```
User provides YouTube Video ID
          ↓
  Transcript → Chunks → FAISS
          ↓
    User asks a question
          ↓
  CRAG Pipeline evaluates, corrects, and generates
          ↓
        Answer
```

---

## What is CRAG?

**Corrective RAG (CRAG)** is a research-backed improvement over standard RAG that adds a **Knowledge Correction** step between retrieval and generation.

Standard RAG blindly passes retrieved documents to the LLM — even if those documents are irrelevant. CRAG fixes this by:

| Step | Standard RAG | CRAG |
|------|-------------|------|
| Retrieval | ✅ Retrieve top-k chunks | ✅ Retrieve top-k chunks |
| Evaluation | ❌ No check | ✅ Score each chunk (0.0 → 1.0) |
| Correction | ❌ Always uses internal docs | ✅ Route based on verdict |
| Web Fallback | ❌ Not available | ✅ Tavily search if needed |
| Generation | LLM answers blindly | LLM answers from refined context |

### Three Verdicts

| Verdict | Condition | Action |
|---------|-----------|--------|
| ✅ **CORRECT** | At least one chunk scores `> 0.7` | Use internal video knowledge only |
| ⚠️ **AMBIGUOUS** | Scores between `0.3` and `0.7` | Combine internal + web search |
| ❌ **INCORRECT** | All chunks score `< 0.3` | Use web search only, return "I don't know" if still unclear |

---

## CRAG Architecture

The following diagram is directly from the original CRAG research paper. This project implements this exact architecture using LangGraph.

![CRAG Architecture from Research Paper](assets/crag_architecture.png)

**Three phases as shown in the paper:**

**1. Retrieval** — User query `x` retrieves documents `d₁`, `d₂` from FAISS vector store.

**2. Knowledge Correction** — A retrieval evaluator scores each document:
- **Correct** → Knowledge Refinement: documents decomposed into strips → filtered → recomposed into `k_in`
- **Ambiguous** → Both Knowledge Refinement + Knowledge Searching
- **Incorrect** → Knowledge Searching: query rewritten → web search → selected results `k_ex`

**3. Generation** — Final context (`k_in`, `k_ex`, or both) passed to generator (GPT-4o-mini) for the answer.

---

## Pipeline — 9 Steps

This project implements the full CRAG pipeline in 9 sequential steps:

```
┌─────────────────────────────────────────────────────────────────────┐
│                    YouCode Pipeline (9 Steps)                        │
├──────┬──────────────────────────────────────────────────────────────┤
│ Step │ Description                                                   │
├──────┼──────────────────────────────────────────────────────────────┤
│  1   │ 📺  YouTube Video ID — User provides the video ID            │
│  2   │ 📝  Transcript Fetch — youtube-transcript-api extracts text  │
│  3   │ 📄  Document Creation — Raw text wrapped in LangChain Doc    │
│  4   │ 🧩  Chunking — RecursiveTextSplitter (800 chars, 150 overlap)│
│  5   │ 🔢  Embedding — text-embedding-3-large (OpenAI)              │
│  6   │ 🗄️  Vector Store — FAISS indexes all chunk embeddings        │
│  7   │ 🔍  Retriever — Similarity search, top-8 chunks per query    │
│  8   │ 🧠  CRAG — LangGraph evaluates, corrects, refines context    │
│  9   │ ✨  Output — GPT-4o-mini generates final grounded answer     │
└──────┴──────────────────────────────────────────────────────────────┘
```

### Step-by-Step Detail

**Step 1 — YouTube Video ID**
```python
VIDEO_ID = "QY6yHJC2DIE"   # Any YouTube video ID
```

**Step 2 — Transcript Fetch**
```python
ytt_api    = YouTubeTranscriptApi()
transcript = ytt_api.fetch(video_id=VIDEO_ID)
text       = " ".join([t.text for t in transcript])
```

**Step 3 — Document Creation**
```python
doc = Document(page_content=text)
```

**Step 4 — Chunking**
```python
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
chunks   = splitter.split_documents([doc])
```

**Step 5 — Embedding**
```python
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
```

**Step 6 — Vector Store (FAISS)**
```python
vector_store = FAISS.from_documents(chunks, embeddings)
```

**Step 7 — Retriever**
```python
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 8})
```

**Step 8 — CRAG (LangGraph)** — See [LangGraph Flow](#langgraph-flow) below.

**Step 9 — Output**
```python
print("VERDICT :", res["verdict"])
print("REASON  :", res["reason"])
print("WEB_QUERY:", res["web_query"])
print("OUTPUT  :", res["answer"])
```

---

## LangGraph Flow

The CRAG pipeline is implemented as a **LangGraph StateGraph** with conditional routing.

![LangGraph CRAG Flow](assets/crag_graph.png)

### Graph Nodes

| Node | Role |
|------|------|
| `retrieve` | Fetches top-8 similar chunks from FAISS |
| `eval_each_doc` | LLM scores each chunk (0.0–1.0), decides CORRECT / AMBIGUOUS / INCORRECT |
| `rewrite_query` | Rewrites user question into optimized web search keywords |
| `web_search` | Tavily API fetches up to 5 web results |
| `refine` | Sentence-level filter — keeps only relevant sentences from context |
| `generate` | GPT-4o-mini generates final answer from refined context |

### Routing Logic

```
START
  │
  ▼
retrieve  ──►  eval_each_doc
                    │
                    ├── CORRECT   ──────────────────────────► refine
                    │                                            │
                    └── INCORRECT / AMBIGUOUS ─► rewrite_query  │
                                                     │           │
                                                 web_search      │
                                                     │           │
                                                     └───────────►
                                                                  │
                                                               generate
                                                                  │
                                                                 END
```

### Thresholds

```python
UPPER_TH = 0.7   # Score above this → CORRECT  (video content is sufficient)
LOWER_TH = 0.3   # Score below this → INCORRECT (need web search)
                 # Between 0.3–0.7  → AMBIGUOUS  (use both)
```

---

## Key Feature — Out-of-Scope Handling

This is the **most important feature of CRAG** in this project.

When a user asks a question that is **outside the video's content**, standard RAG would hallucinate an answer. CRAG handles this correctly:

```
User Query: "Who invented the telephone?"
Video Topic: "Perplexity vs Google Search"

  → All retrieved chunks score < 0.3 (INCORRECT)
  → Web search triggered
  → If web context also not helpful → "I don't know."
```

This is what makes CRAG **trustworthy** — it knows when to say "I don't know" rather than making up an answer.

```python
# From answer_prompt in the pipeline:
"If the context is empty or insufficient, say: 'I don't know.'"
```

---

## Project Structure

```
YouCode/
│
├── Youtube_video_analysis.ipynb   ← Main Jupyter notebook (full pipeline)
├── assets/
│   ├── crag_architecture.png      ← CRAG research paper diagram
│   └── crag_graph.png             ← LangGraph implementation diagram
└── README.md
```

> **Current Status:** Research & prototype phase (Jupyter Notebook only).
> End-to-end web application with Flask + Docker + AWS EC2 is planned — see [Future Roadmap](#future-roadmap).

---

## Getting Started

### Prerequisites

- Python 3.11+
- Jupyter Notebook / JupyterLab
- OpenAI API Key
- Tavily API Key

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/youcode.git
cd youcode

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install langchain langchain-openai langchain-community langchain-core
pip install langchain-text-splitters langgraph faiss-cpu openai
pip install tavily-python youtube-transcript-api pydantic
```

### Configuration

Open `Youtube_video_analysis.ipynb` and set your API keys in Cell 2:

```python
os.environ["OPENAI_API_KEY"] = "your-openai-key-here"
os.environ["TAVILY_API_KEY"] = "your-tavily-key-here"
```

> ⚠️ **Security Note:** Never commit API keys to Git. Use environment variables or `.env` files in production.

### Run

```bash
# Start Jupyter
jupyter notebook Youtube_video_analysis.ipynb
```

1. Set your `VIDEO_ID` in Cell 2
2. Run all cells sequentially
3. In the last cell, change the question:
```python
res = app.invoke({ "question": "Your question here", ... })
```

### Example Output

```
VERDICT  : CORRECT
REASON   : At least one retrieved chunk scored > 0.7.
WEB_QUERY: (not used)

OUTPUT:
Perplexity AI is a search engine that uses large language models to provide
direct answers to queries, while Google Search relies on traditional web
indexing and ranking algorithms...
```

---

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **LLM** | GPT-4o-mini (OpenAI) | Answer generation, chunk evaluation, query rewriting |
| **Embeddings** | text-embedding-3-large (OpenAI) | Semantic vector representations |
| **Vector Store** | FAISS | Fast similarity search |
| **RAG Framework** | LangChain + LangGraph | Pipeline orchestration |
| **Web Search** | Tavily API | External knowledge fallback |
| **Transcript** | youtube-transcript-api | YouTube video text extraction |
| **Graph** | LangGraph StateGraph | Conditional CRAG routing |
| **Notebook** | Jupyter | Research & development |

---

## Research Paper Reference

This project is a direct implementation of:

> **"Corrective Retrieval Augmented Generation"**
> Shi-Qi Yan, Jia-Chen Gu, Yun Zhu, Zhen-Hua Ling
> *arXiv:2401.15884* (2024)
> [https://arxiv.org/abs/2401.15884](https://arxiv.org/abs/2401.15884)

### Paper → Code Mapping

| Paper Concept | This Project |
|--------------|--------------|
| Retrieval Evaluator | `eval_each_doc_node` with `DocEvalScore` |
| Knowledge Refinement (k_in) | `refine` node — sentence decompose + filter |
| Knowledge Searching (k_ex) | `rewrite_query_node` + `web_search_node` |
| Correct / Ambiguous / Incorrect | `UPPER_TH=0.7`, `LOWER_TH=0.3` thresholds |
| Generator | GPT-4o-mini via `generate` node |
| Web Search | Tavily API (5 results) |

---

## Future Roadmap

This project is currently in the **research / Jupyter prototype** phase. The following will be added to make it a full end-to-end production application:

- [ ] **Flask REST API** — `/api/load_video`, `/api/query`, `/api/clear`
- [ ] **Web UI** — Landing page + Chat interface (Bootstrap + dark theme)
- [ ] **In-memory session** — Video stays loaded across multiple queries
- [ ] **Transcript caching** — Same video ID won't re-fetch from YouTube
- [ ] **Docker** — Containerized deployment
- [ ] **AWS EC2** — Cloud deployment with Nginx reverse proxy
- [ ] **Multiple video support** — Switch between loaded videos
- [ ] **Streaming responses** — Real-time token streaming in UI

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

<div align="center">

**Built with ❤️ using LangGraph + CRAG**

*"Knowing when to say I don't know — that's intelligence."*

</div>
# Youtube-video-analysis-CRAG
