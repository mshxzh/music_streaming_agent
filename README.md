# Streaming Music Agent

**Music Agent** is a multi-agent music intelligence system built with **LangGraph**. It answers complex questions about your music listening history and song lyrics by combining **SQL analytics**, **semantic search**, **web research**, and **visualization** in a single workflow.

It’s designed to handle both simple questions (“How much did I listen in 2024?”) and multi-step queries (“Who are my least-played artists and what are they known for?”).

---

## What It Does

Music Agent routes each question to the right specialist agent and then combines the results into a clear final answer.

You can:

* Analyze your listening history
* Search song lyrics by meaning or emotion
* Research artists and genres online
* Generate charts and summaries
* Combine all of the above in one query

---

## Agent Overview

```mermaid
flowchart TD
    U[User Query] --> P[Planner Agent]

    P -->|SQL task| SQL[SQL Analytics Agent]
    P -->|Lyrics search| LYR[Lyrics RAG Agent]
    P -->|Artist / genre info| WEB[Web Research Agent]

    SQL --> D[(Music Database)]
    LYR --> V[(Lyrics Vector Store)]
    WEB --> W[(Web Sources)]

    SQL --> E[Executor]
    LYR --> E
    WEB --> E

    E -->|Structured data| CHART[Chart Generator]
    CHART --> SUM[Chart Summarizer]

    E --> SYN[Synthesizer]
    SUM --> SYN

    SYN --> A[Final Answer]
```

### SQL Analytics Agent

Analyzes your structured listening data.

**Can do**

* Natural-language → SQL queries
* Listening stats, rankings, trends
* Time-based analysis (daily / monthly / yearly)

**Examples**

* “How much did I listen to music in 2024?”
* “What were my top 10 tracks this year?”

---

### Lyrics RAG Agent

Searches song lyrics semantically (by meaning, not keywords).

**Can do**

* Find songs by theme or emotion
* Explain why a song matches the query

**Examples**

* “Songs about heartbreak”
* “What songs are hopeful?”

**Tech**

* `sentence-transformers/all-MiniLM-L6-v2`
* FAISS vector store (local, no API key)

---

### Web Research Agent

Fetches public information about artists, genres, and music history.

**Examples**

* “Who is this artist?”
* “What genre is this music?”

---

### Chart Generator

Creates visualizations from structured data.

**Examples**

* “Chart my daily listening in May 2022”
* “Show my top artists as a bar chart”

---

### Chart Summarizer

Explains charts in plain language and highlights trends.

---

### Synthesizer

Combines outputs from all agents into a single, coherent answer.

---

## Observability with TruLens

Music Agent includes built-in observability using **TruLens**.

You can evaluate:

* **Context relevance** – did we retrieve the right info?
* **Groundedness** – is the answer supported by data?
* **Answer relevance** – does it actually answer the question?

It also supports **OpenTelemetry tracing**, so you can inspect:

* Agent execution paths
* Latency and failures
* Multi-step reasoning behavior

A full setup example is available in
`notebooks/trulens_observability.ipynb`.

---

## Basic Usage

```python
from langchain_core.messages import HumanMessage
from music_agent.graph import create_music_agent_graph

graph = create_music_agent_graph()

query = "How much did I listen to music in 2024?"
state = {
    "messages": [HumanMessage(content=query)],
    "user_query": query,
    "enabled_agents": [
        "sql_analyst",
        "lyrics_rag",
        "web_researcher",
        "chart_generator",
        "chart_summarizer",
        "synthesizer",
    ],
}

result = graph.invoke(state)
print(result["final_answer"])
```

---

## Example Queries

**Analytics**

* “How much did I listen to music in 2024?”
* “Average daily listening time in May 2022”

**Lyrics**

* “Songs about love”
* “Sad songs”
* “Songs about purpose”

**Hybrid**

* “Who are my least-played artists and who are they?”
* “Find heartbreak songs by my top artists”

**Charts**

* “Chart daily listening in May 2022”
* “Show monthly listening volume”

---

## Project Structure

```
simple_agent/
├── src/music_agent/
│   ├── graph.py
│   ├── state.py
│   ├── prompts.py
│   └── tools/
├── scripts/embed_lyrics.py
├── notebooks/
├── data/
│   ├── music.db
│   └── vectorstores/
└── README.md
```

---

## Database Tables

The system expects:

* `spotify_listening_history`
* `tracks`
* `albums`
* `lyrics`

---

## License

MIT

