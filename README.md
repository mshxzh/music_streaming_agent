# Music Agent

A multi-agent music intelligence system built with **LangGraph** and **FastAPI**. It answers complex questions about your music listening history and song lyrics by combining SQL analytics, semantic search, web research, and visualization.

## Features

- **SQL Analytics** — Query your listening history with natural language
- **Lyrics RAG** — Semantic search over song lyrics by meaning or emotion
- **Web Research** — Fetch artist and genre information from the web
- **Chart Generation** — Visualize listening trends and statistics
- **Multi-agent Orchestration** — Combines results from all agents into coherent answers
- **TruLens Observability** — Built-in evaluation and tracing

---

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- Docker (for containerized deployment)
- API keys: `OPENAI_API_KEY`, `TAVILY_API_KEY`

### Local Development

```bash
# Clone and install
git clone https://github.com/yourusername/music-agent.git
cd music-agent
uv sync

# Set environment variables
cp .env.example .env
# Edit .env with your API keys

# Run the API
uv run uvicorn main:app --reload
```

### Docker Deployment

```bash
# Set API keys in environment or .env file
export OPENAI_API_KEY=your-key
export TAVILY_API_KEY=your-key

# Build and run
docker-compose build
docker-compose up -d

# Check health
curl http://localhost:8000/health
```

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/health` | GET | Health check (database + vectorstore) |
| `/query` | POST | Execute a query |
| `/docs` | GET | Interactive API documentation |

### Query Example

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How much did I listen to music in 2024?"}'
```

Response:
```json
{
  "answer": "You listened to 1,234 hours of music in 2024...",
  "trace_id": null
}
```

---

## Architecture

```mermaid
flowchart TD
    U[User Query] --> P[Planner Agent]

    P -->|SQL task| SQL[SQL Analytics Agent]
    P -->|Lyrics search| LYR[Lyrics RAG Agent]
    P -->|Artist/genre info| WEB[Web Research Agent]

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

### Agents

| Agent | Purpose | Data Source |
|-------|---------|-------------|
| **SQL Analytics** | Listening stats, rankings, trends | SQLite database |
| **Lyrics RAG** | Semantic search by theme/emotion | FAISS vector store |
| **Web Research** | Artist/genre information | Tavily web search |
| **Chart Generator** | Data visualizations | Matplotlib |
| **Chart Summarizer** | Explains charts in plain language | LLM |
| **Synthesizer** | Combines all outputs | LLM |

---

## Project Structure

```
music-agent/
├── main.py                    # FastAPI application
├── src/music_agent/
│   ├── graph.py               # LangGraph workflow
│   ├── state.py               # State definitions
│   ├── prompts.py             # Agent prompts
│   └── tools/
│       ├── database.py        # SQL database tools
│       ├── lyrics.py          # Lyrics RAG tools
│       └── charts.py          # Chart generation
├── data/
│   ├── music.db               # SQLite database
│   └── vectorstores/lyrics/   # FAISS index
├── notebooks/
│   └── trulens_observability.ipynb
├── scripts/
│   └── embed_lyrics.py        # Build lyrics embeddings
├── docker-compose.yml
├── Dockerfile
└── pyproject.toml
```

---

## Configuration

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENAI_API_KEY` | Yes | OpenAI API key |
| `TAVILY_API_KEY` | Yes | Tavily web search API key |
| `MUSIC_DB_PATH` | No | Path to SQLite database (default: `data/music.db`) |
| `DATABASE_URL` | No | PostgreSQL connection string (overrides SQLite) |
| `TRULENS_OTEL_TRACING` | No | Enable TruLens tracing (`1` to enable) |

### Database

The system expects these tables:

- `spotify_listening_history` — Play history with timestamps
- `tracks` — Track metadata
- `albums` — Album metadata
- `lyrics` — Song lyrics

---

## Example Queries

**Analytics**
- "How much did I listen to music in 2024?"
- "What were my top 10 tracks this year?"
- "Average daily listening time in May 2022"

**Lyrics Search**
- "Songs about heartbreak"
- "Find hopeful songs"
- "Songs about finding purpose"

**Hybrid Queries**
- "Who are my least-played artists and what are they known for?"
- "Find heartbreak songs by my top artists"

**Visualizations**
- "Chart my daily listening in May 2022"
- "Show monthly listening trends as a bar chart"

---

## Observability

Built-in TruLens integration for evaluating:

- **Context Relevance** — Did we retrieve the right information?
- **Groundedness** — Is the answer supported by data?
- **Answer Relevance** — Does it actually answer the question?

See `notebooks/trulens_observability.ipynb` for setup and examples.

---

## Development

```bash
# Install with dev dependencies
uv sync --extra dev

# Run tests
uv run pytest

# Format code
uv run black .
uv run ruff check --fix .

# Build lyrics embeddings
uv run python scripts/embed_lyrics.py
```

---

## License

MIT
