"""FastAPI application for Music Agent."""

import warnings
# Suppress pkg_resources deprecation warning from munch (TruLens dependency)
warnings.filterwarnings("ignore", message="pkg_resources is deprecated", category=UserWarning)
# Suppress multiprocessing semaphore leak warning from FAISS/sentence-transformers
warnings.filterwarnings("ignore", message=".*leaked semaphore.*", category=UserWarning)

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from music_agent.graph import create_music_agent_graph
import os

app = FastAPI(
    title="Music Agent API",
    description="Multi-agent music intelligence system for SQL analytics, lyrics RAG, and visualization",
    version="0.1.0"
)

# Initialize graph (reads from read-only SQLite + FAISS)
graph = create_music_agent_graph()


class QueryRequest(BaseModel):
    """Request model for query endpoint."""
    query: str


class QueryResponse(BaseModel):
    """Response model for query endpoint."""
    answer: str
    trace_id: str = None


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Execute a query using the music agent system.
    
    The agent will route the query to appropriate specialist agents:
    - SQL Analytics Agent: for structured data queries
    - Lyrics RAG Agent: for semantic search over lyrics
    - Web Research Agent: for artist/genre information
    - Chart Generator: for data visualization
    """
    try:
        state = {
            "messages": [HumanMessage(content=request.query)],
            "user_query": request.query,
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
        
        return QueryResponse(
            answer=result.get("final_answer", "No answer generated")
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    """Health check endpoint.
    
    Verifies:
    - Database connectivity (read-only SQLite)
    - Vector store availability (FAISS)
    """
    health_status = {
        "status": "healthy",
        "database": "unknown",
        "vectorstore": "unknown"
    }
    
    try:
        # Check database connectivity
        from music_agent.tools.database import get_sql_database
        db = get_sql_database()
        db.run("SELECT 1")
        health_status["database"] = "connected"
    except Exception as e:
        health_status["status"] = "unhealthy"
        health_status["database"] = f"error: {str(e)}"
    
    try:
        # Check vector store availability
        from music_agent.tools.lyrics import get_lyrics_vectorstore
        get_lyrics_vectorstore()
        health_status["vectorstore"] = "available"
    except Exception as e:
        health_status["status"] = "unhealthy"
        health_status["vectorstore"] = f"error: {str(e)}"
    
    status_code = 200 if health_status["status"] == "healthy" else 503
    return health_status


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Music Agent API",
        "version": "0.1.0",
        "status": "running",
        "endpoints": {
            "query": "/query",
            "health": "/health",
            "docs": "/docs"
        }
    }

