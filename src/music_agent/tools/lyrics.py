"""Lyrics RAG tools and vector store."""

import sqlite3
from pathlib import Path
from typing import Annotated
from langchain_core.tools import tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from .database import DB_PATH
import os
from pathlib import Path

# Get project root (parent of src/)
_project_root = Path(__file__).parent.parent.parent.parent

# Lazy initialization of Gemini embeddings
# Uses GEMINI_API_KEY environment variable
_embeddings = None

def get_embeddings():
    """Get or create Gemini embeddings instance (lazy initialization)."""
    global _embeddings
    if _embeddings is None:
        _embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            task_type="RETRIEVAL_DOCUMENT"
        )
    return _embeddings

# Load lyrics into vector store (cache it)
_lyrics_vectorstore = None
# Store vectorstore in project data directory
_lyrics_vectorstore_path = _project_root / "data" / "vectorstores" / "lyrics"


def get_lyrics_vectorstore():
    """Load or create lyrics vector store."""
    global _lyrics_vectorstore
    
    if _lyrics_vectorstore is not None:
        return _lyrics_vectorstore
    
    # Ensure directory exists
    _lyrics_vectorstore_path.parent.mkdir(parents=True, exist_ok=True)
    
    if _lyrics_vectorstore_path.exists():
        # Load existing vectorstore
        _lyrics_vectorstore = FAISS.load_local(
            str(_lyrics_vectorstore_path),
            get_embeddings(),
            allow_dangerous_deserialization=True
        )
    else:
        # Create new vectorstore from database
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        # Fetch lyrics with track info
        cursor.execute("""
            SELECT l.spotify_track_id, l.lyrics, t.track_name, t.artist_name
            FROM lyrics l
            JOIN tracks t ON l.spotify_track_id = t.spotify_track_id
            WHERE l.lyrics IS NOT NULL AND l.lyrics != ''
        """)
        
        lyrics_data = cursor.fetchall()
        conn.close()
        
        # Create documents
        documents = []
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        
        for spotify_track_id, lyrics_text, track_name, artist_name in lyrics_data:
            # Split long lyrics into chunks
            chunks = text_splitter.split_text(lyrics_text)
            for i, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "spotify_track_id": spotify_track_id,
                        "track_name": track_name,
                        "artist_name": artist_name,
                        "chunk_index": i,
                    }
                )
                documents.append(doc)
        
        # Create vectorstore
        if documents:
            _lyrics_vectorstore = FAISS.from_documents(documents, get_embeddings())
            _lyrics_vectorstore.save_local(str(_lyrics_vectorstore_path))
        else:
            raise ValueError("No lyrics found in database")
    
    return _lyrics_vectorstore


@tool
def search_lyrics(
    query: Annotated[str, "Semantic search query for finding songs by lyrical content, themes, or emotions"]
) -> str:
    """Search song lyrics semantically to find tracks matching themes, emotions, or topics."""
    try:
        vectorstore = get_lyrics_vectorstore()
        results = vectorstore.similarity_search_with_score(query, k=10)
        
        output_parts = []
        seen_tracks = set()
        
        for doc, score in results:
            spotify_track_id = doc.metadata.get("spotify_track_id")
            if spotify_track_id in seen_tracks:
                continue
            seen_tracks.add(spotify_track_id)
            
            track_name = doc.metadata.get("track_name", "Unknown")
            artist_name = doc.metadata.get("artist_name", "Unknown")
            lyric_excerpt = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
            
            output_parts.append(
                f"Track: {track_name} by {artist_name}\n"
                f"Relevance Score: {score:.3f}\n"
                f"Lyric Excerpt: {lyric_excerpt}\n"
            )
            
            if len(seen_tracks) >= 5:  # Limit to top 5 unique tracks
                break
        
        if not output_parts:
            return "No matching songs found."
        
        return "\n---\n".join(output_parts)
    except Exception as e:
        return f"Error searching lyrics: {str(e)}"

