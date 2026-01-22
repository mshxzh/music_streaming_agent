"""Lyrics RAG tools and vector store."""

from pathlib import Path
from typing import Annotated
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import torch

# Get project root (parent of src/)
_project_root = Path(__file__).parent.parent.parent.parent

# Uses sentence-transformers/all-MiniLM-L6-v2
_embeddings = None

def get_embeddings():
    """Get or create HuggingFace embeddings instance (lazy initialization).
    
    Uses all-MiniLM-L6-v2 which is:
    - Free and open source
    - Fast and lightweight (384 dimensions)
    - Good quality for semantic search
    - No API key required
    
    Automatically uses CUDA if available, otherwise CPU.
    """
    global _embeddings
    if _embeddings is None:
        # Use CUDA if available, otherwise CPU (MPS not used due to stability issues)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': device},
            encode_kwargs={'normalize_embeddings': True}  # Normalize for better similarity search
        )
    return _embeddings

# Load lyrics into vector store (cache it)
_lyrics_vectorstore = None
# Store vectorstore in project data directory
_lyrics_vectorstore_path = _project_root / "data" / "vectorstores" / "lyrics"


def get_lyrics_vectorstore():
    """Load lyrics vector store from disk.
    
    Assumes the vectorstore has already been created by scripts/embed_lyrics.py.
    """
    global _lyrics_vectorstore
    
    if _lyrics_vectorstore is not None:
        return _lyrics_vectorstore
    
    if not _lyrics_vectorstore_path.exists():
        raise FileNotFoundError(
            f"Lyrics vectorstore not found at {_lyrics_vectorstore_path}. "
            "Please run 'python scripts/embed_lyrics.py' to create it first."
        )
    
    # Load existing vectorstore
    _lyrics_vectorstore = FAISS.load_local(
        str(_lyrics_vectorstore_path),
        get_embeddings(),
        allow_dangerous_deserialization=True
    )
    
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

