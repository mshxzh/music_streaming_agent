"""
Script to embed lyrics and create the vectorstore.

This script:
1. Loads lyrics from the music database
2. Splits them into chunks
3. Creates embeddings using HuggingFace sentence-transformers
4. Builds and saves a FAISS vectorstore

Run this script independently to build/rebuild the lyrics vectorstore.
"""

import sys
import sqlite3
from pathlib import Path
from tqdm import tqdm
import torch

# ---------------------------------------------------------------------
# Project setup
# ---------------------------------------------------------------------

project_root = Path(__file__).parent.parent
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DB_PATH = project_root / "data" / "music.db"
VECTORSTORE_PATH = project_root / "data" / "vectorstores" / "lyrics"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_batch_size(device: str) -> int:
    return 128 if device == "cuda" else 32


# ---------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------

def load_lyrics_from_db():
    """Load lyrics from the database with track metadata."""
    print("Loading lyrics from database...")

    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found at {DB_PATH}")

    query = """
        SELECT
            l.spotify_track_id,
            l.lyrics,
            t.track_name,
            t.artist_name
        FROM lyrics l
        JOIN tracks t
            ON l.spotify_track_id = t.spotify_track_id
        WHERE l.lyrics IS NOT NULL
          AND l.lyrics != ''
    """

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        cursor = conn.cursor()
        cursor.execute(query)
        rows = cursor.fetchall()

    print(f"Loaded {len(rows)} tracks with lyrics")
    return rows


# ---------------------------------------------------------------------
# Document creation
# ---------------------------------------------------------------------

def create_documents(lyrics_data):
    """Split lyrics into chunks and create LangChain Documents."""
    print("Creating documents with text splitting...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", "!", "?", ","],
    )

    documents = []

    for spotify_track_id, lyrics, track_name, artist_name in tqdm(
        lyrics_data,
        desc="Processing tracks"
    ):
        chunks = text_splitter.split_text(lyrics)

        for i, chunk in enumerate(chunks):
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "spotify_track_id": spotify_track_id,
                        "track_name": track_name,
                        "artist_name": artist_name,
                        "chunk_index": i,
                        "source": "lyrics",
                    },
                )
            )

    print(f"Created {len(documents)} document chunks")
    return documents


# ---------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------

def create_embeddings():
    """Initialize HuggingFace embedding model."""
    device = get_device()
    batch_size = get_batch_size(device)

    print(f"Initializing embedding model: {EMBEDDING_MODEL}")
    print(f"Device: {device} | Batch size: {batch_size}")

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": device},
        encode_kwargs={},  # normalization handled by FAISS
    )


# ---------------------------------------------------------------------
# Vectorstore
# ---------------------------------------------------------------------

def build_vectorstore(documents, embeddings):
    """Build FAISS vectorstore from documents."""
    if not documents:
        raise ValueError("No documents to embed.")

    print(f"Building vectorstore from {len(documents)} documents...")

    vectorstore = FAISS.from_documents(
        documents=documents,
        embedding=embeddings,
    )

    print("Vectorstore built successfully")
    return vectorstore


def save_vectorstore(vectorstore, path: Path):
    """Persist vectorstore to disk."""
    print(f"Saving vectorstore to {path}...")

    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        import shutil
        shutil.rmtree(path)

    vectorstore.save_local(str(path))
    print("Vectorstore saved")


def verify_vectorstore(path: Path, embeddings) -> bool:
    """Verify vectorstore can be loaded and queried."""
    print("Verifying vectorstore...")

    try:
        vs = FAISS.load_local(
            str(path),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        results = vs.similarity_search("love", k=1)
        print(f"Verification successful (returned {len(results)} result)")
        return True
    except Exception as e:
        print(f"Verification failed: {e}")
        return False


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    print("=" * 80)
    print("Lyrics Embedding Script")
    print("=" * 80)

    try:
        lyrics_data = load_lyrics_from_db()
        if not lyrics_data:
            print("No lyrics found. Exiting.")
            return

        documents = create_documents(lyrics_data)
        embeddings = create_embeddings()
        vectorstore = build_vectorstore(documents, embeddings)

        save_vectorstore(vectorstore, VECTORSTORE_PATH)

        if verify_vectorstore(VECTORSTORE_PATH, embeddings):
            print("\n" + "=" * 80)
            print("SUCCESS: Lyrics vectorstore created and verified")
            print("=" * 80)
            print(f"Vectorstore path: {VECTORSTORE_PATH}")
            print(f"Tracks embedded: {len(lyrics_data)}")
            print(f"Document chunks: {len(documents)}")
        else:
            sys.exit(1)

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
