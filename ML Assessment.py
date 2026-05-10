import hashlib
import json
import logging
import sqlite3
import time
from pathlib import Path

from typing import Any
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, validator

DB_PATH = Path("similarity_store.db")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
MAX_TEXT_LENGTH = 5_000
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mini_similarity_system")

class ItemIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @validator("text")
    def clean_text(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Text cannot be empty")
        return cleaned

class BatchIn(BaseModel):
    items: list[ItemIn] = Field(..., min_items=1, max_items=100)

class SearchIn(BaseModel):
    query: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH)
    top_k: int = Field(default=5, ge=1, le=25)
    min_score: float = Field(default=-1.0, ge=-1.0, le=1.0)

    @validator("query")
    def clean_query(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Query cannot be empty")
        return cleaned

class EmbeddingService:
    def __init__(self) -> None:
        self.model = None
        self.fallback = False
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(MODEL_NAME)
            logger.info("Loaded embedding model: %s", MODEL_NAME)
        except Exception as exc:
            self.fallback = True
            logger.warning("Using hashing fallback embeddings: %s", exc)

    def embed(self, text: str) -> np.ndarray:
        started = time.perf_counter()
        try:
            if self.model:
                vector = self.model.encode(text, normalize_embeddings=True)
                vector = np.asarray(vector, dtype=np.float32)
            else:
                vector = self._hash_embedding(text)
        except Exception as exc:
            raise RuntimeError("Embedding generation failed") from exc
        latency_ms = (time.perf_counter() - started) * 1000
        if latency_ms > 1_000:
            logger.warning("Slow embedding response: %.2f ms", latency_ms)
        norm = np.linalg.norm(vector)
        if norm == 0:
            raise RuntimeError("Missing or invalid embedding")
        return (vector / norm).astype(np.float32)

    def _hash_embedding(self, text: str) -> np.ndarray:
        vector = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        for token in text.lower().split():
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            vector[int(digest, 16) % EMBEDDING_DIM] += 1.0
        return vector

class VectorStore:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.init_db()

    def connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        conn = self.connection()
        conn.execute(
            "CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "text TEXT NOT NULL, metadata TEXT NOT NULL, embedding BLOB NOT NULL, "
            "created_at DATETIME DEFAULT CURRENT_TIMESTAMP)"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_created_at ON items(created_at)")
        conn.commit()
        conn.close()

    def insert(self, text: str, metadata: dict[str, Any], embedding: np.ndarray) -> int:
        try:
            conn = self.connection()
            cursor = conn.execute(
                "INSERT INTO items (text, metadata, embedding) VALUES (?, ?, ?)",
                (text, json.dumps(metadata), embedding.astype(np.float32).tobytes()),
            )
            conn.commit()
            item_id = int(cursor.lastrowid)
            conn.close()
            return item_id
        except sqlite3.Error as exc:
            raise RuntimeError("Database insert failed") from exc

    def all_items(self) -> list[dict[str, Any]]:
        try:
            conn = self.connection()
            rows = conn.execute("SELECT id, text, metadata, embedding, created_at FROM items").fetchall()
            conn.close()
        except sqlite3.Error as exc:
            raise RuntimeError("Database read failed") from exc
        return [{
            "id": row["id"],
            "text": row["text"],
            "metadata": json.loads(row["metadata"]),
            "embedding": np.frombuffer(row["embedding"], dtype=np.float32),
            "created_at": row["created_at"],
        } for row in rows]

    def count(self) -> int:
        conn = self.connection()
        total = int(conn.execute("SELECT COUNT(*) FROM items").fetchone()[0])
        conn.close()
        return total

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0
    return float(np.dot(a, b))

embedding_service = EmbeddingService()
store = VectorStore()
app = FastAPI(title="Mini ML Similarity System", version="1.0")

@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "stored_items": store.count(),
        "model": MODEL_NAME,
        "fallback_embedding": embedding_service.fallback,
    }

@app.post("/items")
def add_item(item: ItemIn) -> dict[str, Any]:
    try:
        embedding = embedding_service.embed(item.text)
        item_id = store.insert(item.text, item.metadata, embedding)
        return {"id": item_id, "message": "stored successfully"}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

@app.post("/items/batch")
def add_batch(batch: BatchIn) -> dict[str, Any]:
    ids = []
    for item in batch.items:
        embedding = embedding_service.embed(item.text)
        ids.append(store.insert(item.text, item.metadata, embedding))
    return {"inserted": len(ids), "ids": ids}

@app.post("/search")
def search(request: SearchIn) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        query_embedding = embedding_service.embed(request.query)
        results = []
        for item in store.all_items():
            score = cosine_similarity(query_embedding, item["embedding"])
            if score >= request.min_score:
                results.append({
                    "id": item["id"], "text": item["text"], "metadata": item["metadata"],
                    "score": round(score, 4), "created_at": item["created_at"],
                })
        results.sort(key=lambda row: row["score"], reverse=True)
        return {
            "query": request.query,
            "top_k": request.top_k,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "results": results[: request.top_k],
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("mini_similarity_system:app", host="127.0.0.1", port=8000, reload=True)
