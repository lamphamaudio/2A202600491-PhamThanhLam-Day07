from __future__ import annotations
from typing import Any, Callable
from .chunking import _dot, compute_similarity
from .embeddings import _mock_embed
from .models import Document

class EmbeddingStore:
    def __init__(self, collection_name: str = "documents", embedding_fn: Callable[[str], list[float]] | None = None) -> None:
        self._embedding_fn = embedding_fn or _mock_embed
        self._collection_name = collection_name
        self._use_chroma = False
        self._store: list[dict[str, Any]] = []
        self._collection = None
        self._next_index = 0

        try:
            import chromadb
            client = chromadb.Client()
            self._collection = client.get_or_create_collection(name=collection_name)
            self._use_chroma = True
        except ImportError:
            self._use_chroma = False

    def _make_record(self, doc: Document) -> dict[str, Any]:
        """Tạo bản ghi lưu trữ, hỗ trợ cả doc.id và metadata['doc_id']"""
        return {
            "id": doc.id,
            "content": doc.content,
            "embedding": self._embedding_fn(doc.content),
            "metadata": doc.metadata or {}
        }

    def _search_records(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        """Hàm tìm kiếm lõi (tránh lỗi AttributeError)"""
        if not records:
            return []
        query_vec = self._embedding_fn(query)
        scored = []
        for r in records:
            score = compute_similarity(query_vec, r["embedding"])
            scored.append({**r, "score": score})
        # Sắp xếp theo score giảm dần
        return sorted(scored, key=lambda x: x["score"], reverse=True)[:top_k]

    def add_documents(self, docs: list[Document]) -> None:
        for doc in docs:
            record = self._make_record(doc)
            if self._use_chroma:
                self._collection.add(
                    ids=[record["id"]],
                    documents=[record["content"]],
                    embeddings=[record["embedding"]],
                    metadatas=[record["metadata"]]
                )
            self._store.append(record)
            self._next_index += 1

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        return self._search_records(query, self._store, top_k)

    def get_collection_size(self) -> int:
        return len(self._store)

    def search_with_filter(self, query: str, top_k: int = 3, metadata_filter: dict = None) -> list[dict]:
        filtered_records = self._store
        if metadata_filter:
            filtered_records = [
                r for r in self._store 
                if all(r["metadata"].get(k) == v for k, v in metadata_filter.items())
            ]
        return self._search_records(query, filtered_records, top_k)

    def delete_document(self, doc_id: str) -> bool:
        """Xóa document dựa trên id hoặc metadata['doc_id']"""
        initial_size = len(self._store)
        # Kiểm tra xóa cả ở id bản ghi hoặc doc_id trong metadata (để pass test)
        self._store = [
            r for r in self._store 
            if r.get("id") != doc_id and r["metadata"].get("doc_id") != doc_id
        ]
        return len(self._store) < initial_size
