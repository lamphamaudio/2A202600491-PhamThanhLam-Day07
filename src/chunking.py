from __future__ import annotations

import math
import re


class FixedSizeChunker:
    def __init__(self, chunk_size: int = 500, overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        step = self.chunk_size - self.overlap
        chunks: list[str] = []
        for start in range(0, len(text), step):
            chunk = text[start : start + self.chunk_size]
            chunks.append(chunk)
            if start + self.chunk_size >= len(text):
                break
        return chunks


class SentenceChunker:
    def __init__(self, max_sentences_per_chunk: int = 3) -> None:
        self.max_sentences_per_chunk = max(1, max_sentences_per_chunk)

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        sentences = re.split(r'(?<=[.!?])\s+|(?<=\.\n)', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        chunks = []
        for i in range(0, len(sentences), self.max_sentences_per_chunk):
            chunk = " ".join(sentences[i : i + self.max_sentences_per_chunk])
            chunks.append(chunk)
        return chunks


class RecursiveChunker:
    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(self, separators: list[str] | None = None, chunk_size: int = 500) -> None:
        self.separators = self.DEFAULT_SEPARATORS if separators is None else list(separators)
        self.chunk_size = chunk_size

    def chunk(self, text: str) -> list[str]:
        return self._split(text, self.separators)

    def _split(self, current_text: str, remaining_separators: list[str]) -> list[str]:
        if len(current_text) <= self.chunk_size:
            return [current_text]
        
        if not remaining_separators:
            return [current_text[i:i+self.chunk_size] for i in range(0, len(current_text), self.chunk_size)]

        separator = remaining_separators[0]
        next_separators = remaining_separators[1:]
        
        parts = current_text.split(separator) if separator != "" else list(current_text)
        
        final_chunks = []
        current_buffer = []
        current_len = 0
        
        for part in parts:
            if len(part) > self.chunk_size:
                if current_buffer:
                    final_chunks.append(separator.join(current_buffer))
                    current_buffer, current_len = [], 0
                final_chunks.extend(self._split(part, next_separators))
            else:
                added_len = len(part) + (len(separator) if current_buffer else 0)
                if current_len + added_len <= self.chunk_size:
                    current_buffer.append(part)
                    current_len += added_len
                else:
                    if current_buffer:
                        final_chunks.append(separator.join(current_buffer))
                    current_buffer, current_len = [part], len(part)
        
        if current_buffer:
            final_chunks.append(separator.join(current_buffer))
        return final_chunks


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def compute_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b: return 0.0
    dot_product = _dot(vec_a, vec_b)
    mag_a, mag_b = math.sqrt(_dot(vec_a, vec_a)), math.sqrt(_dot(vec_b, vec_b))
    return dot_product / (mag_a * mag_b) if mag_a > 0 and mag_b > 0 else 0.0


class ChunkingStrategyComparator:
    def compare(self, text: str, chunk_size: int = 200) -> dict:
        strategies = {
            "fixed_size": FixedSizeChunker(chunk_size=chunk_size),
            "by_sentences": SentenceChunker(max_sentences_per_chunk=3), # Sửa thành by_sentences
            "recursive": RecursiveChunker(chunk_size=chunk_size)
        }
        
        results = {}
        for name, chunker in strategies.items():
            chunks = chunker.chunk(text)
            results[name] = {
                "count": len(chunks),              # Sửa thành count
                "avg_length": sum(len(c) for c in chunks) / len(chunks) if chunks else 0, # Sửa thành avg_length
                "chunks": chunks
            }
        return results
