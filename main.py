from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from src.agent import KnowledgeBaseAgent
from src.embeddings import (
    EMBEDDING_PROVIDER_ENV,
    LOCAL_EMBEDDING_MODEL,
    OPENAI_EMBEDDING_MODEL,
    LocalEmbedder,
    OpenAIEmbedder,
    _mock_embed,
)
from src.models import Document
from src.store import EmbeddingStore
from src.chunking import RecursiveChunker
from openai import OpenAI

SAMPLE_FILES = [
    "data/python_intro.txt",
    "data/vector_store_notes.md",
    "data/rag_system_design.md",
    "data/customer_support_playbook.txt",
    "data/chunking_experiment_report.md",
    "data/vi_retrieval_notes.md",
]


def load_documents_from_files(file_paths: list[str], chunk_size: int = 500) -> list[Document]:
    """Load and chunk documents from file paths."""
    allowed_extensions = {".md", ".txt"}
    documents: list[Document] = []
    chunker = RecursiveChunker(chunk_size=chunk_size)

    for raw_path in file_paths:
        path = Path(raw_path)

        if path.suffix.lower() not in allowed_extensions:
            print(f"Skipping unsupported file type: {path} (allowed: .md, .txt)")
            continue

        if not path.exists() or not path.is_file():
            print(f"Skipping missing file: {path}")
            continue

        try:
            content = path.read_text(encoding="utf-8")
            # Chia nhỏ nội dung thành các chunks
            chunks = chunker.chunk(content)
            total_chunks = len(chunks)
            
            for i, chunk_text in enumerate(chunks):
                documents.append(
                    Document(
                        id=f"{path.stem}_chunk_{i}",
                        content=chunk_text,
                        metadata={
                            "source": str(path), 
                            "doc_title": path.stem,
                            "extension": path.suffix.lower(),
                            "chunk_index": i,
                            "total_chunks": total_chunks,
                            "chunk_char_count": len(chunk_text)
                        },
                    )
                )
        except Exception as e:
            print(f"Error loading {path}: {e}")

    return documents


def openai_llm(prompt: str) -> str:
    """Real OpenAI LLM integration using gpt-4o-mini."""
    try:
        client = OpenAI() # Sẽ tự động lấy OPENAI_API_KEY từ env
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Bạn là một trợ lý hỗ trợ khách hàng chuyên nghiệp tại Tiki."},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Lỗi gọi LLM: {e}"


def demo_llm(prompt: str) -> str:
    """A simple mock LLM for manual RAG testing."""
    preview = prompt[:400].replace("\n", " ")
    return f"[DEMO LLM] Generated answer from prompt preview: {preview}..."


def run_interactive_demo() -> int:
    print("=== Loading data from datav2 ===")
    
    datav2_dir = Path("datav2")
    files = []
    if datav2_dir.exists() and datav2_dir.is_dir():
        for path in datav2_dir.iterdir():
            if path.suffix.lower() in {".md", ".txt"}:
                files.append(str(path))
                
    if not files:
        print("No .md or .txt files found in 'datav2' directory.")
        return 1

    docs = load_documents_from_files(files)
    print(f"\nLoaded {len(docs)} documents")
    for doc in docs:
        print(f"  - {doc.id}: {doc.metadata['source']}")

    load_dotenv(override=False)
    provider = os.getenv(EMBEDDING_PROVIDER_ENV, "mock").strip().lower()
    if provider == "local":
        try:
            embedder = LocalEmbedder(model_name=os.getenv("LOCAL_EMBEDDING_MODEL", LOCAL_EMBEDDING_MODEL))
        except Exception:
            embedder = _mock_embed
    elif provider == "openai":
        try:
            embedder = OpenAIEmbedder(model_name=os.getenv("OPENAI_EMBEDDING_MODEL", OPENAI_EMBEDDING_MODEL))
        except Exception:
            embedder = _mock_embed
    else:
        embedder = _mock_embed

    print(f"\nEmbedding backend: {getattr(embedder, '_backend_name', embedder.__class__.__name__)}")

    store = EmbeddingStore(collection_name="datav2_store", embedding_fn=embedder)
    store.add_documents(docs)

    print(f"\nStored {store.get_collection_size()} documents in EmbeddingStore")
    
    # Chọn LLM thực tế nếu có API Key, nếu không dùng demo
    llm_to_use = openai_llm if os.getenv("OPENAI_API_KEY") else demo_llm
    agent = KnowledgeBaseAgent(store=store, llm_fn=llm_to_use)

    print("\n=== QA Session Started ===")
    while True:
        try:
            query = input("\nEnter question (or type 'exit' to quit): ").strip()
            if not query:
                continue
            if query.lower() in ['exit', 'quit']:
                break
                
            print("\nSearching...")
            search_results = store.search(query, top_k=3)
            for index, result in enumerate(search_results, start=1):
                metadata = result.get('metadata', {})
                print(f"  [{index}] score={result['score']:.3f} metadata={metadata}")
                # In một đoạn ngắn nội dung để dễ nhìn
                preview = result['content'][:100].replace('\n', ' ')
                print(f"      preview: {preview}...")
                
            print("\n🤖 Answer (Agent):")
            answer = agent.answer(query, top_k=3)
            print(answer)
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error occurred: {e}")

    print("\nExited.")
    return 0


def main() -> int:
    return run_interactive_demo()


if __name__ == "__main__":
    raise SystemExit(main())
