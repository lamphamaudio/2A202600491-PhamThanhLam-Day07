import os
import sys
from pathlib import Path
import json

sys.path.append(str(Path.cwd()))
from main import load_documents_from_files, openai_llm, demo_llm
from src.store import EmbeddingStore
from src.agent import KnowledgeBaseAgent
from src.embeddings import LOCAL_EMBEDDING_MODEL, OPENAI_EMBEDDING_MODEL, LocalEmbedder, OpenAIEmbedder, _mock_embed, EMBEDDING_PROVIDER_ENV

def run():
    datav2_dir = Path("datav2")
    files = [str(path) for path in datav2_dir.iterdir() if path.suffix.lower() in {".md", ".txt"}]
    docs = load_documents_from_files(files)
    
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

    store = EmbeddingStore(collection_name="test_store", embedding_fn=embedder)
    store.add_documents(docs)
    
    llm_to_use = openai_llm if os.getenv("OPENAI_API_KEY") else demo_llm
    agent = KnowledgeBaseAgent(store=store, llm_fn=llm_to_use)
    
    queries = [
        "Sau khi kiện trả hàng tới nhà bán thì bao lâu Tiki xử lý hoàn tiền?",
        "Nếu tôi gửi sản phẩm bảo hành về Tiki thì bao lâu nhận lại?",
        "Đơn giao từ nước ngoài mà giao không thành công thì Tiki giao lại mấy lần, giữ kho bao lâu?",
        "Muốn dùng Tiki Xu và mã giảm giá thì có điều kiện gì?",
        "Tôi có thể yêu cầu giao vào giờ cụ thể hoặc hẹn lại chủ nhật không?"
    ]
    
    results_list = []
    for i, q in enumerate(queries):
        search_results = store.search(q, top_k=3)
        top1 = search_results[0] if search_results else None
        answer = agent.answer(q, top_k=3)
        
        results_list.append({
            "id": i+1,
            "query": q,
            "top1_content": top1['content'][:150].replace('\n', ' ') if top1 else "",
            "score": round(top1['score'], 3) if top1 else 0,
            "answer": answer[:200].replace('\n', ' ')
        })
        
    with open("scratch/bench_results.json", "w", encoding="utf-8") as f:
        json.dump(results_list, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    run()
