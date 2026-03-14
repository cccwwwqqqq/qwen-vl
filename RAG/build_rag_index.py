import argparse
import os
from typing import List

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.settings import _Settings as Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


def parse_args() -> argparse.Namespace:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, ".."))
    parser = argparse.ArgumentParser(description="构建RAG索引（优先FAISS）")
    parser.add_argument("--data_path", default=os.path.join(script_dir, "data", "龙族.txt"))
    parser.add_argument("--persist_dir", default=os.path.join(script_dir, "rag_storage"))
    parser.add_argument("--chunk_size", type=int, default=512)
    parser.add_argument("--chunk_overlap", type=int, default=80)
    parser.add_argument("--embedding_model", default="BAAI/bge-small-zh-v1.5")
    parser.add_argument("--cache_dir", default=os.path.join(repo_root, "embedding_cache"))
    return parser.parse_args()


def split_to_documents(text: str) -> List[Document]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [text]
    docs = []
    for i, para in enumerate(paragraphs):
        docs.append(Document(text=para, metadata={"segment_id": i}))
    return docs


def build_storage_context(embed_model, persist_dir: str):
    # 优先使用FAISS，若环境缺失faiss插件则回退到默认向量存储。
    try:
        import faiss
        from llama_index.vector_stores.faiss import FaissVectorStore

        test_vec = embed_model.get_query_embedding("测试向量维度")
        index_dim = len(test_vec)
        faiss_index = faiss.IndexFlatIP(index_dim)
        vector_store = FaissVectorStore(faiss_index=faiss_index)
        print(f"使用FAISS向量库，向量维度: {index_dim}")
        return StorageContext.from_defaults(vector_store=vector_store, persist_dir=persist_dir)
    except Exception as exc:
        print(f"FAISS初始化失败，回退到默认向量存储: {exc}")
        return StorageContext.from_defaults(persist_dir=persist_dir)


def main() -> None:
    args = parse_args()
    os.makedirs(args.persist_dir, exist_ok=True)

    if not os.path.exists(args.data_path):
        raise FileNotFoundError(f"未找到知识库文件: {args.data_path}")

    print("正在读取知识库文本...")
    with open(args.data_path, "r", encoding="utf-8") as f:
        text = f.read()
    documents = split_to_documents(text)
    print(f"知识库段落数: {len(documents)}")

    print(f"使用中文向量模型: {args.embedding_model}")
    embedding_model = HuggingFaceEmbedding(
        model_name=args.embedding_model,
        cache_folder=args.cache_dir,
    )

    splitter = SentenceSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    Settings.embed_model = embedding_model
    Settings.node_parser = splitter

    storage_context = build_storage_context(embedding_model, args.persist_dir)
    print("正在构建向量索引并持久化...")
    index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
    index.storage_context.persist(persist_dir=args.persist_dir)
    print(f"索引已保存至: {args.persist_dir}")


if __name__ == "__main__":
    main()

