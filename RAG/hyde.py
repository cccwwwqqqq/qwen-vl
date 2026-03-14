from modelscope import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from peft import PeftModel
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import torch
import os

def load_model_and_processor():
    """加载模型和处理器，同时加载两个LoRA权重"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, ".."))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        os.path.join(repo_root, "model"),
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    
    # 首先加载多模态SFT的LoRA权重
    print("加载多模态SFT LoRA权重...")
    peft_model = PeftModel.from_pretrained(base_model, os.path.join(repo_root, "multimodal SFT", "output", "checkpoint-70"))
    
    # 然后加载纯文本SFT的LoRA权重（合并到同一个模型上）
    print("加载纯文本SFT LoRA权重...")
    peft_model = PeftModel.from_pretrained(peft_model, os.path.join(repo_root, "style SFT", "output", "checkpoint-876"))
    
    peft_model.eval()
    peft_model.to(device)
    
    processor = AutoProcessor.from_pretrained(os.path.join(repo_root, "model"), max_pixels=640 * 28 * 28)
    return peft_model, processor

def load_retriever(script_dir: str, top_k: int = 3):
    """加载检索器"""
    persist_dir = os.path.join(script_dir, "rag_storage")
    if not os.path.exists(persist_dir):
        raise FileNotFoundError(
            f"未找到已持久化的RAG索引目录: {persist_dir}。请先运行 RAG/build_rag_index.py 生成索引。"
        )
    
    # 使用BAAI/bge-small-zh-v1.5中文向量模型
    repo_root = os.path.abspath(os.path.join(script_dir, ".."))
    embedding_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-small-zh-v1.5",
        cache_folder=os.path.join(repo_root, "embedding_cache")
    )
    
    storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
    index = load_index_from_storage(storage_context, embed_model=embedding_model)
    retriever = index.as_retriever(similarity_top_k=top_k)
    return retriever

def generate_hypothetical_document(messages, model, processor, max_new_tokens=512):
    """生成文本（用于假设文档或最终输出）"""
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    model_device = next(model.parameters()).device
    inputs = inputs.to(model_device)
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
    generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return output_text[0]

def hyde_retrieve_and_combine(hypothesis_instruction, final_instruction, image_path, model, processor, retriever, top_k=3):
    """
    HyDE方法：
    1) 使用 hypothesis_instruction 生成假设文档
    2) 用假设文档检索知识库
    3) 将检索结果与 final_instruction 拼接
    4) 再次输入模型生成最终输出

    Returns:
        final_output: 最终生成的文本
        retrieved_text: 检索到的文本
        combined_text: 拼接后的文本
        hypothetical_doc: 假设文档（用于调试）
    """
    # 1) 生成假设文档
    initial_messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": hypothesis_instruction},
            ],
        }
    ]
    hypothetical_doc = generate_hypothetical_document(initial_messages, model, processor)
    
    # 打印假设文档用于调试
    print("=== 第一次生成的假设文档 ===")
    print(hypothetical_doc)
    print("=== 假设文档结束 ===\n")

    # 2) 检索
    retrieved_nodes = retriever.retrieve(hypothetical_doc)
    retrieved_text = ""
    if retrieved_nodes:
        snippets = []
        for node in retrieved_nodes[:top_k]:
            snippet = node.node.get_text().strip()
            score = getattr(node, "score", None)
            if score is None:
                snippets.append(snippet)
            else:
                snippets.append(f"[score={score:.4f}] {snippet}")
        retrieved_text = "\n\n".join(snippets)

    # 3) 拼接
    style_prefix = "以下是检索到的参考知识，请在保持事实一致的前提下进行创作：\n"
    combined_text = f"{style_prefix}{retrieved_text}\n\n{final_instruction}" if retrieved_text else final_instruction

    # 4) 最终生成
    final_messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": combined_text},
            ],
        }
    ]
    final_output = generate_hypothetical_document(final_messages, model, processor)

    return final_output, retrieved_text, combined_text, hypothetical_doc
