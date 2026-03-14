import os
from hyde import load_model_and_processor, load_retriever, hyde_retrieve_and_combine

def main():
    # 路径设定
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, ".."))
    image_path = os.path.join(repo_root, "images", "5.png")

    # 两个不同的指令
    hypothesis_instruction = (
        "请仔细观察以下图片，并描述其中的场景、人物和氛围。然后根据图片内容写出人物的情绪表达，文字需要细腻、富有画面感和文学感。请保持输出的连贯性和完整性，不要加解释。"
    )
    
    final_instruction = (
        "请根据这张图片，模仿青春伤感文学作家江南的文风，写一段细腻且带有淡淡忧伤的故事。故事需要充满诗意和情感，文字应有画面感和情绪层次，展现青春的迷茫与无奈，带有温柔却隐隐的痛楚感。情节中要体现主角自卑怯弱的微妙情绪。"
    )

    # 加载模型与检索器
    model, processor = load_model_and_processor()
    retriever = load_retriever(script_dir, top_k=1)

    # 使用HyDE方法：生成假设文档->检索知识库->拼接->再次生成最终输出
    print("正在执行HyDE流程...")
    final_output, retrieved_text, combined_text, hypothetical_doc = hyde_retrieve_and_combine(
        hypothesis_instruction, final_instruction, image_path, model, processor, retriever, top_k=1
    )

    print("第一次生成的假设文档:\n")
    print(hypothetical_doc)
    print("\n---\n")

    if retrieved_text:
        print("检索到的参考文本（Top-1）:\n")
        print(retrieved_text)
        print("\n---\n")

    print("拼接后的输入文本:\n")
    print(combined_text)
    print("\n---\n")

    print("最终生成的文本:\n")
    print(final_output)


if __name__ == "__main__":
    main()
