import argparse
import json
import os
import random
import re
from typing import List, Tuple


def read_txt(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到输入文件: {path}")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    return text


def clean_text(text: str) -> str:
    # 去除简单HTML标签
    text = re.sub(r"<[^>]+>", "", text)
    # 统一换行，移除多余空白
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 将多个空行压缩为一个
    text = re.sub(r"\n{3,}", "\n\n", text)
    # 去除行首尾空格
    text = "\n".join(line.strip() for line in text.splitlines())
    return text.strip()


def split_to_sentences(text: str) -> List[str]:
    # 基于中英文标点进行句子切分，保留标点
    # 先按换行分段，再对每段做句子切分
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    sentence_end = re.compile(r"(?<=[。！？!?；;])")
    sentences: List[str] = []
    for p in paragraphs:
        # 去掉段内多余换行
        p = re.sub(r"\n+", "", p)
        parts = [s.strip() for s in sentence_end.split(p) if s.strip()]
        sentences.extend(parts)
    return sentences


def chunk_sentences(
    sentences: List[str],
    min_chars: int = 200,
    max_chars: int = 800,
    overlap_sentences: int = 0,
) -> List[str]:
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for s in sentences:
        s_len = len(s)
        # 如果单句超长，直接作为一个chunk（避免死循环）
        if s_len >= max_chars:
            if current:
                if current_len >= min_chars:
                    chunks.append("".join(current))
                current, current_len = [], 0
            chunks.append(s)
            continue

        if current_len + s_len <= max_chars:
            current.append(s)
            current_len += s_len
        else:
            # close current
            if current_len >= min_chars:
                chunks.append("".join(current))
            else:
                # 不足min_chars则尽量塞入当前句子后一起输出
                current.append(s)
                chunks.append("".join(current))
                current, current_len = [], 0
                continue

            # 开启新窗口，支持句级重叠
            if overlap_sentences > 0 and len(current) > 0:
                overlap = current[-overlap_sentences:]
            else:
                overlap = []
            current = overlap + [s]
            current_len = sum(len(x) for x in current)

    if current and current_len >= min_chars:
        chunks.append("".join(current))

    # 去除过短样本（保险）
    chunks = [c.strip() for c in chunks if len(c.strip()) >= min_chars]
    return chunks


def train_test_split(items: List[str], test_ratio: float = 0.02, seed: int = 42) -> Tuple[List[str], List[str]]:
    rng = random.Random(seed)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    test_size = max(1, int(len(items) * test_ratio))
    test_idx = set(idx[:test_size])
    train, test = [], []
    for i, item in enumerate(items):
        (test if i in test_idx else train).append(item)
    return train, test


def save_jsonl(path: str, texts: List[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")


def save_json(path: str, texts: List[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump([{ "text": t } for t in texts], f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="将TXT小说处理为纯文本训练数据集（不切分train/test）")
    parser.add_argument("--input", required=True, help="输入TXT路径，例如: data/龙族.txt")
    parser.add_argument("--out_dir", default="datasets", help="输出目录")
    parser.add_argument("--min_chars", type=int, default=200, help="样本最小字符数")
    parser.add_argument("--max_chars", type=int, default=800, help="样本最大字符数")
    parser.add_argument("--overlap", type=int, default=0, help="句级重叠数（一般为0-2）")
    parser.add_argument("--filename", default="dataset", help="输出文件前缀名，默认dataset（会生成dataset.jsonl与dataset.json）")
    args = parser.parse_args()

    # 获取当前脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 修正输出目录为当前目录下的datasets文件夹
    if args.out_dir == "datasets":
        args.out_dir = os.path.join(script_dir, "datasets")

    os.makedirs(args.out_dir, exist_ok=True)

    raw = read_txt(args.input)
    cleaned = clean_text(raw)
    sentences = split_to_sentences(cleaned)
    chunks = chunk_sentences(
        sentences,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        overlap_sentences=args.overlap,
    )

    if not chunks:
        raise RuntimeError("切分结果为空，请检查输入文本与切分阈值（min/max_chars）。")

    # 保存为单一数据集文件（不进行train/test切分）
    base = os.path.join(args.out_dir, args.filename)
    save_jsonl(f"{base}.jsonl", chunks)
    save_json(f"{base}.json", chunks)

    print(f"处理完成：共 {len(chunks)} 条样本")
    print(f"已保存：{base}.jsonl 与 {base}.json")


if __name__ == "__main__":
    main()


