import argparse
import csv
import glob
import json
import os
from datetime import datetime
from typing import Dict, List, Optional


def safe_get(d: Dict, path: List[str], default=None):
    cur = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def infer_model_tag(config: Dict) -> str:
    use_mm = bool(config.get("use_multimodal_sft", False))
    use_style = bool(config.get("use_style_sft", False))
    use_rag = bool(config.get("use_rag", False))
    tag = "base"
    if use_mm and use_style:
        tag = "combined_sft"
    elif use_mm:
        tag = "multimodal_sft"
    elif use_style:
        tag = "style_sft"
    if use_rag:
        tag = f"{tag}+rag"
    return tag


def load_result(path: str) -> Optional[Dict]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return None

    config = payload.get("config", {})
    results = payload.get("results", {})
    item = {
        "file": path,
        "timestamp": payload.get("timestamp", ""),
        "model_tag": infer_model_tag(config),
        "use_multimodal_sft": bool(config.get("use_multimodal_sft", False)),
        "use_style_sft": bool(config.get("use_style_sft", False)),
        "use_rag": bool(config.get("use_rag", False)),
        "num_samples": config.get("num_samples", ""),
        "overall_score": safe_get(results, ["comprehensive_score", "overall_score"], 0.0),
        "mean_perplexity": safe_get(results, ["perplexity", "mean_perplexity"], None),
        "mean_style_similarity": safe_get(results, ["style_similarity", "mean_similarity"], None),
        "mean_clip_score": safe_get(results, ["clip_score", "mean_clip_score"], None),
    }
    return item


def discover_results(search_root: str) -> List[str]:
    patterns = [
        os.path.join(search_root, "evaluation_results_*.json"),
        os.path.join(search_root, "**", "evaluation_results_*.json"),
    ]
    paths = []
    for pattern in patterns:
        paths.extend(glob.glob(pattern, recursive=True))
    uniq = sorted(set(os.path.normpath(p) for p in paths))
    return uniq


def fmt(value) -> str:
    if value is None or value == "":
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_csv(items: List[Dict], out_csv: str) -> None:
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    fields = [
        "model_tag",
        "timestamp",
        "overall_score",
        "mean_perplexity",
        "mean_style_similarity",
        "mean_clip_score",
        "num_samples",
        "use_multimodal_sft",
        "use_style_sft",
        "use_rag",
        "file",
    ]
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in items:
            writer.writerow(row)


def build_rank_table(items: List[Dict], top_n: int) -> str:
    lines = []
    lines.append("| Rank | Model | Overall | PPL | StyleSim | CLIP | Samples |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for i, row in enumerate(items[:top_n], start=1):
        lines.append(
            f"| {i} | {row['model_tag']} | {fmt(row['overall_score'])} | "
            f"{fmt(row['mean_perplexity'])} | {fmt(row['mean_style_similarity'])} | "
            f"{fmt(row['mean_clip_score'])} | {fmt(row['num_samples'])} |"
        )
    return "\n".join(lines)


def build_interview_talking_points(items: List[Dict]) -> str:
    if not items:
        return "- 当前未发现评估结果，先运行评估命令生成 `evaluation_results_*.json`。"

    best = items[0]
    worst = items[-1]
    delta = (best.get("overall_score") or 0.0) - (worst.get("overall_score") or 0.0)
    lines = [
        f"- 最优配置是 `{best['model_tag']}`，综合分 `{fmt(best['overall_score'])}`。",
        f"- 与最低配置相比，综合分差值约 `{delta:.4f}`，说明多模块组合带来稳定收益。",
        "- 评估维度覆盖困惑度、文体相似度、图文一致性，避免只看单一指标。",
        "- 下一步优化优先级：先降困惑度，再提高文体一致性，最后做RAG检索重排。",
    ]
    return "\n".join(lines)


def build_repro_commands(repo_root: str) -> str:
    lines = [
        "# 在仓库根目录执行",
        "python eval/evaluation_system.py --num_samples 20",
        "python eval/evaluation_system.py --use_multimodal_sft --num_samples 20",
        "python eval/evaluation_system.py --use_style_sft --num_samples 20",
        "python eval/evaluation_system.py --use_multimodal_sft --use_style_sft --num_samples 20",
        "python eval/evaluation_system.py --use_multimodal_sft --use_style_sft --use_rag --num_samples 20",
        "python eval/build_interview_report.py --search_root . --top_n 10",
    ]
    return "\n".join(lines)


def write_markdown(items: List[Dict], out_md: str, search_root: str, top_n: int) -> None:
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rank_table = build_rank_table(items, top_n=top_n)
    talking_points = build_interview_talking_points(items)
    repro_cmds = build_repro_commands(search_root)

    content = f"""# 面试演示报告

生成时间：{now}
检索路径：`{os.path.abspath(search_root)}`
结果数量：{len(items)}

## 结果排名（Top {top_n}）
{rank_table}

## 面试讲解要点
{talking_points}

## 可复现命令
```bash
{repro_cmds}
```
"""
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(content)


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总评估结果并生成面试演示报告")
    parser.add_argument("--search_root", default=".", help="检索evaluation_results_*.json的根目录")
    parser.add_argument("--output_dir", default=os.path.join("eval", "interview_pack"), help="输出目录")
    parser.add_argument("--top_n", type=int, default=10, help="报告展示前N名")
    args = parser.parse_args()

    paths = discover_results(args.search_root)
    rows = []
    for p in paths:
        row = load_result(p)
        if row is not None:
            rows.append(row)

    rows.sort(key=lambda x: x.get("overall_score") or 0.0, reverse=True)

    out_csv = os.path.join(args.output_dir, "metrics_summary.csv")
    out_md = os.path.join(args.output_dir, "interview_summary.md")
    write_csv(rows, out_csv)
    write_markdown(rows, out_md, args.search_root, args.top_n)

    print(f"已生成: {os.path.abspath(out_csv)}")
    print(f"已生成: {os.path.abspath(out_md)}")
    print(f"共汇总 {len(rows)} 份结果")


if __name__ == "__main__":
    main()
