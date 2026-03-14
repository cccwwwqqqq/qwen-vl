import argparse
import json
import os
from typing import Dict, List, Tuple

STYLE_PROMPT = (
    "请根据这张图片，模仿青春伤感文学作家江南的文风，"
    "写一段细腻且带有淡淡忧伤的故事。故事需要充满诗意和情感，"
    "文字应有画面感和情绪层次，展现青春的迷茫与无奈，"
    "带有温柔却隐隐的痛楚感。情节中要体现主角自卑怯弱的微妙情绪。"
)


def extract_image_and_prompt(user_value: str) -> Tuple[str, str]:
    start_tag = "<|vision_start|>"
    end_tag = "<|vision_end|>"
    image_path = ""
    prompt_text = user_value.strip()

    if start_tag in user_value and end_tag in user_value:
        left = user_value.split(start_tag, 1)
        prompt_text = left[0].strip()
        image_path = left[1].split(end_tag, 1)[0].strip()
    return image_path, prompt_text


def convert_records(
    input_path: str,
    keep_original_prompt: bool,
    append_style_prompt: bool,
) -> Tuple[List[Dict], Dict[str, int]]:
    conversations_list: List[Dict] = []
    stats = {
        "total": 0,
        "skipped_empty": 0,
        "skipped_bad_json": 0,
        "skipped_invalid_conv": 0,
        "skipped_no_image": 0,
        "kept": 0,
    }

    with open(input_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            stats["total"] += 1
            if not line.strip():
                stats["skipped_empty"] += 1
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                stats["skipped_bad_json"] += 1
                continue

            convs = item.get("conversations", [])
            if len(convs) < 2:
                stats["skipped_invalid_conv"] += 1
                continue

            user_value = convs[0].get("value", "")
            caption = convs[1].get("value", "").strip()
            image_path, raw_prompt = extract_image_and_prompt(user_value)

            if not image_path:
                stats["skipped_no_image"] += 1
                continue
            if not caption:
                stats["skipped_invalid_conv"] += 1
                continue

            if keep_original_prompt and raw_prompt:
                prompt = raw_prompt
                if append_style_prompt:
                    prompt = f"{prompt}\n\n{STYLE_PROMPT}"
            else:
                prompt = STYLE_PROMPT

            conversations_list.append(
                {
                    "id": f"identity_{idx}",
                    "conversations": [
                        {
                            "from": "user",
                            "value": f"{prompt} <|vision_start|>{image_path}<|vision_end|>",
                        },
                        {"from": "assistant", "value": caption},
                    ],
                }
            )
            stats["kept"] += 1
    return conversations_list, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="多模态数据转换脚本")
    parser.add_argument("--input", default=None, help="原始jsonl文件路径")
    parser.add_argument("--output", default=None, help="输出json文件路径")
    parser.add_argument(
        "--keep_original_prompt",
        action="store_true",
        help="保留原始用户指令，避免全部样本被同一模板覆盖",
    )
    parser.add_argument(
        "--append_style_prompt",
        action="store_true",
        help="在原始用户指令后附加文风要求",
    )
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = args.input or os.path.join(script_dir, "data", "raw_data.jsonl")
    output_path = args.output or os.path.join(script_dir, "data", "data.json")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    records, stats = convert_records(
        input_path=input_path,
        keep_original_prompt=args.keep_original_prompt,
        append_style_prompt=args.append_style_prompt,
    )
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"已转换 {stats['kept']} 条数据到 {output_path}")
    print(f"统计信息: {stats}")


if __name__ == "__main__":
    main()
