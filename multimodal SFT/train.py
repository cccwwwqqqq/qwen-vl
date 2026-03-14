import argparse
import json
import os
from typing import Dict, List, Tuple

import torch
from datasets import Dataset
from modelscope import AutoTokenizer, Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, TaskType, get_peft_model
from qwen_vl_utils import process_vision_info
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

try:
    import swanlab
    from swanlab.integration.transformers import SwanLabCallback

    SWANLAB_AVAILABLE = True
except Exception:
    SWANLAB_AVAILABLE = False


DEFAULT_PROMPT = (
    "请根据这张图片，模仿青春伤感文学作家江南的文风，"
    "写一段细腻且带有淡淡忧伤的故事。故事需要充满诗意和情感，"
    "文字应有画面感和情绪层次，展现青春的迷茫与无奈，"
    "带有温柔却隐隐的痛楚感。情节中要体现主角自卑怯弱的微妙情绪。"
)

script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(script_dir, ".."))
tokenizer = None
processor = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="多模态SFT训练（支持LoRA/QLoRA）")
    parser.add_argument("--model_dir", default=os.path.join(repo_root, "model"))
    parser.add_argument("--data_path", default=os.path.join(script_dir, "data", "data.json"))
    parser.add_argument("--output_dir", default=os.path.join(script_dir, "output"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.05)
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--preview_samples", type=int, default=8)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--use_qlora", action="store_true", help="启用4bit量化训练")
    parser.add_argument("--no_swanlab", action="store_true", help="禁用SwanLab日志")
    return parser.parse_args()


def extract_user_prompt_and_image_path(user_value: str) -> Tuple[str, str]:
    start_tag = "<|vision_start|>"
    end_tag = "<|vision_end|>"
    user_prompt = user_value.strip()
    image_path = ""

    if start_tag in user_value and end_tag in user_value:
        left, right = user_value.split(start_tag, 1)
        user_prompt = left.strip() or DEFAULT_PROMPT
        image_path = right.split(end_tag, 1)[0].strip()
    return user_prompt or DEFAULT_PROMPT, image_path


def resolve_image_path(path: str) -> str:
    if not path:
        return path
    if os.path.isabs(path):
        return path
    return os.path.join(repo_root, path)


def process_func(example: Dict, max_length: int) -> Dict:
    conversation = example["conversations"]
    input_content = conversation[0]["value"]
    output_content = conversation[1]["value"]
    user_prompt, image_path = extract_user_prompt_and_image_path(input_content)
    image_path = resolve_image_path(image_path)

    if not image_path:
        raise ValueError("样本缺失图片路径，无法进行多模态训练。")
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图片不存在: {image_path}")

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_path,
                    "resized_height": 280,
                    "resized_width": 280,
                },
                {"type": "text", "text": user_prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    mm_inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    mm_inputs = {key: value.tolist() for key, value in mm_inputs.items()}

    response = tokenizer(output_content, add_special_tokens=False)
    input_ids = mm_inputs["input_ids"][0] + response["input_ids"] + [tokenizer.pad_token_id]
    attention_mask = mm_inputs["attention_mask"][0] + response["attention_mask"] + [1]
    labels = [-100] * len(mm_inputs["input_ids"][0]) + response["input_ids"] + [tokenizer.pad_token_id]

    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        attention_mask = attention_mask[:max_length]
        labels = labels[:max_length]

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "pixel_values": torch.tensor(mm_inputs["pixel_values"]),
        "image_grid_thw": torch.tensor(mm_inputs["image_grid_thw"]).squeeze(0),
    }


def predict(messages: List[Dict], model, max_new_tokens: int) -> str:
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
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return output_text[0]


def load_model(args: argparse.Namespace):
    quantization_config = None
    use_qlora = args.use_qlora
    if use_qlora:
        try:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            print("启用QLoRA（4bit）训练。")
        except Exception as exc:
            print(f"QLoRA初始化失败，将回退到LoRA: {exc}")
            use_qlora = False

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_dir,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        quantization_config=quantization_config,
    )
    if use_qlora:
        try:
            from peft import prepare_model_for_kbit_training

            model = prepare_model_for_kbit_training(model)
        except Exception as exc:
            print(f"prepare_model_for_kbit_training失败，将继续按LoRA流程训练: {exc}")
    model.enable_input_require_grads()
    return model, use_qlora


def main() -> None:
    global tokenizer, processor

    args = parse_args()
    torch.manual_seed(args.seed)

    print("正在加载本地模型...")
    print(f"模型路径: {args.model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=False, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    processor = AutoProcessor.from_pretrained(args.model_dir)

    model, use_qlora = load_model(args)

    if not os.path.exists(args.data_path):
        raise FileNotFoundError(f"未找到训练数据: {args.data_path}")

    raw_ds = Dataset.from_json(args.data_path)
    if len(raw_ds) < 2:
        raise RuntimeError("训练数据不足，至少需要2条样本。")

    split_ds = raw_ds.train_test_split(test_size=args.test_size, seed=args.seed)
    train_raw_ds = split_ds["train"]
    eval_raw_ds = split_ds["test"]

    train_dataset = train_raw_ds.map(
        lambda ex: process_func(ex, max_length=args.max_length),
        remove_columns=train_raw_ds.column_names,
    )
    eval_dataset = eval_raw_ds.map(
        lambda ex: process_func(ex, max_length=args.max_length),
        remove_columns=eval_raw_ds.column_names,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(script_dir, "data", "train.json"), "w", encoding="utf-8") as f:
        json.dump(train_raw_ds.to_list(), f, ensure_ascii=False, indent=2)
    with open(os.path.join(script_dir, "data", "test.json"), "w", encoding="utf-8") as f:
        json.dump(eval_raw_ds.to_list(), f, ensure_ascii=False, indent=2)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
    )
    peft_model = get_peft_model(model, lora_config)

    bf16_available = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    train_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        logging_steps=10,
        logging_first_step=True,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        evaluation_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=3,
        gradient_checkpointing=True,
        report_to="none",
        bf16=bf16_available,
        remove_unused_columns=False,
    )

    callbacks = []
    if SWANLAB_AVAILABLE and not args.no_swanlab:
        callbacks.append(
            SwanLabCallback(
                project="Qwen-VL-3b-finetune",
                experiment_name="qwen-vl-jiangnan-style",
                config={
                    "model": "qwen-vl-3b-instruct",
                    "train_data_number": len(train_raw_ds),
                    "eval_data_number": len(eval_raw_ds),
                    "lora_rank": args.lora_r,
                    "lora_alpha": args.lora_alpha,
                    "lora_dropout": args.lora_dropout,
                    "use_qlora": use_qlora,
                },
            )
        )

    trainer = Trainer(
        model=peft_model,
        args=train_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
        callbacks=callbacks,
    )

    trainer.train()

    print("开始在测试集上做生成预览...")
    preview_size = min(args.preview_samples, len(eval_raw_ds))
    preview_samples = eval_raw_ds.select(range(preview_size)).to_list()
    preview_images = []
    for item in preview_samples:
        input_image_prompt = item["conversations"][0]["value"]
        target_text = item["conversations"][1]["value"]
        user_prompt, origin_image_path = extract_user_prompt_and_image_path(input_image_prompt)
        origin_image_path = resolve_image_path(origin_image_path)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": origin_image_path},
                    {"type": "text", "text": user_prompt},
                ],
            }
        ]
        response = predict(messages, trainer.model, max_new_tokens=args.max_new_tokens)
        print("\n=== 样本预览 ===")
        print(f"图片: {origin_image_path}")
        print(f"参考: {target_text[:180]}...")
        print(f"生成: {response[:180]}...")
        if SWANLAB_AVAILABLE and not args.no_swanlab and os.path.exists(origin_image_path):
            preview_images.append(swanlab.Image(origin_image_path, caption=response))

    if SWANLAB_AVAILABLE and not args.no_swanlab:
        swanlab.log({"Prediction": preview_images})
        swanlab.finish()


if __name__ == "__main__":
    main()
