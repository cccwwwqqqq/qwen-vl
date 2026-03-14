import argparse
import json
import os

import torch
from datasets import Dataset
from modelscope import AutoTokenizer, Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

try:
    import swanlab
    from swanlab.integration.transformers import SwanLabCallback

    SWANLAB_AVAILABLE = True
except Exception:
    SWANLAB_AVAILABLE = False


def parse_args() -> argparse.Namespace:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, ".."))
    parser = argparse.ArgumentParser(description="风格SFT训练（支持LoRA/QLoRA）")
    parser.add_argument("--model_dir", default=os.path.join(repo_root, "model"))
    parser.add_argument("--dataset_path", default=os.path.join(script_dir, "datasets", "dataset.json"))
    parser.add_argument("--output_dir", default=os.path.join(script_dir, "output"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.05)
    parser.add_argument("--max_length", type=int, default=3072)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--use_qlora", action="store_true", help="启用4bit量化训练")
    parser.add_argument("--no_swanlab", action="store_true", help="禁用SwanLab日志")
    return parser.parse_args()


def process_func(example, tokenizer, max_length=3072):
    text = example["text"]
    input_ids = tokenizer.encode(text, add_special_tokens=True)
    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
    labels = input_ids.copy()
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor([1] * len(input_ids), dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def load_model(model_dir: str, use_qlora: bool):
    quantization_config = None
    enabled_qlora = use_qlora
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
            print(f"QLoRA初始化失败，回退到LoRA: {exc}")
            enabled_qlora = False

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        quantization_config=quantization_config,
    )

    if enabled_qlora:
        try:
            from peft import prepare_model_for_kbit_training

            model = prepare_model_for_kbit_training(model)
        except Exception as exc:
            print(f"prepare_model_for_kbit_training失败，将继续LoRA训练: {exc}")
    model.enable_input_require_grads()
    return model, enabled_qlora


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=False, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model, enabled_qlora = load_model(args.model_dir, args.use_qlora)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id

    if not os.path.exists(args.dataset_path):
        raise FileNotFoundError(f"未找到数据集文件: {args.dataset_path}")
    with open(args.dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if len(data) < 2:
        raise RuntimeError("数据集样本不足，至少需要2条。")

    ds = Dataset.from_list(data)
    split_ds = ds.train_test_split(test_size=args.test_size, seed=args.seed)
    train_raw_ds = split_ds["train"]
    eval_raw_ds = split_ds["test"]

    train_json_path = os.path.join(script_dir, "datasets", "train.json")
    test_json_path = os.path.join(script_dir, "datasets", "test.json")
    with open(train_json_path, "w", encoding="utf-8") as f:
        json.dump(train_raw_ds.to_list(), f, ensure_ascii=False, indent=2)
    with open(test_json_path, "w", encoding="utf-8") as f:
        json.dump(eval_raw_ds.to_list(), f, ensure_ascii=False, indent=2)

    train_dataset = train_raw_ds.map(
        lambda x: process_func(x, tokenizer, max_length=args.max_length),
        remove_columns=train_raw_ds.column_names,
    )
    eval_dataset = eval_raw_ds.map(
        lambda x: process_func(x, tokenizer, max_length=args.max_length),
        remove_columns=eval_raw_ds.column_names,
    )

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
        gradient_checkpointing=True,
        prediction_loss_only=True,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        save_total_limit=3,
        report_to="none",
        bf16=bf16_available,
    )

    callbacks = []
    if SWANLAB_AVAILABLE and not args.no_swanlab:
        callbacks.append(
            SwanLabCallback(
                project="Qwen-Text-Pretrain",
                experiment_name="qwen-text-style-sft",
                config={
                    "model": "qwen-2.5-3b",
                    "train_data_number": len(train_raw_ds),
                    "eval_data_number": len(eval_raw_ds),
                    "lora_rank": args.lora_r,
                    "lora_alpha": args.lora_alpha,
                    "lora_dropout": args.lora_dropout,
                    "use_qlora": enabled_qlora,
                },
            )
        )

    trainer = Trainer(
        model=peft_model,
        args=train_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        callbacks=callbacks,
    )

    print("开始风格SFT训练...")
    trainer.train()

    if SWANLAB_AVAILABLE and not args.no_swanlab:
        swanlab.finish()


if __name__ == "__main__":
    main()
