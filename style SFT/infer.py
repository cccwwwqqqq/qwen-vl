from modelscope import Qwen2_5_VLForConditionalGeneration, AutoTokenizer
from peft import PeftModel
import torch
import os
import json
from datetime import datetime

# 获取当前脚本所在目录
script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(script_dir, ".."))

# 加载基础模型（同你训练时用的）
base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    os.path.join(repo_root, "model"),
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)

# 加载带LoRA微调权重
peft_model = PeftModel.from_pretrained(base_model, os.path.join(script_dir, "output", "checkpoint-876"))
peft_model.eval()  # 切换成推理模式
peft_model.to("cuda")  # 移动到GPU
model = peft_model  # 使用微调后的模型

# 加载tokenizer
tokenizer = AutoTokenizer.from_pretrained(os.path.join(repo_root, "model"), use_fast=False, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 纯文本推理函数
def generate_text(prompt, model, tokenizer, max_new_tokens=512):
    """纯文本生成"""
    inputs = tokenizer(prompt, return_tensors="pt", padding=True)
    inputs = inputs.to("cuda")
    
    # 生成输出
    generated_ids = model.generate(
        **inputs, 
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    
    # 解码生成的内容（仅保留新增tokens，去除提示回显）
    prompt_len = inputs.input_ids.shape[1]
    only_gen = generated_ids[0]
    generated_text = tokenizer.decode(only_gen, skip_special_tokens=True)
    return generated_text

# 测试提示词
prompt = "请根据这张图片，模仿青春伤感文学作家江南的文风，写一段细腻且带有淡淡忧伤的故事。故事需要充满诗意和情感，文字应有画面感和情绪层次，展现青春的迷茫与无奈，带有温柔却隐隐的痛楚感。情节中要体现主角自卑怯弱的微妙情绪。"

generated_text = generate_text(prompt, model, tokenizer)
