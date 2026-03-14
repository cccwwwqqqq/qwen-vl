# 风格SFT (Style Supervised Fine-Tuning)

## 概述

风格SFT模块用于对Qwen2.5-VL模型进行特定风格的监督微调，使其能够生成具有特定文学风格（如青春伤感文学）的文本内容。

## 功能特性

- **风格微调**: 针对特定文学风格进行微调
- **LoRA技术**: 使用LoRA进行高效微调
- **纯文本训练**: 专注于文本生成能力的提升
- **风格一致性**: 保持生成文本的风格一致性

## 文件结构

```
style SFT/
├── data/                    # 数据目录
│   ├── 龙族.txt            # 原始文本数据
│   ├── datasets/           # 处理后的数据集
│   │   ├── dataset.json    # 完整数据集
│   │   ├── dataset.jsonl   # 行格式数据集
│   │   ├── test.json       # 测试数据
│   │   └── train.json      # 训练数据
├── output/                  # 训练输出目录
│   ├── checkpoint-700/     # 检查点700
│   ├── checkpoint-800/     # 检查点800
│   └── checkpoint-876/     # 检查点876（最终）
├── infer.py                # 推理脚本
├── process_data.py         # 数据处理脚本
├── train.py               # 训练脚本
└── README.md              # 本说明文件
```

## 安装依赖

```bash
pip install torch transformers peft accelerate datasets
```

## 使用方法

### 1. 数据准备

```bash
# 处理原始文本数据
python process_data.py
```

### 2. 训练模型

```bash
# 开始风格微调训练
python train.py
```

训练参数说明：
- `--base_model`: 基础模型路径
- `--data_path`: 训练数据路径
- `--output_dir`: 输出目录
- `--num_epochs`: 训练轮数
- `--batch_size`: 批次大小
- `--learning_rate`: 学习率

### 3. 推理测试

```bash
# 使用训练好的模型进行推理
python infer.py
```

## 数据格式

### 输入数据格式

原始文本数据（如龙族.txt）会被处理成以下格式：

```json
{
  "conversations": [
    {
      "role": "user",
      "content": "在青春的岁月里，我们总是充满了迷茫和困惑..."
    },
    {
      "role": "assistant", 
      "content": "那些曾经的梦想，那些未完成的承诺，都在时光的流逝中变得模糊不清..."
    }
  ]
}
```

### 训练数据要求

1. **文本质量**: 确保文本具有目标风格特征
2. **数据量**: 建议至少几千条高质量对话
3. **风格一致性**: 保持整体风格的一致性

## 训练配置

### 模型配置

- **基础模型**: Qwen2.5-VL
- **微调方法**: LoRA
- **学习率**: 1e-4
- **批次大小**: 8-16（根据GPU内存调整）

### 训练参数

```python
training_args = TrainingArguments(
    output_dir="./output",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=1e-4,
    warmup_steps=100,
    logging_steps=10,
    save_steps=100,
    eval_steps=100,
    evaluation_strategy="steps",
    save_strategy="steps",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
)
```

## 模型检查点

训练过程中会保存多个检查点：

- **checkpoint-700**: 第700步检查点
- **checkpoint-800**: 第800步检查点
- **checkpoint-876**: 最终检查点（推荐使用）

## 推理使用

### 基础推理

```python
from modelscope import Qwen2_5_VLForConditionalGeneration, AutoTokenizer
from peft import PeftModel
import torch

# 加载基础模型
base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "path/to/base/model",
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)

# 加载风格微调权重
model = PeftModel.from_pretrained(base_model, "output/checkpoint-876")
model.eval()

# 加载tokenizer
tokenizer = AutoTokenizer.from_pretrained("path/to/base/model")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 推理
prompt = "在青春的岁月里，我们总是充满了迷茫和困惑..."
inputs = tokenizer(prompt, return_tensors="pt", padding=True)
inputs = inputs.to("cuda")

with torch.no_grad():
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

prompt_len = inputs.input_ids.shape[1]
only_gen = generated_ids[0][prompt_len:]
generated_text = tokenizer.decode(only_gen, skip_special_tokens=True)
```

## 风格特征

### 青春伤感文学风格

本模块主要针对青春伤感文学风格进行微调，特征包括：

1. **情感表达**: 细腻的情感描写
2. **语言风格**: 诗意化的表达方式
3. **主题内容**: 青春、梦想、迷茫等主题
4. **叙事节奏**: 舒缓而富有韵律的叙述

### 风格示例

输入：
```
在青春的岁月里，我们总是充满了迷茫和困惑。
```

输出：
```
那些曾经的梦想，那些未完成的承诺，都在时光的流逝中变得模糊不清。我们站在人生的十字路口，看着来来往往的人群，却不知道自己要走向何方。青春就像一场美丽的梦，当我们醒来时，才发现自己已经错过了太多。
```

## 性能优化

### 内存优化

1. **梯度累积**: 使用gradient_accumulation_steps
2. **混合精度**: 启用fp16或bf16
3. **LoRA**: 减少可训练参数

### 训练加速

1. **数据并行**: 多GPU训练
2. **优化器**: 使用AdamW或Lion
3. **缓存**: 启用数据缓存

## 常见问题

### 1. 风格不够明显

```bash
# 增加训练轮数
--num_train_epochs 5

# 调整学习率
--learning_rate 5e-5

# 增加数据量
# 准备更多具有目标风格的训练数据
```

### 2. 生成质量下降

```bash
# 减少学习率
--learning_rate 1e-5

# 增加预热步数
--warmup_steps 200

# 调整温度参数
temperature=0.8
```

### 3. 训练不稳定

```bash
# 增加批次大小
--per_device_train_batch_size 16

# 调整梯度累积
--gradient_accumulation_steps 1

# 使用更稳定的优化器
--optimizer adamw_torch
```

## 评估指标

- **训练损失**: 监控训练过程中的损失变化
- **验证损失**: 评估模型在验证集上的表现
- **风格一致性**: 评估生成文本的风格一致性
- **文本质量**: 人工评估生成文本的质量

## 扩展开发

### 自定义风格

1. 准备目标风格的训练数据
2. 修改数据处理脚本
3. 调整训练参数

### 多风格支持

1. 准备多种风格的数据
2. 实现风格分类机制
3. 训练多风格模型

## 应用场景

- **文学创作**: 辅助文学创作
- **内容生成**: 生成特定风格的文本内容
- **风格迁移**: 将普通文本转换为特定风格
- **教育应用**: 文学风格教学

## 许可证

本项目遵循相应的开源许可证。
