# 多模态SFT (Supervised Fine-Tuning)

## 概述

多模态SFT模块用于对Qwen2.5-VL模型进行多模态监督微调，使其能够更好地理解和生成图像+文本的多模态内容。

## 功能特性

- **多模态训练**: 支持图像和文本的联合训练
- **LoRA微调**: 使用LoRA技术进行高效微调
- **自定义数据集**: 支持自定义多模态数据集格式
- **训练监控**: 提供训练损失和进度监控

## 文件结构

```
multimodal SFT/
├── data/                    # 数据目录
│   ├── data.json           # 处理后的训练数据
│   ├── raw_data.jsonl      # 原始数据
│   ├── test.json           # 测试数据
│   └── train.json          # 训练数据
├── output/                  # 训练输出目录
│   ├── checkpoint-5/       # 检查点5
│   ├── checkpoint-10/      # 检查点10
│   ├── checkpoint-15/      # 检查点15
│   ├── checkpoint-20/      # 检查点20
│   ├── checkpoint-25/      # 检查点25
│   ├── checkpoint-30/      # 检查点30
│   ├── checkpoint-35/      # 检查点35
│   ├── checkpoint-40/      # 检查点40
│   ├── checkpoint-45/      # 检查点45
│   ├── checkpoint-50/      # 检查点50
│   ├── checkpoint-55/      # 检查点55
│   ├── checkpoint-60/      # 检查点60
│   ├── checkpoint-65/      # 检查点65
│   └── checkpoint-70/      # 检查点70
├── infer.py                # 推理脚本
├── process_data.py         # 数据处理脚本
├── train.py               # 训练脚本
└── README.md              # 本说明文件
```

## 安装依赖

```bash
pip install torch transformers peft modelscope accelerate
```

## 使用方法

### 1. 数据准备

```bash
# 处理原始数据
python process_data.py
```

### 2. 训练模型

```bash
# 开始训练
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

```json
{
  "conversations": [
    {
      "role": "user",
      "content": [
        {
          "type": "image",
          "image": "path/to/image.png"
        },
        {
          "type": "text", 
          "text": "请描述这张图片"
        }
      ]
    },
    {
      "role": "assistant",
      "content": "这是一张美丽的风景图片..."
    }
  ]
}
```

### 训练数据要求

1. **图像文件**: 支持PNG、JPG等常见格式
2. **文本质量**: 确保对话文本的质量和相关性
3. **数据平衡**: 建议不同类型的数据保持平衡

## 训练配置

### 模型配置

- **基础模型**: Qwen2.5-VL
- **微调方法**: LoRA
- **学习率**: 1e-4
- **批次大小**: 4-8（根据GPU内存调整）

### 训练参数

```python
training_args = TrainingArguments(
    output_dir="./output",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=1e-4,
    warmup_steps=100,
    logging_steps=10,
    save_steps=500,
    eval_steps=500,
    evaluation_strategy="steps",
    save_strategy="steps",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
)
```

## 模型检查点

训练过程中会保存多个检查点：

- **checkpoint-5**: 第5步检查点
- **checkpoint-10**: 第10步检查点
- **checkpoint-70**: 最终检查点（推荐使用）

## 推理使用

### 基础推理

```python
from modelscope import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
import torch

# 加载基础模型
base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "path/to/base/model",
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)

# 加载微调权重
model = PeftModel.from_pretrained(base_model, "output/checkpoint-70")
model.eval()

# 加载处理器
processor = AutoProcessor.from_pretrained("path/to/base/model")

# 推理
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "image.png"},
            {"type": "text", "text": "请描述这张图片"},
        ],
    }
]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=image_inputs, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=512)
```

## 性能优化

### 内存优化

1. **梯度累积**: 使用gradient_accumulation_steps
2. **混合精度**: 启用fp16或bf16
3. **LoRA**: 减少可训练参数

### 训练加速

1. **数据并行**: 多GPU训练
2. **模型并行**: 大模型分片
3. **优化器**: 使用AdamW或Lion

## 常见问题

### 1. 内存不足

```bash
# 减少批次大小
--per_device_train_batch_size 2

# 增加梯度累积步数
--gradient_accumulation_steps 8
```

### 2. 训练速度慢

```bash
# 使用混合精度
--fp16 true

# 减少评估频率
--eval_steps 1000
```

### 3. 模型收敛慢

```bash
# 调整学习率
--learning_rate 5e-5

# 增加预热步数
--warmup_steps 200
```

## 评估指标

- **训练损失**: 监控训练过程中的损失变化
- **验证损失**: 评估模型在验证集上的表现
- **生成质量**: 人工评估生成文本的质量

## 扩展开发

### 自定义数据集

1. 准备数据文件
2. 修改`process_data.py`
3. 调整训练参数

### 自定义模型

1. 修改模型配置
2. 调整LoRA参数
3. 更新训练脚本

## 许可证

本项目遵循相应的开源许可证。
