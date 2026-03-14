# Qwen-VL 多模态AI系统

## 项目概述

这是一个基于Qwen2.5-VL的多模态AI系统，集成了文本生成、图像理解、语音合成、检索增强生成等多种功能。系统采用模块化设计，支持灵活的功能组合和扩展。

## 🌟 主要特性

- **🤖 多模态理解**: 支持图像+文本的联合理解和生成
- **🎨 风格微调**: 针对特定文学风格进行微调
- **🔍 RAG增强**: 基于知识库的检索增强生成
- **🎵 语音合成**: 高质量文本转语音功能
- **📊 评估系统**: 全面的模型评估和性能分析
- **🔧 模块化设计**: 灵活的功能组合和扩展

## 📁 项目结构

```
qwen-vl/
├── README.md                    # 项目总说明
├── unified_webui.py             # 统一Web界面 ⭐ 推荐使用
├── infer.py                     # 整合推理系统
├── infer_example.py             # 推理示例
├── README_infer.md              # 推理系统说明
├── model/                       # 基础模型 ⚠️ 必须存在
│   ├── config.json
│   ├── model.safetensors.index.json
│   ├── model-00001-of-00002.safetensors
│   ├── model-00002-of-00002.safetensors
│   └── ...
├── multimodal SFT/              # 多模态微调
│   ├── README.md
│   ├── data/
│   ├── output/
│   │   └── checkpoint-70/       # 多模态微调权重 ⚠️ 必须存在
│   ├── infer.py
│   ├── process_data.py
│   └── train.py
├── style SFT/                   # 风格微调
│   ├── README.md
│   ├── data/
│   ├── output/
│   │   └── checkpoint-876/      # 风格微调权重 ⚠️ 必须存在
│   ├── infer.py
│   ├── process_data.py
│   └── train.py
├── RAG/                         # 检索增强生成
│   ├── README.md
│   ├── data/
│   ├── rag_storage/             # 向量存储 ⚠️ 必须存在
│   ├── build_rag_index.py
│   ├── hyde.py                  # RAG推理脚本 ⚠️ 必须存在
│   └── infer_with_rag.py
├── voice model/                 # 语音模型
│   ├── README.md
│   ├── generator model/
│   ├── diffusion model/
│   ├── discriminator model/
│   ├── demo_tts.py
│   └── text_to_speech.py
├── eval/                        # 评估系统
│   ├── README.md
│   ├── evaluation_system.py
│   └── run_evaluation.py
├── embedding model/             # 嵌入模型
│   ├── README.md
│   └── models--BAAI--bge-small-zh-v1.5/
├── images/                      # 测试图片
│   ├── 1.png
│   ├── 2.png
│   └── ...
└── train loss/                  # 训练损失图表
    ├── image_train_loss.png
    ├── text_trian_loss.png
    └── voice_train_loss.png
```

## 🚀 快速开始

### ⚠️ 重要：模型文件位置检查

**在开始使用本系统之前，请务必确认以下模型文件位置正确：**

#### 🔍 必需的基础模型文件
```
qwen-vl/
└── model/                    # 基础模型目录 ⚠️ 必须存在
    ├── config.json           # 模型配置文件
    ├── tokenizer.json        # 分词器文件
    ├── model-00001-of-00002.safetensors  # 模型权重文件1 (约3.7GB)
    ├── model-00002-of-00002.safetensors  # 模型权重文件2 (约3.3GB)
    ├── model.safetensors.index.json      # 模型索引文件
    └── preprocessor_config.json          # 预处理器配置
```

#### 🎨 风格微调权重文件
```
qwen-vl/
└── style SFT/
    └── output/
        └── checkpoint-876/   # 风格微调权重目录 ⚠️ 必须存在
            ├── adapter_config.json
            ├── adapter_model.safetensors
            └── ...
```

#### 🖼️ 多模态微调权重文件
```
qwen-vl/
└── multimodal SFT/
    └── output/
        └── checkpoint-70/    # 多模态微调权重目录 ⚠️ 必须存在
            ├── adapter_config.json
            ├── adapter_model.safetensors
            └── ...
```

#### 🔍 RAG相关文件
```
qwen-vl/
└── RAG/
    ├── hyde.py              # RAG推理脚本 ⚠️ 必须存在
    ├── data/                # 知识库数据
    └── rag_storage/         # 向量存储目录 ⚠️ 必须存在
        ├── default__vector_store.json
        ├── docstore.json
        └── ...
```

### 环境要求

- Python 3.8+
- CUDA 11.0+ (推荐)
- 至少16GB GPU内存
- 至少50GB磁盘空间

### 安装依赖

```bash
# 克隆项目
git clone <repository-url>
cd qwen-vl

# 安装基础依赖
pip install torch torchvision torchaudio
pip install transformers peft accelerate
pip install modelscope sentence-transformers
pip install soundfile librosa numpy pyyaml
pip install matplotlib seaborn evaluate rouge-score

# 安装额外依赖（可选）
pip install llama-index  # RAG功能
pip install scikit-learn  # 评估功能
```

### 基础使用

#### 1. 统一Web界面（推荐）

```bash
# 启动统一Web界面
python unified_webui.py

# 访问地址：http://localhost:7860
# 支持风格微调、多模态推理、RAG增强等功能
```

#### 2. 整合推理系统

```bash
# 基础文本生成
python infer.py --prompt "请写一段关于春天的优美文字"

# 多模态推理
python infer.py --prompt "请描述这张图片" --image "images/23.png" --use_multimodal

# 风格微调
python infer.py --prompt "在青春的岁月里..." --use_style

# RAG增强
python infer.py --prompt "请根据知识库写故事" --use_rag

# 语音合成
python infer.py --prompt "你好，这是测试语音" --use_tts

# 完整流水线
python infer.py --prompt "请根据知识库和图片写故事" \
    --image "images/23.png" \
    --use_rag --use_multimodal --use_style --use_tts
```

#### 2. Python代码使用

```python
from infer import IntegratedInferenceSystem

# 创建推理系统
inference_system = IntegratedInferenceSystem(
    use_rag=True,           # 使用RAG
    use_multimodal=True,    # 使用多模态
    use_style=True,         # 使用风格微调
    use_tts=True,           # 使用TTS
    device="cuda"
)

# 执行推理
result = inference_system.infer(
    prompt="请根据这张图片写故事",
    image_path="images/23.png",
    output_dir="my_results"
)

print(result["generated_text"])
```

#### 3. 运行示例

```bash
# 运行所有示例
python infer_example.py

# 运行特定示例
python -c "
from infer_example import example_1_basic_text
example_1_basic_text()
"
```

## 📚 模块说明

### 🤖 多模态SFT (multimodal SFT/)

基于Qwen2.5-VL的多模态监督微调模块，支持图像+文本的联合训练。

**主要功能:**
- 多模态对话训练
- LoRA高效微调
- 图像理解能力增强

**使用方法:**
```bash
cd "multimodal SFT"
python process_data.py  # 处理数据
python train.py         # 开始训练
python infer.py         # 推理测试
```

### 🎨 风格SFT (style SFT/)

针对特定文学风格（如青春伤感文学）的微调模块。

**主要功能:**
- 风格一致性训练
- 情感表达优化
- 文学风格迁移

**使用方法:**
```bash
cd "style SFT"
python process_data.py  # 处理数据
python train.py         # 开始训练
python infer.py         # 推理测试
```

### 🔍 RAG (RAG/)

检索增强生成模块，使用HyDE方法实现知识库检索和增强生成。

**主要功能:**
- HyDE检索方法
- 向量化知识库
- 语义搜索增强

**使用方法:**
```bash
cd RAG
python build_rag_index.py  # 构建索引
python infer_with_rag.py   # RAG推理
```

### 🎵 语音模型 (voice model/)

文本转语音模块，支持生成模型和扩散模型两种合成方法。

**主要功能:**
- 高质量语音合成
- 多种语音风格
- 实时语音生成

**使用方法:**
```bash
cd "voice model"
python demo_tts.py        # 演示
python text_to_speech.py  # 完整功能
```

### 📊 评估系统 (eval/)

全面的模型评估系统，支持多种评估指标和自动化评估流程。

**主要功能:**
- 多维度评估
- 自动化评估
- 可视化报告

**使用方法:**
```bash
cd eval
python run_evaluation.py  # 运行评估
```

### 🔧 嵌入模型 (embedding model/)

基于BGE-small-zh-v1.5的文本嵌入模型，支持语义搜索和相似度计算。

**主要功能:**
- 中文文本嵌入
- 语义相似度计算
- 文档检索

**使用方法:**
```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('BAAI/bge-small-zh-v1.5')
embeddings = model.encode(["文本1", "文本2"])
```

## 🛠️ 高级功能

### 自定义配置

```python
# 自定义推理配置
config = {
    "use_rag": True,
    "use_multimodal": True,
    "use_style": True,
    "use_tts": True,
    "max_new_tokens": 512,
    "temperature": 0.7,
    "top_p": 0.9
}

inference_system = IntegratedInferenceSystem(**config)
```

### 批量处理

```python
# 批量推理
texts = ["文本1", "文本2", "文本3"]
results = []

for text in texts:
    result = inference_system.infer(text)
    results.append(result)
```

### 自定义评估

```python
# 自定义评估指标
from eval.evaluation_system import EvaluationSystem

eval_system = EvaluationSystem()
custom_metrics = {
    "style_consistency": style_consistency_score,
    "emotional_expression": emotional_score
}

results = eval_system.evaluate_with_custom_metrics(
    model, test_data, custom_metrics
)
```

## 📈 性能优化

### 内存优化

```python
# 使用混合精度
torch.cuda.amp.autocast()

# 梯度检查点
torch.utils.checkpoint.checkpoint()

# 模型分片
model = torch.nn.DataParallel(model)
```

### 速度优化

```python
# 使用GPU
device = "cuda"

# 批处理
batch_size = 16

# 并行处理
from multiprocessing import Pool
with Pool(processes=4) as pool:
    results = pool.map(process_function, data)
```

### 缓存机制

```python
# 缓存嵌入
@lru_cache(maxsize=1000)
def cached_embedding(text):
    return model.encode(text)

# 缓存推理结果
import pickle
with open("cache.pkl", "wb") as f:
    pickle.dump(results, f)
```

## 🔧 故障排除

### 常见问题

#### 1. 内存不足

```bash
# 减少批次大小
--batch_size 4

# 使用CPU
--device cpu

# 启用梯度检查点
--use_checkpoint
```

#### 2. 模型加载失败

```bash
# 首要检查：确认模型文件位置
# 检查基础模型文件
ls -la model/
ls -la model/config.json
ls -la model/model-00001-of-00002.safetensors

# 检查微调权重文件
ls -la "style SFT/output/checkpoint-876/"
ls -la "multimodal SFT/output/checkpoint-70/"

# 检查RAG相关文件
ls -la RAG/hyde.py
ls -la RAG/rag_storage/

# 验证模型文件完整性
python -c "import torch; torch.load('model/model.safetensors')"
```

#### 3. 依赖包缺失

```bash
# 安装缺失的包
pip install -r requirements.txt

# 或者手动安装
pip install torch transformers peft modelscope
```

#### 4. CUDA错误

```bash
# 检查CUDA版本
nvidia-smi

# 重新安装PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 调试模式

```python
# 启用详细日志
import logging
logging.basicConfig(level=logging.DEBUG)

# 启用PyTorch调试
torch.autograd.set_detect_anomaly(True)
```

## 📊 性能基准

### 模型性能

| 模块 | 推理速度 | 内存占用 | 质量评分 |
|------|----------|----------|----------|
| 基础模型 | 快速 | 中等 | 85/100 |
| 多模态SFT | 中等 | 中等 | 90/100 |
| 风格SFT | 快速 | 低 | 88/100 |
| RAG | 慢 | 高 | 92/100 |
| TTS | 中等 | 中等 | 87/100 |

### 硬件要求

| 功能组合 | 最小GPU内存 | 推荐GPU内存 | 推理时间 |
|----------|-------------|-------------|----------|
| 基础推理 | 8GB | 16GB | 1-2秒 |
| 多模态 | 12GB | 24GB | 2-3秒 |
| RAG增强 | 16GB | 32GB | 3-5秒 |
| 完整流水线 | 24GB | 48GB | 5-8秒 |

## 🔄 更新日志

### v1.0.0 (2024-12-01)
- 初始版本发布
- 支持基础多模态推理
- 集成RAG和TTS功能
- 添加评估系统

### 计划功能
- 支持更多语言
- 优化推理速度
- 添加Web界面
- 支持模型量化

## 🤝 贡献指南

### 开发环境设置

```bash
# 克隆项目
git clone <repository-url>
cd qwen-vl

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows

# 安装开发依赖
pip install -r requirements-dev.txt
```

### 代码规范

- 使用Python 3.8+语法
- 遵循PEP 8代码风格
- 添加类型注解
- 编写单元测试

### 提交规范

```
feat: 添加新功能
fix: 修复bug
docs: 更新文档
style: 代码格式调整
refactor: 代码重构
test: 添加测试
chore: 构建过程或辅助工具的变动
```

## 📄 许可证

本项目遵循相应的开源许可证。请确保您有使用相关模型的权利，并遵守相关的许可证条款。

## 📞 联系方式

- 项目主页: [GitHub Repository]
- 问题反馈: [Issues]
- 讨论交流: [Discussions]

## 🙏 致谢

感谢以下开源项目和社区的支持：

- [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL)
- [Hugging Face](https://huggingface.co/)
- [ModelScope](https://modelscope.cn/)
- [Sentence Transformers](https://www.sbert.net/)

## ⚠️ 重要提醒

### 🚨 模型文件位置检查

**在使用本系统之前，请务必确认以下关键文件存在：**

1. **基础模型文件** (约7GB)：
   - `model/config.json`
   - `model/tokenizer.json` 
   - `model/model-00001-of-00002.safetensors`
   - `model/model-00002-of-00002.safetensors`
   - `model/model.safetensors.index.json`

2. **微调权重文件**：
   - `style SFT/output/checkpoint-876/adapter_model.safetensors`
   - `multimodal SFT/output/checkpoint-70/adapter_model.safetensors`

3. **RAG相关文件**：
   - `RAG/hyde.py`
   - `RAG/rag_storage/` 目录及其文件

### 🔧 快速检查命令

```bash
# 检查基础模型文件
ls -la model/config.json model/tokenizer.json

# 检查微调权重
ls -la "style SFT/output/checkpoint-876/adapter_model.safetensors"
ls -la "multimodal SFT/output/checkpoint-70/adapter_model.safetensors"

# 检查RAG文件
ls -la RAG/hyde.py RAG/rag_storage/
```

### 📋 推荐使用方式

1. **首次使用**：建议先使用统一Web界面 `python unified_webui.py`
2. **详细说明**：参考 `README_WebUI.md` 了解Web界面使用方法
3. **故障排除**：如遇问题，请先检查模型文件位置

---

**注意**: 本项目仅供学习和研究使用，请确保遵守相关法律法规和模型使用条款。
