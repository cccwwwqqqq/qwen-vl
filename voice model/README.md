# 语音模型 (Voice Model)

## 概述

语音模型模块实现了文本转语音（TTS）功能，包含生成模型和扩散模型两种语音合成方法。支持高质量的语音生成和多种语音风格。

## 功能特性

- **双模型架构**: 生成模型 + 扩散模型
- **高质量语音**: 生成自然流畅的语音
- **多种风格**: 支持不同语音风格和情感
- **实时合成**: 支持实时文本转语音
- **批量处理**: 支持批量文本处理

## 文件结构

```
voice model/
├── generator model/         # 生成模型目录
│   ├── G_29600.pth         # 生成模型权重
│   └── config.json         # 生成模型配置
├── diffusion model/         # 扩散模型目录
│   ├── model_8000.pt       # 扩散模型权重
│   └── config.yaml         # 扩散模型配置
├── discriminator model/     # 判别器模型目录
│   ├── D_29600.pth         # 判别器模型权重
│   └── config.json         # 判别器模型配置
├── demo_tts.py             # TTS演示脚本
├── text_to_speech.py       # 主要TTS实现
├── demo_*.wav              # 演示音频文件
├── output_diffusion.wav    # 扩散模型输出
└── README.md              # 本说明文件
```

## 安装依赖

```bash
pip install torch torchaudio transformers librosa soundfile numpy pyyaml
```

## 使用方法

### 1. 基础TTS使用

```bash
# 运行TTS演示
python demo_tts.py

# 使用主要TTS脚本
python text_to_speech.py
```

### 2. Python代码使用

```python
from text_to_speech import TextToSpeech

# 创建TTS实例
tts = TextToSpeech(device="cuda")

# 生成语音
text = "你好，这是一个测试语音合成的文本。"
output_path = "output.wav"
tts.generate_speech(text, output_path)
```

### 3. 高级配置

```python
# 使用扩散模型
tts = TextToSpeech(device="cuda")
tts.generate_speech(
    text="测试文本",
    output_path="output.wav",
    use_diffusion=True,
    sample_rate=22050
)
```

## 模型架构

### 1. 生成模型 (Generator Model)

- **架构**: 基于Transformer的生成模型
- **输入**: 文本序列
- **输出**: 原始音频波形
- **特点**: 快速生成，质量稳定

### 2. 扩散模型 (Diffusion Model)

- **架构**: 基于扩散过程的生成模型
- **输入**: 文本序列 + 噪声
- **输出**: 高质量音频波形
- **特点**: 质量更高，生成较慢

### 3. 判别器模型 (Discriminator Model)

- **用途**: 用于对抗训练
- **功能**: 区分真实音频和生成音频
- **训练**: 与生成模型联合训练

## 配置参数

### 生成模型配置

```json
{
  "data": {
    "sampling_rate": 22050,
    "hop_length": 256,
    "win_length": 1024
  },
  "model": {
    "hidden_size": 512,
    "num_layers": 6,
    "num_heads": 8
  }
}
```

### 扩散模型配置

```yaml
data:
  sampling_rate: 22050
  hop_length: 256
  win_length: 1024

model:
  hidden_size: 512
  num_layers: 6
  diffusion_steps: 1000
  beta_start: 0.0001
  beta_end: 0.02
```

## 音频处理

### 1. 文本预处理

```python
def preprocess_text(text: str) -> str:
    """文本预处理"""
    # 去除特殊字符
    text = re.sub(r'[^\w\s\u4e00-\u9fff]', '', text)
    # 标准化空白字符
    text = re.sub(r'\s+', ' ', text.strip())
    return text
```

### 2. 音素转换

```python
def text_to_phonemes(text: str) -> List[int]:
    """文本转音素序列"""
    # 简单的字符到ID映射
    return [ord(c) for c in text if c.strip()]
```

### 3. 音频后处理

```python
def postprocess_audio(audio_tensor: torch.Tensor) -> np.ndarray:
    """音频后处理"""
    # 转换为numpy数组
    audio_np = audio_tensor.squeeze().cpu().numpy()
    # 归一化
    audio_np = np.clip(audio_np, -1.0, 1.0)
    return audio_np
```

## 性能优化

### 1. 内存优化

```python
# 使用混合精度
torch.cuda.amp.autocast()

# 梯度检查点
torch.utils.checkpoint.checkpoint()

# 模型分片
model = torch.nn.DataParallel(model)
```

### 2. 速度优化

```python
# 批处理
batch_texts = ["文本1", "文本2", "文本3"]
batch_outputs = tts.generate_batch(batch_texts)

# 缓存
@torch.jit.script
def cached_inference(text):
    return model(text)
```

### 3. 质量优化

```python
# 使用扩散模型
use_diffusion = True

# 调整生成参数
generation_config = {
    "temperature": 0.8,
    "top_p": 0.9,
    "repetition_penalty": 1.1
}
```

## 常见问题

### 1. 音频质量不佳

```python
# 使用扩散模型
tts.generate_speech(text, output_path, use_diffusion=True)

# 调整采样率
sample_rate = 44100

# 增加生成步数
diffusion_steps = 2000
```

### 2. 生成速度慢

```python
# 使用生成模型
tts.generate_speech(text, output_path, use_diffusion=False)

# 减少扩散步数
diffusion_steps = 100

# 使用批处理
batch_size = 4
```

### 3. 内存不足

```python
# 使用CPU
tts = TextToSpeech(device="cpu")

# 减少批次大小
batch_size = 1

# 使用梯度检查点
use_checkpoint = True
```

## 评估指标

- **音频质量**: 主观听感评估
- **生成速度**: 每秒生成的音频长度
- **内存使用**: 模型和中间结果的内存占用
- **稳定性**: 长时间运行的稳定性

## 扩展开发

### 1. 自定义模型

```python
class CustomTTSModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        # 自定义模型架构
        pass
    
    def forward(self, text, **kwargs):
        # 自定义前向传播
        pass
```

### 2. 多说话人支持

```python
# 添加说话人ID
speaker_id = "speaker_001"
tts.generate_speech(text, output_path, speaker_id=speaker_id)
```

### 3. 情感控制

```python
# 添加情感参数
emotion = "happy"
tts.generate_speech(text, output_path, emotion=emotion)
```

## 应用场景

- **语音助手**: 智能语音助手
- **有声读物**: 自动生成有声内容
- **游戏配音**: 游戏角色语音
- **教育应用**: 语言学习工具
- **无障碍服务**: 视障人士辅助

## 演示文件

项目包含多个演示音频文件：

- `demo_generator_1.wav` - 生成模型示例1
- `demo_generator_2.wav` - 生成模型示例2
- `demo_generator_3.wav` - 生成模型示例3
- `demo_generator_4.wav` - 生成模型示例4
- `demo_diffusion_1.wav` - 扩散模型示例1
- `demo_diffusion_2.wav` - 扩散模型示例2
- `demo_diffusion_3.wav` - 扩散模型示例3
- `demo_diffusion_4.wav` - 扩散模型示例4

## 许可证

本项目遵循相应的开源许可证。
