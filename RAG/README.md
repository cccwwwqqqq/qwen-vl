# RAG (Retrieval-Augmented Generation)

## 概述

RAG模块实现了检索增强生成功能，通过从知识库中检索相关信息来增强模型的生成质量。本模块使用HyDE（Hypothetical Document Embeddings）方法，结合向量检索和文本生成。

## 功能特性

- **HyDE方法**: 使用假设文档嵌入进行检索
- **向量检索**: 基于语义相似度的文档检索
- **知识库构建**: 支持自定义知识库的构建和索引
- **多模态支持**: 支持图像和文本的联合检索

## 文件结构

```
RAG/
├── data/                    # 数据目录
│   └── 龙族.txt            # 知识库文本数据
├── rag_storage/             # RAG存储目录
│   ├── default__vector_store.json  # 默认向量存储
│   ├── docstore.json       # 文档存储
│   ├── graph_store.json    # 图存储
│   ├── image__vector_store.json    # 图像向量存储
│   └── index_store.json    # 索引存储
├── build_rag_index.py      # 构建RAG索引脚本
├── hyde.py                 # HyDE实现脚本
├── infer_with_rag.py       # RAG推理脚本
└── README.md              # 本说明文件
```

## 安装依赖

```bash
pip install torch transformers modelscope llama-index sentence-transformers
```

## 使用方法

### 1. 构建知识库索引

```bash
# 构建RAG索引
python build_rag_index.py
```

### 2. 使用RAG进行推理

```bash
# 使用RAG进行推理
python infer_with_rag.py
```

### 3. 自定义HyDE检索

```python
from hyde import load_model_and_processor, load_retriever, hyde_retrieve_and_combine

# 加载模型和检索器
model, processor = load_model_and_processor()
retriever = load_retriever("path/to/rag", top_k=3)

# 执行HyDE检索
final_output, retrieved_text, combined_text, hypothetical_doc = hyde_retrieve_and_combine(
    hypothesis_instruction, final_instruction, image_path, model, processor, retriever
)
```

## 核心组件

### 1. HyDE (Hypothetical Document Embeddings)

HyDE是一种先进的检索方法，通过以下步骤工作：

1. **生成假设文档**: 根据查询生成假设的相关文档
2. **向量化检索**: 将假设文档转换为向量进行检索
3. **真实文档检索**: 基于假设文档的语义找到真实的相关文档
4. **增强生成**: 将检索到的文档作为上下文进行最终生成

### 2. 向量存储

使用LlamaIndex进行向量存储管理：

- **文档存储**: 存储原始文档内容
- **向量存储**: 存储文档的向量表示
- **索引存储**: 存储检索索引信息

### 3. 检索器

支持多种检索策略：

- **语义检索**: 基于语义相似度
- **关键词检索**: 基于关键词匹配
- **混合检索**: 结合多种检索方法

## 数据格式

### 知识库数据格式

```txt
龙族.txt 示例内容：
路明非站在卡塞尔学院的门口，看着这座古老的建筑，心中充满了复杂的情感。
这里是他即将开始新生活的地方，也是他寻找真相的起点。
...
```

### 检索结果格式

```python
{
    "retrieved_documents": [
        {
            "content": "检索到的文档内容",
            "score": 0.85,
            "metadata": {...}
        }
    ],
    "hypothetical_doc": "生成的假设文档",
    "final_output": "最终生成的文本"
}
```

## 配置参数

### 检索参数

```python
retriever_config = {
    "top_k": 3,              # 检索文档数量
    "similarity_threshold": 0.7,  # 相似度阈值
    "chunk_size": 512,       # 文档分块大小
    "chunk_overlap": 50      # 分块重叠大小
}
```

### 模型参数

```python
model_config = {
    "max_new_tokens": 512,   # 最大生成长度
    "temperature": 0.7,      # 生成温度
    "do_sample": True,       # 是否采样
    "top_p": 0.9            # Top-p采样
}
```

## 工作流程

### 1. 知识库构建

```python
# 1. 加载文档
documents = load_documents("data/龙族.txt")

# 2. 文档分块
chunks = split_documents(documents, chunk_size=512)

# 3. 向量化
embeddings = embed_documents(chunks)

# 4. 构建索引
index = build_index(embeddings, chunks)

# 5. 保存索引
save_index(index, "rag_storage/")
```

### 2. HyDE检索流程

```python
# 1. 生成假设文档
hypothetical_doc = generate_hypothetical_doc(query, model)

# 2. 检索相关文档
retrieved_docs = retrieve_documents(hypothetical_doc, retriever)

# 3. 组合上下文
combined_context = combine_context(query, retrieved_docs)

# 4. 生成最终输出
final_output = generate_final_output(combined_context, model)
```

## 性能优化

### 检索优化

1. **索引优化**: 使用高效的向量索引（如HNSW）
2. **缓存机制**: 缓存常用查询的结果
3. **并行检索**: 支持多线程检索

### 生成优化

1. **上下文压缩**: 压缩长上下文
2. **流式生成**: 支持流式输出
3. **批处理**: 支持批量处理

## 常见问题

### 1. 检索质量不高

```python
# 调整检索参数
retriever_config = {
    "top_k": 5,              # 增加检索数量
    "similarity_threshold": 0.6,  # 降低相似度阈值
    "chunk_size": 256        # 减小分块大小
}
```

### 2. 生成速度慢

```python
# 优化生成参数
generation_config = {
    "max_new_tokens": 256,   # 减少生成长度
    "do_sample": False,      # 使用贪婪解码
    "num_beams": 1          # 使用单束搜索
}
```

### 3. 内存占用大

```python
# 内存优化
config = {
    "chunk_size": 256,       # 减小分块大小
    "batch_size": 1,         # 减小批次大小
    "use_cache": False       # 禁用缓存
}
```

## 评估指标

- **检索准确率**: 检索到的文档与查询的相关性
- **生成质量**: 最终生成文本的质量
- **响应时间**: 从查询到生成的时间
- **召回率**: 检索到相关文档的比例

## 扩展开发

### 自定义检索器

1. 实现自定义检索逻辑
2. 集成新的向量模型
3. 添加过滤和排序功能

### 多模态RAG

1. 支持图像检索
2. 实现跨模态检索
3. 集成视觉-语言模型

### 实时更新

1. 支持知识库实时更新
2. 增量索引构建
3. 版本管理

## 应用场景

- **问答系统**: 基于知识库的智能问答
- **文档检索**: 大规模文档的语义检索
- **内容生成**: 基于检索的内容生成
- **知识管理**: 企业知识库管理

## 许可证

本项目遵循相应的开源许可证。
