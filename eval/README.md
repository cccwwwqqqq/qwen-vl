# 综合模型评估系统

这是一个全面的模型评估体系，用于验证模型的高仿真生成能力。

## 评估指标

### 1. 困惑度 (Perplexity)
- **目的**: 评估生成文本的语言流畅度
- **指标**: 困惑度越低，文本越流畅
- **权重**: 30%

### 2. 文体特征相似度 (Style Similarity)
- **目的**: 评估生成文本与目标文风的相似程度
- **方法**: 使用TF-IDF特征和余弦相似度
- **权重**: 40%

### 3. CLIP Score
- **目的**: 评估图像与生成文本的相关性
- **方法**: 使用CLIP模型计算图像-文本相似度
- **权重**: 30%

## 模型组合选项

系统支持以下模型组合：

1. **基础模型** - 无微调的原模型
2. **多模态SFT** - 仅使用多模态SFT权重
3. **纯文本SFT** - 仅使用纯文本SFT权重
4. **多模态SFT + 纯文本SFT** - 组合两种权重
5. **多模态SFT + 纯文本SFT + RAG** - 完整组合

## 使用方法

### 方法1: 使用简化脚本（推荐）

```bash
python run_evaluation.py
```

然后按照提示选择评估配置。

### 方法2: 直接使用命令行

```bash
# 基础模型评估
python evaluation_system.py --num_samples 10

# 多模态SFT评估
python evaluation_system.py --use_multimodal_sft --num_samples 10

# 纯文本SFT评估
python evaluation_system.py --use_style_sft --num_samples 10

# 组合评估
python evaluation_system.py --use_multimodal_sft --use_style_sft --num_samples 10

# 完整评估（包含RAG）
python evaluation_system.py --use_multimodal_sft --use_style_sft --use_rag --num_samples 10
```

### 方法4: 生成面试演示汇总（推荐）

在完成多组评估后，运行以下命令自动生成排名表和面试讲解稿：

```bash
python build_interview_report.py --search_root .. --top_n 10
```

输出文件：

- `eval/interview_pack/metrics_summary.csv`：可直接粘贴到表格软件做图
- `eval/interview_pack/interview_summary.md`：面试讲解用的一页总结

### 方法3: 自定义评估指标

```bash
# 只评估困惑度
python evaluation_system.py --use_multimodal_sft --evaluate_perplexity --num_samples 10

# 只评估CLIP Score
python evaluation_system.py --use_multimodal_sft --evaluate_clip_score --num_samples 10

# 评估多个指标
python evaluation_system.py --use_multimodal_sft --evaluate_perplexity --evaluate_clip_score --num_samples 10
```

## 命令行参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--use_multimodal_sft` | flag | False | 使用多模态SFT权重 |
| `--use_style_sft` | flag | False | 使用纯文本SFT权重 |
| `--use_rag` | flag | False | 使用RAG增强 |
| `--num_samples` | int | 10 | 测试样本数量 |
| `--evaluate_perplexity` | flag | True | 评估困惑度 |
| `--evaluate_style_similarity` | flag | True | 评估文体相似度 |
| `--evaluate_clip_score` | flag | True | 评估CLIP Score |

## 输出文件

评估完成后会生成以下文件：

1. **JSON结果文件**: `evaluation_results_YYYYMMDD_HHMMSS.json`
   - 包含详细的评估结果和配置信息

2. **HTML报告**: `evaluation_report_YYYYMMDD_HHMMSS.html`
   - 可视化的评估报告，包含各项指标和综合评分

## 依赖安装

```bash
pip install torch transformers modelscope peft
pip install clip-by-openai
pip install jieba scikit-learn
pip install matplotlib seaborn
pip install pillow tqdm
pip install sentence-transformers
```

## 目录结构

```
├── evaluation_system.py      # 主评估系统
├── run_evaluation.py         # 简化运行脚本
├── README_evaluation.md      # 使用说明
├── model/                    # 基础模型
├── multimodal SFT/           # 多模态SFT训练结果
├── style SFT/               # 纯文本SFT训练结果
├── RAG/                     # RAG相关文件
└── images/                  # 测试图像
```

## 评估结果解读

### 综合评分 (Overall Score)
- **0.8-1.0**: 优秀，接近人类水平
- **0.6-0.8**: 良好，有明显改进
- **0.4-0.6**: 一般，需要进一步优化
- **0.0-0.4**: 较差，需要重新训练

### 各项指标
- **困惑度**: 越低越好，建议 < 50
- **文体相似度**: 越高越好，建议 > 0.7
- **CLIP Score**: 越高越好，建议 > 0.6

## 注意事项

1. **GPU内存**: 评估需要较大的GPU内存，建议使用至少16GB显存
2. **模型路径**: 确保所有模型路径正确
3. **图像文件**: 确保images目录中有足够的测试图像
4. **依赖版本**: 建议使用最新版本的依赖库

## 故障排除

### 常见问题

1. **CUDA内存不足**
   - 减少 `num_samples` 数量
   - 使用CPU模式（修改device设置）

2. **模型加载失败**
   - 检查模型路径是否正确
   - 确认checkpoint文件存在

3. **CLIP Score计算错误**
   - 检查图像文件格式
   - 确认图像路径正确

4. **依赖库版本冲突**
   - 创建新的虚拟环境
   - 重新安装依赖

## 扩展功能

系统支持以下扩展：

1. **自定义评估指标**: 在 `ComprehensiveEvaluator` 类中添加新方法
2. **自定义权重**: 修改 `_calculate_comprehensive_score` 方法中的权重
3. **批量评估**: 修改脚本支持批量评估多个模型配置
4. **可视化增强**: 添加更多图表和可视化功能

## 联系支持

如有问题或建议，请提交Issue或联系开发团队。
