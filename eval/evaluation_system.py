import os
import json
import torch
import numpy as np
import random
from typing import Dict, List, Tuple
from datetime import datetime
import argparse
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import jieba
import re
from transformers import AutoTokenizer, AutoModel
from modelscope import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
from qwen_vl_utils import process_vision_info
try:
    import open_clip
    clip = open_clip
except ImportError:
    try:
        import clip
    except ImportError:
        print("警告: CLIP库未安装，将跳过CLIP Score计算")
        clip = None
from PIL import Image
from tqdm import tqdm

class ComprehensiveEvaluator:
    """综合评估体系"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.results = {}
        self.rag_retriever = None
        self.hyde_retrieve_and_combine = None
        self.rag_hypothesis_instruction = (
            "请仔细观察图片，先给出可见事实描述，再生成一段用于检索知识库的简短假设文档。"
        )
        self._init_models()
        
    def _init_models(self):
        """初始化各种评估模型"""
        print("正在初始化评估模型...")
        
        repo_root = Path(__file__).parent.parent
        model_path = repo_root / "model"
        
        # 1. 语言模型（用于困惑度计算）
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), 
            use_fast=False, 
            trust_remote_code=True
        )
        self.lm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_path),
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )
        
        # 2. 多模态模型（用于CLIP Score）
        if clip is not None:
            try:
                if hasattr(clip, "create_model_and_transforms"):
                    # open_clip加载方式
                    self.clip_model, self.clip_preprocess, _ = clip.create_model_and_transforms(
                        "ViT-B-32", pretrained="laion2b_s34b_b79k", device=self.device
                    )
                    self.clip_model.to(self.device)
                    self.clip_model.eval()
                elif hasattr(clip, "load"):
                    # clip库加载方式
                    self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
                else:
                    print("警告: 未识别的CLIP库版本，跳过CLIP Score计算")
                    self.clip_model = None
                    self.clip_preprocess = None
            except Exception as e:
                print(f"警告: CLIP模型加载失败: {e}")
                self.clip_model = None
                self.clip_preprocess = None
        else:
            self.clip_model = None
            self.clip_preprocess = None
        
        # 3. 文本编码器（用于文体特征相似度）
        self.text_encoder = AutoModel.from_pretrained("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        self.text_encoder.to(self.device)
        
        # 4. 目标模型（被评估的模型）
        self._load_target_model()

        # 5. 可选RAG组件
        if self.config.get("use_rag", False):
            try:
                rag_dir = Path(__file__).parent.parent / "RAG"
                import sys

                sys.path.append(str(rag_dir))
                from hyde import load_retriever, hyde_retrieve_and_combine

                self.rag_retriever = load_retriever(str(rag_dir), top_k=3)
                self.hyde_retrieve_and_combine = hyde_retrieve_and_combine
                print("RAG评估组件已加载。")
            except Exception as e:
                print(f"警告: RAG组件加载失败，将回退到非RAG评估: {e}")
                self.rag_retriever = None
                self.hyde_retrieve_and_combine = None
        
    def _load_target_model(self):
        """加载目标模型（根据配置组合不同的LoRA权重）"""
        repo_root = Path(__file__).parent.parent
        model_path = repo_root / "model"
        
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_path),
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        
        if self.config.get("use_multimodal_sft", False):
            print("加载多模态SFT LoRA权重...")
            multimodal_path = repo_root / "multimodal SFT" / "output" / "checkpoint-70"
            base_model = PeftModel.from_pretrained(base_model, str(multimodal_path))
            
        if self.config.get("use_style_sft", False):
            print("加载纯文本SFT LoRA权重...")
            style_path = repo_root / "style SFT" / "output" / "checkpoint-876"
            base_model = PeftModel.from_pretrained(base_model, str(style_path))
            
        self.target_model = base_model
        self.target_model.eval()
        self.target_processor = AutoProcessor.from_pretrained(str(model_path), max_pixels=640*28*28)
    
    def calculate_perplexity(self, texts: List[str]) -> Dict:
        """计算困惑度"""
        print("计算困惑度...")
        perplexities = []
        
        for text in tqdm(texts, desc="困惑度计算"):
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            inputs = inputs.to(self.device)
            
            with torch.no_grad():
                outputs = self.lm_model(**inputs, labels=inputs["input_ids"])
                loss = outputs.loss
                perplexity = torch.exp(loss).item()
                perplexities.append(perplexity)
        
        return {
            "mean_perplexity": np.mean(perplexities),
            "std_perplexity": np.std(perplexities),
            "perplexities": perplexities
        }
    
    def calculate_style_similarity(self, generated_texts: List[str], reference_texts: List[str]) -> Dict:
        """计算文体特征相似度"""
        print("计算文体特征相似度...")
        
        def preprocess_text(text):
            text = re.sub(r'[^\u4e00-\u9fff]', '', text)
            return ' '.join(jieba.cut(text))
        
        processed_gen = [preprocess_text(text) for text in generated_texts]
        processed_ref = [preprocess_text(text) for text in reference_texts]
        
        vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        gen_features = vectorizer.fit_transform(processed_gen)
        ref_features = vectorizer.transform(processed_ref)
        
        similarities = []
        for i in range(len(generated_texts)):
            sim = cosine_similarity(gen_features[i:i+1], ref_features[i:i+1])[0][0]
            similarities.append(sim)
        
        return {
            "mean_similarity": np.mean(similarities),
            "std_similarity": np.std(similarities),
            "similarities": similarities
        }
    
    def calculate_clip_score(self, images: List[str], texts: List[str]) -> Dict:
        """计算CLIP Score"""
        if self.clip_model is None:
            print("警告: CLIP模型未加载，跳过CLIP Score计算")
            return {
                "mean_clip_score": 0.0,
                "std_clip_score": 0.0,
                "clip_scores": [0.0] * len(images)
            }
        
        print("计算CLIP Score...")
        clip_scores = []
        
        for img_path, text in tqdm(zip(images, texts), desc="CLIP Score计算", total=len(images)):
            try:
                image = Image.open(img_path).convert('RGB')
                image_input = self.clip_preprocess(image).unsqueeze(0).to(self.device)
                
                if hasattr(clip, "tokenize"):
                    text_input = clip.tokenize([text]).to(self.device)
                else:
                    from open_clip import tokenize
                    text_input = tokenize([text]).to(self.device)
                
                with torch.no_grad():
                    image_features = self.clip_model.encode_image(image_input)
                    text_features = self.clip_model.encode_text(text_input)
                    
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                    
                    similarity = (image_features @ text_features.T).item()
                    clip_scores.append(similarity)
                    
            except Exception as e:
                print(f"CLIP Score计算错误: {e}")
                clip_scores.append(0.0)
        
        return {
            "mean_clip_score": np.mean(clip_scores),
            "std_clip_score": np.std(clip_scores),
            "clip_scores": clip_scores
        }
    
    def generate_test_samples(self, num_samples: int = 1) -> Tuple[List[str], List[str], List[str]]:
        """生成测试样本"""
        print(f"从多模态SFT数据中获取 {num_samples} 个测试样本...")

        repo_root = Path(__file__).parent.parent
        test_path = repo_root / "multimodal SFT" / "data" / "test.json"
        train_path = repo_root / "multimodal SFT" / "data" / "train.json"
        data_path = test_path if test_path.exists() else train_path

        if not data_path.exists():
            raise FileNotFoundError(f"未找到评估数据: {data_path}")

        with open(data_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)
        if not dataset:
            raise RuntimeError("评估数据为空。")

        sample_n = min(max(1, num_samples), len(dataset))
        sampled_data = random.sample(dataset, sample_n)

        generated_texts, reference_texts, image_paths = [], [], []
        for sample in sampled_data:
            user_message = sample["conversations"][0]["value"]
            reference_text = sample["conversations"][1]["value"]

            image_match = re.search(r"<\|vision_start\|>(.*?)<\|vision_end\|>", user_message)
            if not image_match:
                continue
            image_rel_path = image_match.group(1)
            image_path = str(repo_root / image_rel_path)
            if not os.path.exists(image_path):
                continue

            prompt = re.sub(r"<\|vision_start\|>.*?<\|vision_end\|>", "", user_message).strip()

            if self.config.get("use_rag", False) and self.rag_retriever and self.hyde_retrieve_and_combine:
                try:
                    final_output, _, _, _ = self.hyde_retrieve_and_combine(
                        self.rag_hypothesis_instruction,
                        prompt,
                        image_path,
                        self.target_model,
                        self.target_processor,
                        self.rag_retriever,
                        top_k=3,
                    )
                    output_text = final_output
                except Exception as e:
                    print(f"警告: RAG生成失败，回退普通生成: {e}")
                    output_text = ""
            else:
                output_text = ""

            if not output_text:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image_path},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
                text = self.target_processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = self.target_processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )
                model_device = next(self.target_model.parameters()).device
                inputs = inputs.to(model_device)
                with torch.no_grad():
                    generated_ids = self.target_model.generate(**inputs, max_new_tokens=512)
                generated_ids_trimmed = [
                    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                output_text = self.target_processor.batch_decode(
                    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )[0]

            generated_texts.append(output_text)
            reference_texts.append(reference_text)
            image_paths.append(image_path)

        if not generated_texts:
            raise RuntimeError("没有生成有效评估样本，请检查图片路径与数据格式。")
        return generated_texts, reference_texts, image_paths
    
    def run_evaluation(self) -> Dict:
        print("开始综合评估...")
        generated_texts, reference_texts, image_paths = self.generate_test_samples(
            self.config.get("num_samples", 10)
        )
        
        if self.config.get("evaluate_perplexity", True):
            self.results["perplexity"] = self.calculate_perplexity(generated_texts)
        if self.config.get("evaluate_style_similarity", True):
            self.results["style_similarity"] = self.calculate_style_similarity(generated_texts, reference_texts)
        if self.config.get("evaluate_clip_score", True):
            self.results["clip_score"] = self.calculate_clip_score(image_paths, generated_texts)
        
        self.results["comprehensive_score"] = self._calculate_comprehensive_score()
        return self.results
    
    def _calculate_comprehensive_score(self) -> Dict:
        scores = {}
        if "perplexity" in self.results:
            perplexity_score = max(0, 1 - self.results["perplexity"]["mean_perplexity"] / 100)
            scores["perplexity_score"] = perplexity_score
        if "style_similarity" in self.results:
            scores["style_similarity_score"] = self.results["style_similarity"]["mean_similarity"]
        if "clip_score" in self.results:
            clip_score = (self.results["clip_score"]["mean_clip_score"] + 1) / 2
            scores["clip_score"] = clip_score
        
        weights = {"perplexity_score":0.3,"style_similarity_score":0.4,"clip_score":0.3}
        total_score = sum(scores[k]*weights[k] for k in scores if k in weights)
        total_weight = sum(weights[k] for k in scores if k in weights)
        scores["overall_score"] = total_score / total_weight if total_weight>0 else 0
        return scores
    
    def save_results(self, output_path: str = None):
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # 根据模型配置生成文件名
            model_name = "base"
            if self.config.get("use_multimodal_sft", False):
                model_name = "multimodal_sft"
            if self.config.get("use_style_sft", False):
                model_name = "style_sft"
            if self.config.get("use_multimodal_sft", False) and self.config.get("use_style_sft", False):
                model_name = "combined_sft"
            if self.config.get("use_rag", False):
                model_name += "_rag"
            
            output_path = f"evaluation_results_{model_name}_{timestamp}.json"
        
        results_with_config = {
            "config": self.config,
            "results": self.results,
            "timestamp": datetime.now().isoformat()
        }
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results_with_config, f, ensure_ascii=False, indent=2)
        
        print(f"评估结果已保存到: {output_path}")
    
    def generate_report(self, output_path: str = None):
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # 根据模型配置生成文件名
            model_name = "base"
            if self.config.get("use_multimodal_sft", False):
                model_name = "multimodal_sft"
            if self.config.get("use_style_sft", False):
                model_name = "style_sft"
            if self.config.get("use_multimodal_sft", False) and self.config.get("use_style_sft", False):
                model_name = "combined_sft"
            if self.config.get("use_rag", False):
                model_name += "_rag"
            
            output_path = f"evaluation_report_{model_name}_{timestamp}.html"
        html_content = self._generate_html_report()
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        print(f"评估报告已保存到: {output_path}")
    
    def _generate_html_report(self) -> str:
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>模型评估报告</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
                .metric {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }}
                .score {{ font-size: 24px; font-weight: bold; color: #007bff; }}
                .config {{ background-color: #f8f9fa; padding: 10px; border-radius: 5px; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>综合模型评估报告</h1>
                <p>评估时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
            </div>
            <div class="config">
                <h2>评估配置</h2>
                <ul>
        """
        for key, value in self.config.items():
            html += f"<li><strong>{key}:</strong> {value}</li>"
        html += "</ul></div>"

        if "comprehensive_score" in self.results:
            overall_score = self.results["comprehensive_score"].get("overall_score", 0)
            html += f"<div class='metric'><h2>综合评分</h2><div class='score'>{overall_score:.3f}</div></div>"
        
        metrics = [
            ("困惑度评估", "perplexity", "mean_perplexity", "越低越好"),
            ("文体相似度", "style_similarity", "mean_similarity", "越高越好"),
            ("CLIP Score", "clip_score", "mean_clip_score", "越高越好")
        ]
        
        for metric_name, metric_key, value_key, description in metrics:
            if metric_key in self.results:
                value = self.results[metric_key].get(value_key, 0)
                html += f"<div class='metric'><h3>{metric_name}</h3><div class='score'>{value:.3f}</div><p>{description}</p></div>"
        
        html += "</body></html>"
        return html

def main():
    parser = argparse.ArgumentParser(description="综合模型评估系统")
    parser.add_argument("--use_multimodal_sft", action="store_true")
    parser.add_argument("--use_style_sft", action="store_true")
    parser.add_argument("--use_rag", action="store_true")
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--no_perplexity", action="store_true", help="关闭困惑度评估")
    parser.add_argument("--no_style_similarity", action="store_true", help="关闭文体相似度评估")
    parser.add_argument("--no_clip_score", action="store_true", help="关闭CLIP Score评估")
    
    args = parser.parse_args()
    
    config = {
        "use_multimodal_sft": args.use_multimodal_sft,
        "use_style_sft": args.use_style_sft,
        "use_rag": args.use_rag,
        "num_samples": args.num_samples,
        "evaluate_perplexity": not args.no_perplexity,
        "evaluate_style_similarity": not args.no_style_similarity,
        "evaluate_clip_score": not args.no_clip_score,
    }
    
    print("=== 综合模型评估系统 ===")
    print(f"配置: {config}")
    
    evaluator = ComprehensiveEvaluator(config)
    results = evaluator.run_evaluation()
    
    evaluator.save_results()
    evaluator.generate_report()
    
    print("\n=== 评估结果摘要 ===")
    if "comprehensive_score" in results:
        print(f"综合评分: {results['comprehensive_score'].get('overall_score',0):.3f}")
    for metric_name, metric_data in results.items():
        if metric_name != "comprehensive_score" and "mean_" in str(metric_data):
            for key, value in metric_data.items():
                if key.startswith("mean_"):
                    print(f"{metric_name} - {key}: {value:.3f}")

if __name__ == "__main__":
    main()
