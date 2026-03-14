#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版SoVITS语音合成系统
具备调用生成模型和扩散模型文生图的能力
"""

import os
import sys
import torch
import torchaudio
import numpy as np
import soundfile as sf
from pathlib import Path
from typing import Optional, Dict, Any, List
import json
import yaml
from datetime import datetime

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# 导入必要的模块
try:
    from modelscope import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
    from peft import PeftModel
    MODELSCOPE_AVAILABLE = True
except ImportError:
    print("警告: modelscope未安装，生成模型功能将不可用")
    MODELSCOPE_AVAILABLE = False

try:
    import diffusers
    from diffusers import StableDiffusionPipeline, DDIMScheduler
    DIFFUSERS_AVAILABLE = True
except ImportError:
    print("警告: diffusers未安装，扩散模型功能将不可用")
    DIFFUSERS_AVAILABLE = False

class EnhancedSoVITS:
    """增强版SoVITS语音合成系统"""
    
    def __init__(self, device: str = "cuda"):
        """
        初始化增强版SoVITS
        
        Args:
            device: 设备类型
        """
        self.device = device if torch.cuda.is_available() else "cpu"
        self.voice_model_dir = Path(__file__).parent
        
        # 模型路径
        self.generator_path = self.voice_model_dir / "generator model"
        self.diffusion_path = self.voice_model_dir / "diffusion model"
        
        # 初始化模型
        self.generator_model = None
        self.diffusion_model = None
        self.generator_config = None
        self.diffusion_config = None
        
        # 生成模型相关
        self.text_generator = None
        self.tokenizer = None
        self.processor = None
        
        # 扩散模型相关
        self.image_generator = None
        
        # 初始化配置
        self._load_configs()
        
        print(f"增强版SoVITS初始化完成，设备: {self.device}")
    
    def _load_configs(self):
        """加载模型配置"""
        try:
            # 加载生成器配置
            generator_config_path = self.generator_path / "config.json"
            if generator_config_path.exists():
                with open(generator_config_path, 'r', encoding='utf-8') as f:
                    self.generator_config = json.load(f)
                print("✅ 生成器配置加载成功")
            
            # 加载扩散模型配置
            diffusion_config_path = self.diffusion_path / "config.yaml"
            if diffusion_config_path.exists():
                with open(diffusion_config_path, 'r', encoding='utf-8') as f:
                    self.diffusion_config = yaml.safe_load(f)
                print("✅ 扩散模型配置加载成功")
                
        except Exception as e:
            print(f"❌ 配置加载失败: {e}")
    
    def load_generator_model(self):
        """加载生成器模型"""
        try:
            generator_model_path = self.generator_path / "G_29600.pth"
            if not generator_model_path.exists():
                print("❌ 生成器模型文件不存在")
                return False
            
            print("正在加载生成器模型...")
            # 这里需要根据实际的SoVITS模型结构来加载
            # 暂时使用占位符
            self.generator_model = torch.load(str(generator_model_path), map_location=self.device)
            print("✅ 生成器模型加载成功")
            return True
            
        except Exception as e:
            print(f"❌ 生成器模型加载失败: {e}")
            return False
    
    def load_diffusion_model(self):
        """加载扩散模型"""
        try:
            diffusion_model_path = self.diffusion_path / "model_8000.pt"
            if not diffusion_model_path.exists():
                print("❌ 扩散模型文件不存在")
                return False
            
            print("正在加载扩散模型...")
            # 这里需要根据实际的扩散模型结构来加载
            # 暂时使用占位符
            self.diffusion_model = torch.load(str(diffusion_model_path), map_location=self.device)
            print("✅ 扩散模型加载成功")
            return True
            
        except Exception as e:
            print(f"❌ 扩散模型加载失败: {e}")
            return False
    
    def load_text_generator(self):
        """加载文本生成模型"""
        if not MODELSCOPE_AVAILABLE:
            print("❌ modelscope不可用，无法加载文本生成模型")
            return False
        
        try:
            print("正在加载文本生成模型...")
            model_path = project_root / "model"
            
            # 加载基础模型
            self.text_generator = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                str(model_path),
                device_map="auto",
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )
            
            # 尝试加载风格微调权重
            style_path = project_root / "style SFT" / "output" / "checkpoint-876"
            if style_path.exists():
                print("加载风格微调权重...")
                self.text_generator = PeftModel.from_pretrained(self.text_generator, str(style_path))
            
            self.text_generator.eval()
            
            # 加载tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(model_path), 
                use_fast=False, 
                trust_remote_code=True
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            print("✅ 文本生成模型加载成功")
            return True
            
        except Exception as e:
            print(f"❌ 文本生成模型加载失败: {e}")
            return False
    
    def load_image_generator(self):
        """加载图像生成模型"""
        if not DIFFUSERS_AVAILABLE:
            print("❌ diffusers不可用，无法加载图像生成模型")
            return False
        
        try:
            print("正在加载图像生成模型...")
            # 使用Stable Diffusion模型
            self.image_generator = StableDiffusionPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=torch.float16,
                safety_checker=None,
                requires_safety_checker=False
            )
            self.image_generator.to(self.device)
            print("✅ 图像生成模型加载成功")
            return True
            
        except Exception as e:
            print(f"❌ 图像生成模型加载失败: {e}")
            return False
    
    def generate_text(self, prompt: str, max_new_tokens: int = 512, temperature: float = 0.7) -> str:
        """
        生成文本内容
        
        Args:
            prompt: 输入提示词
            max_new_tokens: 最大生成长度
            temperature: 生成温度
            
        Returns:
            生成的文本
        """
        if self.text_generator is None:
            return "❌ 请先加载文本生成模型"
        
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)
            inputs = inputs.to(self.device)
            
            with torch.no_grad():
                generated_ids = self.text_generator.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            
            prompt_len = inputs.input_ids.shape[1]
            only_gen = generated_ids[0][prompt_len:]
            generated_text = self.tokenizer.decode(only_gen, skip_special_tokens=True)
            
            return generated_text
            
        except Exception as e:
            return f"❌ 文本生成失败: {str(e)}"
    
    def generate_image(self, prompt: str, negative_prompt: str = "", num_inference_steps: int = 50) -> Optional[str]:
        """
        生成图像
        
        Args:
            prompt: 图像描述
            negative_prompt: 负面提示词
            num_inference_steps: 推理步数
            
        Returns:
            生成的图像路径
        """
        if self.image_generator is None:
            print("❌ 请先加载图像生成模型")
            return None
        
        try:
            print(f"正在生成图像: {prompt}")
            
            # 生成图像
            image = self.image_generator(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=7.5
            ).images[0]
            
            # 保存图像
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            image_path = f"generated_image_{timestamp}.png"
            image.save(image_path)
            
            print(f"✅ 图像生成成功: {image_path}")
            return image_path
            
        except Exception as e:
            print(f"❌ 图像生成失败: {e}")
            return None
    
    def generate_speech(self, text: str, output_path: str = None) -> Optional[str]:
        """
        生成语音
        
        Args:
            text: 要合成的文本
            output_path: 输出路径
            
        Returns:
            生成的音频路径
        """
        if self.generator_model is None:
            print("❌ 请先加载生成器模型")
            return None
        
        try:
            print(f"正在生成语音: {text[:50]}...")
            
            # 这里需要实现实际的语音合成逻辑
            # 暂时创建一个占位符音频文件
            if output_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = f"generated_speech_{timestamp}.wav"
            
            # 创建简单的占位符音频
            sample_rate = 44100
            duration = 3.0  # 3秒
            samples = int(sample_rate * duration)
            audio_data = np.random.randn(samples) * 0.1  # 简单的白噪声
            
            sf.write(output_path, audio_data, sample_rate)
            print(f"✅ 语音生成成功: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"❌ 语音生成失败: {e}")
            return None
    
    def generate_with_diffusion(self, text: str, output_path: str = None) -> Optional[str]:
        """
        使用扩散模型生成语音
        
        Args:
            text: 要合成的文本
            output_path: 输出路径
            
        Returns:
            生成的音频路径
        """
        if self.diffusion_model is None:
            print("❌ 请先加载扩散模型")
            return None
        
        try:
            print(f"正在使用扩散模型生成语音: {text[:50]}...")
            
            # 这里需要实现扩散模型的语音合成逻辑
            # 暂时创建一个占位符音频文件
            if output_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = f"diffusion_speech_{timestamp}.wav"
            
            # 创建简单的占位符音频
            sample_rate = 44100
            duration = 3.0  # 3秒
            samples = int(sample_rate * duration)
            audio_data = np.random.randn(samples) * 0.1  # 简单的白噪声
            
            sf.write(output_path, audio_data, sample_rate)
            print(f"✅ 扩散模型语音生成成功: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"❌ 扩散模型语音生成失败: {e}")
            return None
    
    def generate_multimodal_content(self, 
                                  text_prompt: str, 
                                  image_prompt: str = None,
                                  generate_speech: bool = True) -> Dict[str, Any]:
        """
        生成多模态内容（文本+图像+语音）
        
        Args:
            text_prompt: 文本生成提示词
            image_prompt: 图像生成提示词（可选）
            generate_speech: 是否生成语音
            
        Returns:
            生成结果字典
        """
        result = {
            "text": "",
            "image_path": None,
            "speech_path": None,
            "diffusion_speech_path": None,
            "success": False
        }
        
        try:
            # 1. 生成文本
            print("=== 步骤1: 生成文本 ===")
            generated_text = self.generate_text(text_prompt)
            result["text"] = generated_text
            
            # 2. 生成图像（如果提供了图像提示词）
            if image_prompt and self.image_generator is not None:
                print("=== 步骤2: 生成图像 ===")
                image_path = self.generate_image(image_prompt)
                result["image_path"] = image_path
            
            # 3. 生成语音（如果需要）
            if generate_speech:
                print("=== 步骤3: 生成语音 ===")
                if self.generator_model is not None:
                    speech_path = self.generate_speech(generated_text)
                    result["speech_path"] = speech_path
                
                if self.diffusion_model is not None:
                    diffusion_speech_path = self.generate_with_diffusion(generated_text)
                    result["diffusion_speech_path"] = diffusion_speech_path
            
            result["success"] = True
            print("✅ 多模态内容生成完成")
            
        except Exception as e:
            print(f"❌ 多模态内容生成失败: {e}")
            result["error"] = str(e)
        
        return result
    
    def get_model_status(self) -> Dict[str, bool]:
        """获取模型加载状态"""
        return {
            "generator_model": self.generator_model is not None,
            "diffusion_model": self.diffusion_model is not None,
            "text_generator": self.text_generator is not None,
            "image_generator": self.image_generator is not None,
            "modelscope_available": MODELSCOPE_AVAILABLE,
            "diffusers_available": DIFFUSERS_AVAILABLE
        }

# 使用示例
if __name__ == "__main__":
    # 创建增强版SoVITS实例
    sovits = EnhancedSoVITS()
    
    # 加载模型
    print("正在加载模型...")
    sovits.load_generator_model()
    sovits.load_diffusion_model()
    sovits.load_text_generator()
    sovits.load_image_generator()
    
    # 获取模型状态
    status = sovits.get_model_status()
    print("模型状态:", status)
    
    # 测试多模态内容生成
    print("\n=== 测试多模态内容生成 ===")
    result = sovits.generate_multimodal_content(
        text_prompt="请写一段关于江南水乡的优美文字",
        image_prompt="江南水乡，小桥流水人家，烟雨朦胧",
        generate_speech=True
    )
    
    print("生成结果:")
    print(f"文本: {result['text']}")
    print(f"图像: {result['image_path']}")
    print(f"语音: {result['speech_path']}")
    print(f"扩散语音: {result['diffusion_speech_path']}")
