#!/usr/bin/env python3
"""
综合模型评估系统 - 简化运行脚本
支持不同的模型组合配置
"""

import subprocess
import sys
from pathlib import Path

def run_evaluation(config_name: str, **kwargs):
    """运行评估"""
    print(f"=== 运行评估: {config_name} ===")
    
    # 基础命令
    cmd = [sys.executable, "evaluation_system.py"]
    
    # 添加参数
    for key, value in kwargs.items():
        if isinstance(value, bool):
            if value:
                cmd.append(f"--{key}")
        elif isinstance(value, int):
            cmd.append(f"--{key}")
            cmd.append(str(value))
        elif value:
            cmd.append(f"--{key}")
    
    print(f"执行命令: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print("评估完成!")
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"评估失败: {e}")
        print(f"错误输出: {e.stderr}")
        return False

def main():
    """主函数"""
    print("=== 综合模型评估系统 ===")
    print("请选择评估配置:")
    print("1. 基础模型 (无微调)")
    print("2. 多模态SFT")
    print("3. 纯文本SFT")
    print("4. 多模态SFT + 纯文本SFT")
    print("5. 多模态SFT + 纯文本SFT + RAG")
    print("6. 自定义配置")
    
    choice = input("请输入选择 (1-6): ").strip()
    
    configs = {
        "1": {
            "name": "基础模型",
            "kwargs": {}
        },
        "2": {
            "name": "多模态SFT",
            "kwargs": {"use_multimodal_sft": True}
        },
        "3": {
            "name": "纯文本SFT", 
            "kwargs": {"use_style_sft": True}
        },
        "4": {
            "name": "多模态SFT + 纯文本SFT",
            "kwargs": {"use_multimodal_sft": True, "use_style_sft": True}
        },
        "5": {
            "name": "多模态SFT + 纯文本SFT + RAG",
            "kwargs": {"use_multimodal_sft": True, "use_style_sft": True, "use_rag": True}
        },
        "6": {
            "name": "自定义配置",
            "kwargs": {}
        }
    }
    
    if choice not in configs:
        print("无效选择!")
        return
    
    config = configs[choice]
    
    if choice == "6":
        # 自定义配置
        print("\n自定义配置:")
        config["kwargs"]["use_multimodal_sft"] = input("使用多模态SFT? (y/n): ").lower() == 'y'
        config["kwargs"]["use_style_sft"] = input("使用纯文本SFT? (y/n): ").lower() == 'y'
        config["kwargs"]["use_rag"] = input("使用RAG? (y/n): ").lower() == 'y'
        
        num_samples = input("测试样本数量 (默认10): ").strip()
        if num_samples:
            config["kwargs"]["num_samples"] = int(num_samples)
    
    # 运行评估
    success = run_evaluation(config["name"], **config["kwargs"])
    
    if success:
        print(f"\n✅ {config['name']} 评估完成!")
        print("请查看生成的评估结果文件和HTML报告。")
    else:
        print(f"\n❌ {config['name']} 评估失败!")

if __name__ == "__main__":
    main()
