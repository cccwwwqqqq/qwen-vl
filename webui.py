import os
import sys
import torch
import gradio as gr
import asyncio
from pathlib import Path
from datetime import datetime
import json

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# 导入各个模块的推理功能
from modelscope import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from peft import PeftModel

# 尝试导入edge-tts
try:
    import edge_tts
    EDGE_TTS_AVAILABLE = True
except ImportError:
    print("警告: edge-tts未安装，语音朗读功能将不可用")
    print("请运行: pip install edge-tts")
    EDGE_TTS_AVAILABLE = False

# 全局变量存储模型
base_model = None
current_model = None  # 当前激活的模型（基础模型或带LoRA的模型）
tokenizer = None
processor = None

def load_base_model():
    """加载基础模型到显存"""
    global base_model, current_model, tokenizer, processor
    
    if base_model is None:
        print("正在加载基础模型到显存...")
        model_path = os.path.join(project_root, "model")
        
        # 加载基础模型
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        base_model.eval()
        
        # 加载tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # 加载processor
        processor = AutoProcessor.from_pretrained(model_path, max_pixels=640*28*28)
        
        # 设置当前模型为基础模型
        current_model = base_model
        
        print("基础模型加载完成！")
    
    return "基础模型已加载到显存！"

def load_style_weights():
    """加载小说风格训练权重，将基础模型与LoRA权重结合"""
    global base_model, current_model
    
    if base_model is None:
        return "请先加载基础模型！"
    
    try:
        print("正在加载小说风格训练权重...")
        style_output_path = os.path.join(project_root, "style SFT", "output", "checkpoint-876")
        
        # 将基础模型与LoRA权重结合
        peft_model = PeftModel.from_pretrained(base_model, style_output_path)
        peft_model.eval()
        
        # 更新当前模型
        current_model = peft_model
        
        print("小说风格训练权重加载完成！")
        return "小说风格训练权重已加载，当前使用风格微调模型！"
    except Exception as e:
        return f"加载风格权重失败: {str(e)}"

def load_multimodal_weights():
    """加载图文指令训练权重，将基础模型与LoRA权重结合"""
    global base_model, current_model
    
    if base_model is None:
        return "请先加载基础模型！"
    
    try:
        print("正在加载图文指令训练权重...")
        multimodal_output_path = os.path.join(project_root, "multimodal SFT", "output", "checkpoint-70")
        
        # 将基础模型与LoRA权重结合
        peft_model = PeftModel.from_pretrained(base_model, multimodal_output_path)
        peft_model.eval()
        
        # 更新当前模型
        current_model = peft_model
        
        print("图文指令训练权重加载完成！")
        return "图文指令训练权重已加载，当前使用多模态微调模型！"
    except Exception as e:
        return f"加载多模态权重失败: {str(e)}"

def load_rag_function():
    """加载RAG功能，使用当前模型进行RAG推理"""
    global base_model, current_model
    
    if base_model is None:
        return "请先加载基础模型！"
    
    try:
        print("正在加载RAG功能...")
        
        # RAG功能不需要改变当前模型，直接使用当前已加载的模型
        # 如果当前模型是基础模型，就使用基础模型
        # 如果当前模型是带LoRA权重的模型，就使用带权重的模型
        
        print("RAG功能加载完成！")
        return "RAG功能已加载，将使用当前模型进行RAG推理！"
    except Exception as e:
        return f"加载RAG功能失败: {str(e)}"

def unload_weights():
    """卸载所有权重，回到基础模型状态"""
    global base_model, current_model
    
    if base_model is None:
        return "请先加载基础模型！"
    
    try:
        print("正在卸载权重...")
        
        # 回到基础模型状态
        current_model = base_model
        
        print("权重卸载完成！")
        return "权重已卸载，当前使用基础模型！"
    except Exception as e:
        return f"卸载权重失败: {str(e)}"

def text_to_speech(text, voice="zh-CN-XiaoxiaoNeural"):
    """文本转语音功能"""
    if not text or text.strip() == "":
        return None, "文本为空，无法生成语音"
    
    if not EDGE_TTS_AVAILABLE:
        return None, "语音功能不可用，请安装edge-tts: pip install edge-tts"
    
    try:
        # 创建临时音频文件（使用WAV格式，兼容性更好）
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        audio_file = f"temp_audio_{timestamp}.wav"
        
        print(f"正在生成语音文件: {audio_file}")
        print(f"文本内容: {text[:50]}...")
        
        # 异步生成语音
        async def generate_speech():
            communicate = edge_tts.Communicate(text, voice)
            await communicate.save(audio_file)
            return audio_file
        
        # 运行异步函数
        audio_file = asyncio.run(generate_speech())
        
        # 确保文件存在
        if os.path.exists(audio_file):
            print(f"语音文件生成成功: {audio_file}")
            print(f"文件大小: {os.path.getsize(audio_file)} bytes")
            return audio_file, f"语音生成成功！使用语音: {voice}"
        else:
            print("音频文件生成失败：文件不存在")
            return None, "音频文件生成失败"
        
    except Exception as e:
        return None, f"语音生成失败: {str(e)}"

def style_inference(prompt, max_new_tokens, temperature):
    """风格微调推理"""
    global current_model, tokenizer
    
    if current_model is None:
        return "请先加载基础模型！"
    
    try:
        inputs = tokenizer(prompt, return_tensors="pt", padding=True)
        inputs = inputs.to("cuda")
        
        generated_ids = current_model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        
        prompt_len = inputs.input_ids.shape[1]
        only_gen = generated_ids[0][prompt_len:]
        generated_text = tokenizer.decode(only_gen, skip_special_tokens=True)
        
        return generated_text
    except Exception as e:
        return f"生成过程中出现错误: {str(e)}"

def multimodal_inference(image, prompt, max_new_tokens, temperature):
    """多模态推理"""
    global current_model, processor
    
    if current_model is None:
        return "请先加载基础模型！"
    
    if image is None:
        return "请上传图片！"
    
    try:
        # 保存上传的图片
        temp_image_path = "temp_image.png"
        image.save(temp_image_path)
        
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": temp_image_path,
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        
        # 处理多模态输入
        from qwen_vl_utils import process_vision_info
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to("cuda")
        
        generated_ids = current_model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature
        )
        
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        
        # 清理临时文件
        if os.path.exists(temp_image_path):
            os.remove(temp_image_path)
        
        return output_text[0]
    except Exception as e:
        return f"生成过程中出现错误: {str(e)}"

def rag_inference(image, prompt, max_new_tokens, temperature):
    """RAG推理"""
    global current_model, processor
    
    if current_model is None:
        return "请先加载基础模型！", "", ""
    
    if image is None:
        return "请上传图片！", "", ""
    
    try:
        # 保存上传的图片
        temp_image_path = "temp_image.png"
        image.save(temp_image_path)
        
        # 导入RAG相关函数
        rag_dir = os.path.join(project_root, "RAG")
        sys.path.append(rag_dir)
        from hyde import load_retriever, hyde_retrieve_and_combine
        
        # 加载检索器
        retriever = load_retriever(rag_dir, top_k=1)
        
        # 使用HyDE方法
        hypothesis_instruction = (
            "请仔细观察以下图片，并按以下格式输出：【描述】准确描绘图片中的场景、人物及环境氛围，仅基于可见内容。【情节】想象一个简短的可能发生的情节。"
        )
        
        final_output, retrieved_text, combined_text, hypothetical_doc = hyde_retrieve_and_combine(
            hypothesis_instruction, prompt, temp_image_path, current_model, processor, retriever, top_k=1
        )
        
        # 清理临时文件
        if os.path.exists(temp_image_path):
            os.remove(temp_image_path)
        
        # 格式化输出
        hypothetical_output = f"【假设性文档】\n{hypothetical_doc}"
        retrieved_output = f"【检索到的知识】\n{retrieved_text}"
        final_output_formatted = f"【最终生成结果】\n{final_output}"
        
        return final_output_formatted, hypothetical_output, retrieved_output
    except Exception as e:
        error_msg = f"生成过程中出现错误: {str(e)}"
        return error_msg, "", ""

def save_result(result_type, prompt, image_info, generated_text, max_tokens, temperature):
    """保存生成结果"""
    output_dir = os.path.join(project_root, "inference_results")
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"{result_type}_result_{timestamp}.json")
    
    result = {
        "timestamp": timestamp,
        "type": result_type,
        "prompt": prompt,
        "image_info": image_info,
        "generated_text": generated_text,
        "max_new_tokens": max_tokens,
        "temperature": temperature
    }
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    return f"结果已保存到: {output_file}"

def create_interface():
    """创建Gradio界面"""
    with gr.Blocks(title="Qwen-VL统一推理系统", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 江南文风小说生成器")
        gr.Markdown("基于Qwen2.5-VL的多模态AI系统，支持纯文本生成、多模态推理和RAG增强生成")
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 模型管理")
                
                load_base_btn = gr.Button("加载基础模型", variant="primary")
                base_status = gr.Textbox(label="基础模型状态", value="未加载", interactive=False)
                
                load_style_btn = gr.Button("加载小说风格训练权重", variant="primary")
                style_status = gr.Textbox(label="风格权重状态", value="未加载", interactive=False)
                
                load_multimodal_btn = gr.Button("加载图文指令训练权重", variant="primary")
                multimodal_status = gr.Textbox(label="多模态权重状态", value="未加载", interactive=False)
                
                load_rag_btn = gr.Button("加载RAG功能", variant="primary")
                rag_status = gr.Textbox(label="RAG功能状态", value="未加载", interactive=False)
                
                gr.Markdown("---")
                unload_btn = gr.Button("卸载权重", variant="secondary")
                unload_status = gr.Textbox(label="卸载状态", value="未操作", interactive=False)
                
                gr.Markdown("### 生成参数")
                max_tokens = gr.Slider(
                    minimum=100, 
                    maximum=1024, 
                    value=512, 
                    step=50, 
                    label="最大生成长度"
                )
                temp = gr.Slider(
                    minimum=0.1, 
                    maximum=1.5, 
                    value=0.7, 
                    step=0.1, 
                    label="温度 (Temperature)"
                )
            
            with gr.Column(scale=2):
                gr.Markdown("### 推理功能")
                
                with gr.Tab("纯文本生成"):
                    style_prompt = gr.Textbox(
                        label="输入提示词",
                        placeholder="请输入您想要生成的故事主题或场景...",
                        lines=4,
                        value="请模仿青春伤感文学作家江南的文风，写一段细腻且带有淡淡忧伤的故事。故事需要充满诗意和情感，文字应有画面感和情绪层次，展现青春的迷茫与无奈，带有温柔却隐隐的痛楚感。情节中要体现主角自卑怯弱的微妙情绪。"
                    )
                    style_btn = gr.Button("生成文本", variant="primary")
                    with gr.Row():
                        style_output = gr.Textbox(label="生成结果", lines=10, interactive=False)
                        style_audio = gr.Audio(label="语音朗读", visible=True)
                    style_tts_btn = gr.Button("🔊 朗读文本", variant="secondary")
                
                with gr.Tab("多模态推理"):
                    multimodal_image = gr.Image(label="上传图片", type="pil")
                    multimodal_prompt = gr.Textbox(
                        label="输入提示词",
                        placeholder="请描述这张图片...",
                        lines=3,
                        value="请根据这张图片，模仿青春伤感文学作家江南的文风，写一段细腻且带有淡淡忧伤的故事。故事需要充满诗意和情感，文字应有画面感和情绪层次，展现青春的迷茫与无奈，带有温柔却隐隐的痛楚感。情节中要体现主角自卑怯弱的微妙情绪。"
                    )
                    multimodal_btn = gr.Button("生成文本", variant="primary")
                    with gr.Row():
                        multimodal_output = gr.Textbox(label="生成结果", lines=10, interactive=False)
                        multimodal_audio = gr.Audio(label="语音朗读", visible=True)
                    multimodal_tts_btn = gr.Button("🔊 朗读文本", variant="secondary")
                
                with gr.Tab("RAG增强"):
                    rag_image = gr.Image(label="上传图片", type="pil")
                    rag_prompt = gr.Textbox(
                        label="输入提示词",
                        placeholder="请根据图片和知识库生成内容...",
                        lines=3,
                        value="请根据这张图片，模仿青春伤感文学作家江南的文风，写一段细腻且带有淡淡忧伤的故事。故事需要充满诗意和情感，文字应有画面感和情绪层次，展现青春的迷茫与无奈，带有温柔却隐隐的痛楚感。情节中要体现主角自卑怯弱的微妙情绪。"
                    )
                    rag_btn = gr.Button("生成文本", variant="primary")
                    
                    with gr.Row():
                        with gr.Column(scale=1):
                            rag_hypothetical = gr.Textbox(label="假设性文档", lines=8, interactive=False)
                        with gr.Column(scale=1):
                            rag_retrieved = gr.Textbox(label="检索到的知识", lines=8, interactive=False)
                    
                    with gr.Row():
                        rag_output = gr.Textbox(label="最终生成结果", lines=10, interactive=False)
                        rag_audio = gr.Audio(label="语音朗读", visible=True)
                    rag_tts_btn = gr.Button("🔊 朗读文本", variant="secondary")
        
        # 示例提示词
        gr.Markdown("### 示例提示词")
        examples = [
            ["请根据这张图片，模仿青春伤感文学作家江南的文风，写一段细腻且带有淡淡忧伤的故事。故事需要充满诗意和情感，文字应有画面感和情绪层次，展现青春的迷茫与无奈，带有温柔却隐隐的痛楚感。情节中要体现主角自卑怯弱的微妙情绪。"]
        ]
        
        gr.Examples(
            examples=examples,
            inputs=[multimodal_prompt, rag_prompt],
            label="点击使用示例"
        )
        
        # 事件绑定
        load_base_btn.click(fn=load_base_model, outputs=base_status)
        load_style_btn.click(fn=load_style_weights, outputs=style_status)
        load_multimodal_btn.click(fn=load_multimodal_weights, outputs=multimodal_status)
        load_rag_btn.click(fn=load_rag_function, outputs=rag_status)
        unload_btn.click(fn=unload_weights, outputs=unload_status)
        
        style_btn.click(
            fn=style_inference,
            inputs=[style_prompt, max_tokens, temp],
            outputs=style_output
        )
        
        multimodal_btn.click(
            fn=multimodal_inference,
            inputs=[multimodal_image, multimodal_prompt, max_tokens, temp],
            outputs=multimodal_output
        )
        
        rag_btn.click(
            fn=rag_inference,
            inputs=[rag_image, rag_prompt, max_tokens, temp],
            outputs=[rag_output, rag_hypothetical, rag_retrieved]
        )
        
        # TTS按钮事件绑定
        def tts_wrapper(text):
            if not text or text.strip() == "":
                return None, "文本为空，无法生成语音"
            return text_to_speech(text)
        
        style_tts_btn.click(
            fn=tts_wrapper,
            inputs=[style_output],
            outputs=[style_audio, gr.Textbox(label="TTS状态", value="", visible=True)]
        )
        
        multimodal_tts_btn.click(
            fn=tts_wrapper,
            inputs=[multimodal_output],
            outputs=[multimodal_audio, gr.Textbox(label="TTS状态", value="", visible=True)]
        )
        
        rag_tts_btn.click(
            fn=tts_wrapper,
            inputs=[rag_output],
            outputs=[rag_audio, gr.Textbox(label="TTS状态", value="", visible=True)]
        )
    
    return demo

if __name__ == "__main__":
    # 创建并启动Web界面
    demo = create_interface()
    
    print("=== WebUI启动配置 ===")
    print("本地访问: http://localhost:7860")
    
    # 获取本机IP地址用于局域网访问
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
        print(f"局域网访问: http://{local_ip}:7860")
        print("注意: 确保防火墙允许7860端口访问")
    except:
        print("无法获取本机IP地址")
    
    print("公网访问: 需要设置share=True或使用start_webui.py")
    
    demo.launch(
        server_name="0.0.0.0",  # 允许外部访问
        server_port=7860,        # 端口号
        share=False,             # 是否生成公网链接
        inbrowser=True,          # 自动打开浏览器
        show_error=True,         # 显示错误信息
    )
