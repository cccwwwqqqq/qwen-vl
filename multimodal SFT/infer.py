from modelscope import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from peft import PeftModel
import torch
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(script_dir, ".."))

base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    os.path.join(repo_root, "model"),
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)

peft_model = PeftModel.from_pretrained(base_model, os.path.join(script_dir, "output", "checkpoint-70"))
peft_model.eval()
peft_model.to("cuda")
model=peft_model
processor = AutoProcessor.from_pretrained(os.path.join(repo_root, "model"), max_pixels = 640*28*28)

image_path = os.path.join(repo_root, "images", "23.png")
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": image_path,
            },
            {"type": "text", "text": "请根据这张图片，模仿青春伤感文学作家江南的文风，写一段细腻且带有淡淡忧伤的故事。故事需要充满诗意和情感，文字应有画面感和情绪层次，展现青春的迷茫与无奈，带有温柔却隐隐的痛楚感。情节中要体现主角自卑怯弱的微妙情绪:"},
        ],
    }
]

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
generated_ids = model.generate(**inputs, max_new_tokens=512)
generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)

print("生成的文本:")
print(output_text[0])
