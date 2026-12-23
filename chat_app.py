import gradio as gr
import torch
import gc
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

print(f"Loading tokenizer {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print(f"Loading model {MODEL_NAME}...")
try:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        torch_dtype=torch.float16,
    )
except Exception as e:
    print(f"Failed to load {MODEL_NAME}: {e}")
    # Force garbage collection
    gc.collect()
    torch.cuda.empty_cache()
    
    MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    print(f"Falling back to {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        torch_dtype=torch.float16,
    )

def chat_func(message, history):
    messages = []
    
    # TinyLlama chat template vs Qwen chat template
    if "TinyLlama" in MODEL_NAME:
        for human, assistant in history:
            messages.append({"role": "user", "content": human})
            messages.append({"role": "system", "content": assistant})
        messages.append({"role": "user", "content": message})
    else:
        for human, assistant in history:
            messages.append({"role": "user", "content": human})
            messages.append({"role": "assistant", "content": assistant})
        messages.append({"role": "user", "content": message})

    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        # Clear cache before generation to save VRAM
        gc.collect()
        torch.cuda.empty_cache()

        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=512,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
        
        input_len = model_inputs.input_ids.shape[1]
        response_ids = generated_ids[0][input_len:]
        response = tokenizer.decode(response_ids, skip_special_tokens=True)
        return response
    except Exception as e:
        import traceback
        return f"Error generating response: {str(e)}\n\n{traceback.format_exc()}"

print("Starting Gradio app...")
theme = gr.themes.Default(
    primary_hue="blue",
    secondary_hue="blue",
    neutral_hue="slate",
).set(
    body_background_fill="*neutral_950",
    body_text_color="*neutral_50",
    color_accent="*primary_500",
    border_color_primary="*neutral_700",
    background_fill_primary="*neutral_900",
    background_fill_secondary="*neutral_800",
)

with gr.Blocks() as demo:
    gr.ChatInterface(
        fn=chat_func,
        title="Local ChatGPT Clone",
        description=f"Running {MODEL_NAME} locally.",
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7861, theme=theme)
