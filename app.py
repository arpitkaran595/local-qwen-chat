import torch
from diffusers import StableDiffusionPipeline
import gradio as gr

# Load the model with memory optimizations for 4GB VRAM
model_id = "runwayml/stable-diffusion-v1-5"

def get_pipeline():
    print(f"Loading model: {model_id}...")
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id, 
        torch_dtype=torch.float16,
        safety_checker=None # Disable for speed/memory if desired, though usually kept for SD 1.5
    )
    
    # CRITICAL MEMORY OPTIMIZATIONS
    pipe.enable_attention_slicing()
    # enable_sequential_cpu_offload is even more aggressive than enable_model_cpu_offload
    # and often more stable when 'accelerate' detection is finicky.
    pipe.enable_sequential_cpu_offload() 
    
    return pipe

# Global pipeline instance
pipe = get_pipeline()

def generate(prompt):
    if not prompt:
        return None
    
    # Hardcoded 512x512 as per instructions
    image = pipe(
        prompt, 
        guidance_scale=7.5, 
        num_inference_steps=30,
        width=512,
        height=512
    ).images[0]
    
    return image

# CSS for sleek dark mode
css = """
body { background-color: #0b0f19; color: white; }
.gradio-container { background-color: #0b0f19 !important; border: none !important; }
#title { text-align: center; color: #3b82f6; margin-bottom: 2rem; }
.gr-button-primary { background: linear-gradient(90deg, #3b82f6, #2563eb) !important; border: none !important; }
.gr-button-primary:hover { background: linear-gradient(90deg, #2563eb, #1d4ed8) !important; }
"""

with gr.Blocks(css=css, theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate")) as demo:
    gr.Markdown("# 🎨 Local AI Image Generator", elem_id="title")
    
    with gr.Row():
        with gr.Column():
            prompt_input = gr.Textbox(
                label="Enter your prompt", 
                placeholder="e.g., A futuristic city at sunset, 4k, cinematic",
                lines=3
            )
            generate_btn = gr.Button("Generate Image", variant="primary")
            
        with gr.Column():
            output_image = gr.Image(label="Generated Result", type="pil")

    generate_btn.click(fn=generate, inputs=prompt_input, outputs=output_image)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
