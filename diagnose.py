import accelerate
import diffusers
import torch
import gradio

print(f"Accelerate version: {accelerate.__version__}")
print(f"Diffusers version: {diffusers.__version__}")
print(f"Torch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_max_memory_allocated(0)}")
