# --- 1b. GPU / VRAM check ------------------------------------------------------
import torch

CUDA = torch.cuda.is_available()
print(f"CUDA available : {CUDA}")
if CUDA:
    dev = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info()
    print(f"GPU            : {dev.name}  (compute {dev.major}.{dev.minor})")
    print(f"VRAM           : {total_b / 1024**3:5.2f} GiB total, {free_b / 1024**3:5.2f} GiB free")
    print(f"bf16 supported : {torch.cuda.is_bf16_supported()}   (T4 is Turing: no native bf16 -> use fp16 / LTX-Video 2B there)")
else:
    print("No GPU. Fine for SMOKE_TEST = True; real generation would be impractically slow.")
