#!/usr/bin/env python3
"""
BrainVision 3D - Environment & Hardware Diagnostics Script
Checks Python, PyTorch, CUDA, MONAI, and NVIDIA GPU VRAM availability.
"""

import sys

def main():
    print("=" * 60)
    print(" BrainVision 3D - Environment & Hardware Diagnostic")
    print("=" * 60)

    # 1. Python Version
    print(f"Python Version    : {sys.version.split()[0]} ({sys.platform})")

    # 2. PyTorch & CUDA Availability
    try:
        import torch
        print(f"PyTorch Version   : {torch.__version__}")
        print(f"PyTorch CUDA Build: {torch.version.cuda if torch.version.cuda else 'None (CPU only)'}")
        cuda_avail = torch.cuda.is_available()
        print(f"CUDA Available    : {cuda_avail}")

        if cuda_avail:
            device_idx = 0
            gpu_name = torch.cuda.get_device_name(device_idx)
            props = torch.cuda.get_device_properties(device_idx)
            total_vram_gb = props.total_memory / (1024 ** 3)

            # Query real-time memory info
            free_mem_bytes, total_mem_bytes = torch.cuda.mem_get_info(device_idx)
            free_vram_gb = free_mem_bytes / (1024 ** 3)
            allocated_vram_gb = torch.cuda.memory_allocated(device_idx) / (1024 ** 3)

            print(f"GPU Device [{device_idx}]   : {gpu_name}")
            print(f"Compute Capability: {props.major}.{props.minor}")
            print(f"Total VRAM        : {total_vram_gb:.2f} GB")
            print(f"Allocated VRAM    : {allocated_vram_gb:.2f} GB")
            print(f"Free VRAM         : {free_vram_gb:.2f} GB")

            # Check suitability for 6 GB RTX 3050 BraTS training
            if total_vram_gb >= 5.5:
                print(f"[STATUS] Hardware OK: Fits 6 GB VRAM budget (AMP + 96^3 patches).")
            else:
                print(f"[STATUS] Warning: VRAM ({total_vram_gb:.2f} GB) is below 6 GB. Strict small patches required.")
        else:
            print("[STATUS] Warning: CUDA is not available. PyTorch will run on CPU.")
    except ImportError:
        print("[STATUS] Error: PyTorch is not installed.")

    # 3. MONAI & Neuroimaging libraries
    libs = [
        ("MONAI", "monai"),
        ("NiBabel", "nibabel"),
        ("NumPy", "numpy"),
        ("SciPy", "scipy"),
        ("scikit-image", "skimage"),
        ("PyYAML", "yaml"),
        ("tqdm", "tqdm"),
        ("FastAPI", "fastapi"),
        ("Uvicorn", "uvicorn"),
    ]
    print("-" * 60)
    print("Supporting Neuroimaging & Server Libraries:")
    for display_name, mod_name in libs:
        try:
            mod = __import__(mod_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"  {display_name:<16}: {ver}")
        except ImportError:
            print(f"  {display_name:<16}: NOT INSTALLED")

    print("=" * 60)

if __name__ == "__main__":
    main()
