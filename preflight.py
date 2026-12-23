#!/usr/bin/env python3
"""Hardware preflight for the Qwen4 OpenCode adapter kit.

Three routes, checked in order of fidelity to the upstream evaluation:
  A. vLLM serving of the base model plus this LoRA (the evaluated route):
     an NVIDIA GPU with 24 GB or more and 64 GB RAM recommended.
  B. llama.cpp with the merged GGUF (harness-hub/Qwen4-35B-A3B-opencode-adapted-GGUF):
     Q8_0 needs about 40 GB free disk and roughly 32 GB or more of RAM in
     practice; the smaller quants of the merged model lower the RAM bar.
  C. This VM: no GPU and single-digit GB of RAM, so no local run; the kit
     still validates configs, adapter integrity and scoring offline.

Prints the machine facts and which routes are open. Exit 0 always:
preflight reports, it does not gate.
"""
import shutil
import subprocess
import sys

try:
    import psutil
    ram_gb = psutil.virtual_memory().total / 1e9
except Exception:
    ram_gb = None


def gpu_info():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def main():
    gpu = gpu_info()
    disk_gb = shutil.disk_usage(".").free / 1e9
    print(f"GPU: {gpu or 'none detected'}")
    print(f"RAM: {ram_gb:.1f} GB" if ram_gb else "RAM: unknown")
    print(f"Free disk here: {disk_gb:.0f} GB")
    vram_ok = False
    if gpu:
        try:
            vram_ok = int(gpu.rsplit(",", 1)[1].strip().split()[0]) >= 24000
        except Exception:
            vram_ok = False
    print(f"Route A (vLLM + LoRA, evaluated setup): {'OPEN' if vram_ok else 'closed on this machine'}")
    print(f"Route B (llama.cpp merged GGUF): {'OPEN' if (ram_gb and ram_gb >= 32 and disk_gb >= 45) else 'closed on this machine'}")
    print("Route C (offline kit validation): OPEN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
