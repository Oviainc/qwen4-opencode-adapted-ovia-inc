#!/usr/bin/env python3
"""Merge the harness-hub OpenCode adapter into Qwen/Qwen4-35B-A3B.

Mirrors the upstream model card: PEFT merge in float32 arithmetic
(W + (alpha / r) * B * A), cast back to BF16. Needs the base weights
(~70 GB in BF16 on disk) and enough RAM to hold the model on CPU;
run it on the serving machine, not on a small VM.

Usage: python3 merge_adapter.py [output_dir]
"""
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = sys.argv[1] if len(sys.argv) > 1 else "Qwen4-35B-A3B-opencode-adapted-merged"

base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen4-35B-A3B", dtype=torch.bfloat16, device_map="cpu"
)
model = PeftModel.from_pretrained(
    base, "harness-hub/Qwen4-35B-A3B-opencode-adapted"
).merge_and_unload()
model.save_pretrained(OUT)
AutoTokenizer.from_pretrained(
    "Qwen/Qwen4-35B-A3B", subfolder="tokenizer-compat"
).save_pretrained(OUT)
print(f"merged model written to {OUT}")
