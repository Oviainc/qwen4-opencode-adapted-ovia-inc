#!/usr/bin/env bash
# Serve Qwen/Qwen4-35B-A3B with the harness-hub OpenCode adapter as a runtime
# LoRA, exactly as evaluated upstream (OpenCode 2.2.7, vLLM nightly).
# Usage: ./serve-vllm.sh [low|high|xhigh]   (default: high)
set -euo pipefail
EFFORT="${1:-high}"
case "$EFFORT" in low|high|xhigh) ;; *) echo "effort must be low, high or xhigh" >&2; exit 2 ;; esac
cd "$(dirname "$0")"
vllm serve Qwen/Qwen4-35B-A3B --tokenizer-mode hf \
    --enable-lora --max-lora-rank 32 --lora-modules qwen4-opencode=./adapter \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
    --max-model-len 262144 \
    --default-chat-template-kwargs "{\"enable_thinking\": true, \"reasoning_effort\": \"$EFFORT\"}"
