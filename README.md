# Qwen4 OpenCode Adapter Kit

A working kit around `harness-hub/Qwen4-35B-A3B-opencode-adapted`, the LoRA
adapter that makes Qwen/Qwen4-35B-A3B a more efficient coding agent inside
the OpenCode harness. Built Dec 22, 2026 from the live model card.

## What the adapter is (verified at source)

- One adapter for every reasoning effort: `low`, `high` and `xhigh`,
  trained with reinforcement learning (TRL AsyncGRPO) on all three at
  once, with a length penalty scaled per effort. This release is
  training step 140 of 150, the checkpoint with the best average and
  the smallest worst case upstream.
- LoRA r = 32, alpha = 64, dropout 0, on `q_proj`, `k_proj`, `v_proj`,
  `o_proj` of the 10 full-attention layers (40 modules). Experts, the
  linear-attention layers and the vision tower stay frozen.
- Apache 2.0, same as the base model. Adapter file: 27,537,056 bytes.
  Pinned upstream revision: `2061455faf2a0d76ee08075506418a3b074d443a`.

## What it buys (upstream numbers, OpenCode 2.2.7, HF Sandboxes)

Accuracy change against the base model, avg@3, all 95% intervals
including zero: SWE-bench Pro (hard 51) −2.6 / −2.6 / +1.3 points at
low / high / xhigh; Terminal-Bench 2.1 −3.0 / −1.4 / +2.4. Output
tokens per solved attempt drop 24 to 34% on SWE-bench Pro and 30 to
45% on Terminal-Bench 2.1; tool calls per solved attempt drop 9 to
20%. The saving is the product: same agent, roughly a third less
spend on the tasks both versions solve.

## Contents

- `adapter/` — the adapter itself (config, safetensors, and the
  upstream card kept as UPSTREAM-CARD.md), downloaded from the
  pinned revision.
- `serve-vllm.sh` — the evaluated serving route: vLLM with the adapter
  as a runtime LoRA, `qwen3_xml` tool parser, `qwen3` reasoning
  parser, 256k context, effort selectable per run.
- `opencode.json` — the evaluation's OpenCode config: local
  OpenAI-compatible provider, 10-minute request timeout, web tools off.
- `merge_adapter.py` — the card's PEFT merge recipe, for a merged
  BF16 build or a GGUF conversion downstream.
- `score_runs.py` — scores base vs adapter run logs (JSONL) in the
  card's own terms: solve rates, point difference, and token and
  tool-call means on the tasks both sides solve.
- `preflight.py` — hardware routes: vLLM (24 GB+ NVIDIA GPU),
  llama.cpp merged GGUF (about 32 GB+ RAM), or offline validation.
- `test_kit.py` — adapter integrity, config and scorer tests.

## Adapter weights

The adapter weights (`adapter_model.safetensors`, 27,537,056 bytes)
ship as an asset on the
[v1.0.0 release](https://github.com/Oviainc/qwen4-opencode-adapted-ovia-inc/releases/tag/v1.0.0):
GitHub web uploads cap at 25 MB, so the weights are not committed in
the tree. Download `adapter_model.safetensors` from the release and
place it at `adapter/adapter_model.safetensors` alongside
`adapter/adapter_config.json`.

## Running it

On a machine with a 24 GB or larger NVIDIA GPU:

```bash
./serve-vllm.sh high
npm install -g @opencode/cli@2.2.7
cp opencode.json your-project/
cd your-project && opencode run --model local/qwen4-opencode "your task"
```

For llama.cpp, the merged Q8_0 GGUF lives upstream at
`harness-hub/Qwen4-35B-A3B-opencode-adapted-GGUF`; serve it with a
Qwen4-capable llama.cpp build and the same `opencode.json`.

## Honest limits

- Nothing here has run the model yet: this VM has no GPU and under
  8 GB of RAM, and the 16 GB Alienware sits under the merged GGUF's
  practical floor. The first real proof needs a 24 GB GPU box, a
  32 GB+ RAM machine for the GGUF route, or a rented sandbox.
- Upstream's own advice stands: for fewer tokens, first try the base
  model at a lower effort. The adapter earns its place at `xhigh`,
  where the base model spends the most.
- The numbers are the publisher's, measured in HF Sandboxes; the
  scorer in this kit exists so the same measurement can be repeated
  on local runs before any claim is repeated.

## Tests

```bash
python3 -m unittest test_kit -v
```
