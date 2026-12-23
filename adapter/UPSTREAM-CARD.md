---
base_model: Qwen/Qwen4-35B-A3B
library_name: peft
license: apache-2.0
tags:
- trl
- grpo
- async-grpo
- lora
- agents
- harbor
- opencode
- harness-adapter
- reasoning-effort
pipeline_tag: image-text-to-text
---

![](banner.png)

A LoRA adapter for [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), made to work as the model behind
[OpenCode](https://opencode.ai) at every reasoning effort: one adapter for `low`, `high` and `xhigh`. It was trained
with reinforcement learning in TRL on all three efforts at once, with a length penalty scaled to each effort.

> [!Note]
> Blog post: [One Qwen4 harness adapter for every reasoning level](https://huggingface.co/blog/qwen4-harness-adapters),
> on the training recipe this adapter shares with the pi version.

> [!Tip]
> Solved sooner. Under OpenCode, the adapter uses 24 to 34% fewer output tokens per solved attempt on SWE-bench Pro and
> 30 to 45% fewer on Terminal-Bench 2.1, with accuracy within 3 points of the base model at every effort.

![SWE-bench Pro (hard 51) with OpenCode: share of attempts solved within a budget of output tokens per attempt, base model and adapter, at low, high and xhigh](headline_sbp.png)

![Terminal-Bench 2.1 with OpenCode: share of attempts solved within a budget of output tokens per attempt, base model and adapter, at low, high and xhigh](headline_tb.png)

Each curve counts the attempts solved within a given number of output tokens: the further left it rises, the less the
model spends to get there.

- With 30k output tokens per attempt on SWE-bench Pro, the adapter solves 41 / 43 / 21% of attempts at `low` / `high` /
  `xhigh`, against 19 / 9 / 7% for the base model. The median solved attempt drops from 41k / 46k / 52k tokens to
  28k / 28k / 40k.
- On Terminal-Bench 2.1 the median solved attempt drops from 14k / 17k / 21k tokens to 9k / 10k / 18k.
- With no budget limit, the two end within 3 points of each other: avg@3 changes by −2.6 / −2.6 / +1.3 points on
  SWE-bench Pro and −3.0 / −1.4 / +2.4 on Terminal-Bench 2.1 (table below), every 95% interval including zero.
- Tool calls per solved attempt: 12 to 20% fewer on Terminal-Bench 2.1, 9 to 15% fewer on SWE-bench Pro.

> [!Note]
> All results are under OpenCode 2.2.7, temperature 1.0 and a 256k-token context, in HF Sandboxes with internet access
> (OpenCode's own web tools off). Base model and adapter run under the same settings, 3 runs each, paired per task.
> The curves use the tasks with 3 graded attempts in all six settings of a benchmark (50 on SWE-bench Pro, 73 on
> Terminal-Bench 2.1), so their end points differ a little from the table.

## Results

| Benchmark | Effort | avg@3: base → adapter | Difference [95% interval] | Output tokens per solved attempt | Tool calls per solved attempt | Tasks (graded / both solve) |
|---|---|---|---|---|---|---|
| Terminal-Bench 2.1 | low | 70.9% → 67.9% | −3.0 [−8.6, +2.6] | 30.4k → 16.7k (0.55×) | 31 → 27 (0.87×) | 83 / 66 |
| Terminal-Bench 2.1 | high | 75.9% → 74.5% | −1.4 [−6.6, +3.8] | 34.0k → 19.6k (0.58×) | 35 → 28 (0.80×) | 83 / 71 |
| Terminal-Bench 2.1 | xhigh | 72.6% → 75.0% | +2.4 [−4.1, +8.9] | 35.6k → 24.9k (0.70×) | 33 → 29 (0.88×) | 82 / 65 |
| SWE-bench Pro (hard 51) | low | 77.1% → 74.5% | −2.6 [−10.5, +4.6] | 41.2k → 29.9k (0.72×) | 72 → 65 (0.90×) | 51 / 43 |
| SWE-bench Pro (hard 51) | high | 80.4% → 77.8% | −2.6 [−7.8, +2.0] | 46.8k → 30.9k (0.66×) | 77 → 65 (0.85×) | 51 / 46 |
| SWE-bench Pro (hard 51) | xhigh | 77.8% → 79.1% | +1.3 [−5.9, +7.8] | 54.2k → 41.2k (0.76×) | 82 → 74 (0.91×) | 51 / 44 |

- avg@3 is the mean solve rate over the 3 runs, on the tasks graded for both models. The interval is a bootstrap over
  tasks.
- Output tokens and tool calls are means over solved attempts, on the tasks both models solve at that effort. Ratios are
  ratios of means, and output tokens include reasoning.

<details>
<summary>Evaluation setup</summary>

- Harness: OpenCode 2.2.7 (`opencode run`), reasoning effort `low`, `high` or `xhigh` (thinking on), set per request
  through `chat_template_kwargs.reasoning_effort`, temperature 1.0, 256k-token context. The OpenCode config sets no
  output limit, so OpenCode's own cap of 32,000 output tokens per model call applied. Its `websearch` and `webfetch`
  tools were off, as in training.
- Serving: vLLM 0.35.0rc1.dev384 (commit `486a9b171`) with transformers 5.25.1, `--tokenizer-mode hf`, on
  `Qwen/Qwen4-35B-A3B` at revision `849378c8`. The adapter was merged into the base weights for the evaluation
  (W + (alpha / r) · B·A, in float32, cast back to BF16), the same merge as the GGUF release.
- Sandboxes: HF Sandboxes with internet access, for the base model and the adapter alike.
- Benchmarks:
  - Terminal-Bench 2.1 at commit `3e235dff`: 89 tasks (83 graded for both models, 82 at `xhigh`), 3 attempts each, 4 h
    per attempt. Two tasks give the agent an image to read (`chess-best-move`, `code-from-image`); the server is
    text-only, so they fail for both models.
  - SWE-bench Pro (hard 51): the 51 hardest tasks of SWE-bench Pro, 3 attempts each, 2 h per attempt.
- Infrastructure failures (sandbox or setup failures, errors before the third model call) were run again; the tasks
  that never completed are left out, on both sides. Agent timeouts count as failures.

</details>

## Use with OpenCode

### 1. Serve the adapter with vLLM

```sh
hf download harness-hub/Qwen4-35B-A3B-opencode-adapted --local-dir qwen4-opencode

vllm serve Qwen/Qwen4-35B-A3B --tokenizer-mode hf \
    --enable-lora --max-lora-rank 32 --lora-modules qwen4-opencode=./qwen4-opencode \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
    --max-model-len 262144 \
    --default-chat-template-kwargs '{"enable_thinking": true, "reasoning_effort": "high"}'
```

Set `reasoning_effort` to `low`, `high` or `xhigh`; the adapter is the same for all three. A request can also override
it through `chat_template_kwargs`. `--tokenizer-mode hf` matters: without it, recent vLLM picks its own Qwen4 renderer,
which this adapter was not evaluated with.

For llama.cpp, a merged Q8_0 GGUF is in
[harness-hub/Qwen4-35B-A3B-opencode-adapted-GGUF](https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted-GGUF).

### 2. Point OpenCode at it

Install OpenCode (the evaluations used 2.2.7):

```sh
npm install -g @opencode/cli@2.2.7
```

Save this as `opencode.json` in your project. It is the configuration of the evaluations: the server as an
OpenAI-compatible provider, a 10-minute request timeout (a turn at `xhigh` can take minutes), and the web tools off.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "local": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Qwen4 (vLLM)",
      "options": {"baseURL": "http://localhost:8000/v1", "timeout": 600000},
      "models": {"qwen4-opencode": {"name": "qwen4-opencode"}}
    }
  },
  "model": "local/qwen4-opencode",
  "tools": {"websearch": false, "webfetch": false}
}
```

```sh
opencode run "Find out why the tests in tests/test_parser.py fail and fix the bug."
```

## Merge the adapter into the base model

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen4-35B-A3B", dtype=torch.bfloat16, device_map="cpu")
model = PeftModel.from_pretrained(base, "harness-hub/Qwen4-35B-A3B-opencode-adapted").merge_and_unload()
model.save_pretrained("Qwen4-35B-A3B-opencode-adapted-merged")
AutoTokenizer.from_pretrained("Qwen/Qwen4-35B-A3B", subfolder="tokenizer-compat").save_pretrained("Qwen4-35B-A3B-opencode-adapted-merged")
```

## Training

One run, trained on all three reasoning efforts at once, with the recipe of the
[pi adapter](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) and OpenCode as the harness. Every task
appears once per effort, each GRPO step mixes the three efforts, and the loss is the average of one GRPO loss per
effort, so that no effort dominates the update. This adapter is step 140 of 150.

| | |
|---|---|
| Method | [AsyncGRPO](https://huggingface.co/docs/trl/main/en/async_grpo_trainer) (TRL main), LoRA, one loss per effort averaged (each effort's weight capped at 3) |
| Environment | [Harbor](https://github.com/laude-institute/harbor) tasks, rollouts in HF Sandboxes |
| Harness | OpenCode with `websearch` and `webfetch` off, reasoning effort `low`, `high` and `xhigh`, temperature 1.0 |
| Tasks | 447 tasks from the `hard` subset of [UltraTerminal](https://huggingface.co/datasets/harness-hub/UltraTerminal), each at the three efforts |
| Reward | The task's verifier result (0 or 1). Solved rollouts get a length penalty, 0.2 × min(1, output tokens / L), with L = 8k / 16k / 32k tokens for `low` / `high` / `xhigh`, and a tool-efficiency bonus, 0.2 × max(0, 1 − tool calls / 30) |
| Advantages | GRPO, normalised by the group's standard deviation |
| Learning rate | 2e-5, constant |
| LoRA | r = 32, alpha = 64, dropout 0, on `q_proj`, `k_proj`, `v_proj`, `o_proj` of the 10 full-attention layers; experts, linear-attention layers and vision tower frozen |
| Batch | gradient accumulation 22 (tree-packed rows of up to 65,536 tokens) |
| Hardware | 4× NVIDIA B300 on one node: vLLM on 2, the trainer on 2 |

We evaluated steps 120, 130, 140 and 150 against the base model. Averaged over the six settings, they changed avg@3 by
−1.4, −1.1, −1.0 and −2.5 points; their largest single drop was −7.2, −7.2, −3.0 and −5.9 points. Step 140 has the
best average and the smallest worst case, with 34% fewer output tokens per solved attempt on average, so it is the
release.

## Links

- Blog post: [One Qwen4 harness adapter for every reasoning level](https://huggingface.co/blog/qwen4-harness-adapters)
- Base model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- GGUF: [harness-hub/Qwen4-35B-A3B-opencode-adapted-GGUF](https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted-GGUF)
- pi version: [harness-hub/Qwen4-35B-A3B-pi-adapted](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted)
- Previous OpenCode version (effort `xhigh` only): [harness-hub/Qwen4-35B-A3B-opencode-adapted-xhigh-preview](https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted-xhigh-preview)
- Trainer: [TRL AsyncGRPO](https://huggingface.co/docs/trl/main/en/async_grpo_trainer)
- Harness: [OpenCode](https://opencode.ai)
