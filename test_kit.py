#!/usr/bin/env python3
"""Kit tests: adapter integrity, serving config, and the run scorer."""
import json
import unittest
from pathlib import Path

KIT = Path(__file__).parent
import score_runs  # noqa: E402


class AdapterIntegrity(unittest.TestCase):
    def test_config_matches_card(self):
        cfg = json.loads((KIT / "adapter" / "adapter_config.json").read_text())
        self.assertEqual(cfg["base_model_name_or_path"], "Qwen/Qwen4-35B-A3B")
        self.assertEqual(cfg["r"], 32)
        self.assertEqual(cfg["lora_alpha"], 64)
        self.assertEqual(cfg["lora_dropout"], 0.0)
        self.assertEqual(sorted(cfg["target_modules"]), ["k_proj", "o_proj", "q_proj", "v_proj"])
        self.assertEqual(cfg["peft_type"], "LORA")

    def test_weights_size(self):
        size = (KIT / "adapter" / "adapter_model.safetensors").stat().st_size
        # Upstream card: 27.5 MB adapter.
        self.assertTrue(27_000_000 < size < 28_500_000, size)


class ServingConfig(unittest.TestCase):
    def test_opencode_config(self):
        cfg = json.loads((KIT / "opencode.json").read_text())
        self.assertEqual(cfg["model"], "local/qwen4-opencode")
        self.assertFalse(cfg["tools"]["websearch"])
        self.assertFalse(cfg["tools"]["webfetch"])
        opts = cfg["provider"]["local"]["options"]
        self.assertEqual(opts["baseURL"], "http://localhost:8000/v1")
        self.assertEqual(opts["timeout"], 600000)

    def test_serve_script_flags(self):
        script = (KIT / "serve-vllm.sh").read_text()
        for flag in ("--enable-lora", "--max-lora-rank 32", "--tokenizer-mode hf",
                     "--tool-call-parser qwen3_xml", "--reasoning-parser qwen3",
                     "--max-model-len 262144"):
            self.assertIn(flag, script)


class Scorer(unittest.TestCase):
    ROWS = [
        {"model": "base", "effort": "high", "task": "t1", "solved": True, "output_tokens": 40000, "tool_calls": 70},
        {"model": "base", "effort": "high", "task": "t2", "solved": True, "output_tokens": 20000, "tool_calls": 50},
        {"model": "base", "effort": "high", "task": "t3", "solved": False, "output_tokens": 90000, "tool_calls": 99},
        {"model": "adapter", "effort": "high", "task": "t1", "solved": True, "output_tokens": 26000, "tool_calls": 60},
        {"model": "adapter", "effort": "high", "task": "t2", "solved": True, "output_tokens": 14000, "tool_calls": 40},
        {"model": "adapter", "effort": "high", "task": "t3", "solved": False, "output_tokens": 80000, "tool_calls": 90},
    ]

    def test_summary(self):
        s = score_runs.summarise(self.ROWS)["high"]
        self.assertAlmostEqual(s["accuracy_diff_points"], 0.0)
        self.assertEqual(s["tasks_both_solve"], 2)
        self.assertAlmostEqual(s["output_tokens_ratio"], 20000 / 30000)
        self.assertAlmostEqual(s["tool_calls_ratio"], 50 / 60)


if __name__ == "__main__":
    unittest.main()
