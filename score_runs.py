#!/usr/bin/env python3
"""Score base vs adapter OpenCode runs the way the upstream card reports.

Input: a JSONL file, one record per attempt:
  {"model": "base"|"adapter", "effort": "low"|"high"|"xhigh",
   "task": "task-id", "solved": true|false,
   "output_tokens": 12345, "tool_calls": 42}

Output per effort: solve rate for each side, the point difference, and
the mean output tokens and tool calls over solved attempts on the tasks
both sides solved, with the adapter/base ratio. That mirrors the card:
accuracy within a few points, token and tool-call savings on the tasks
both solve.

Usage: python3 score_runs.py runs.jsonl
"""
import json
import sys
from collections import defaultdict

EFFORTS = ("low", "high", "xhigh")


def load(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarise(rows):
    out = {}
    for effort in EFFORTS:
        sub = [r for r in rows if r["effort"] == effort]
        if not sub:
            continue
        by = {}
        for model in ("base", "adapter"):
            sel = [r for r in sub if r["model"] == model]
            by[model] = {
                "attempts": len(sel),
                "solve_rate": (sum(1 for r in sel if r["solved"]) / len(sel)) if sel else 0.0,
                "solved_by_task": {r["task"]: r for r in sel if r["solved"]},
            }
        both = set(by["base"]["solved_by_task"]) & set(by["adapter"]["solved_by_task"])
        entry = {
            "base_solve_rate": by["base"]["solve_rate"],
            "adapter_solve_rate": by["adapter"]["solve_rate"],
            "accuracy_diff_points": 100.0 * (by["adapter"]["solve_rate"] - by["base"]["solve_rate"]),
            "tasks_both_solve": len(both),
        }
        for key, field in (("output_tokens", "output_tokens"), ("tool_calls", "tool_calls")):
            if both:
                b = sum(by["base"]["solved_by_task"][t][field] for t in both) / len(both)
                a = sum(by["adapter"]["solved_by_task"][t][field] for t in both) / len(both)
                entry[f"base_{key}"] = b
                entry[f"adapter_{key}"] = a
                entry[f"{key}_ratio"] = (a / b) if b else None
            else:
                entry[f"base_{key}"] = entry[f"adapter_{key}"] = entry[f"{key}_ratio"] = None
        out[effort] = entry
    return out


def main():
    rows = load(sys.argv[1])
    for effort, e in summarise(rows).items():
        print(f"[{effort}] solve base {e['base_solve_rate']:.1%} -> adapter "
              f"{e['adapter_solve_rate']:.1%} ({e['accuracy_diff_points']:+.1f} pts), "
              f"tasks both solve: {e['tasks_both_solve']}")
        if e["output_tokens_ratio"] is not None:
            print(f"        output tokens per solved attempt {e['base_output_tokens']:.0f} -> "
                  f"{e['adapter_output_tokens']:.0f} ({e['output_tokens_ratio']:.2f}x), "
                  f"tool calls {e['base_tool_calls']:.0f} -> {e['adapter_tool_calls']:.0f} "
                  f"({e['tool_calls_ratio']:.2f}x)")


if __name__ == "__main__":
    main()
