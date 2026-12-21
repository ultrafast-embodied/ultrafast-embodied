"""Audit independent native rollouts. Never realign by skipping a differing turn."""

import csv
import json
from pathlib import Path
import sys


def records(path, name):
    return [json.loads(line) for line in (path / name).read_text().splitlines()]


def verify_resets(paths):
    for name in ("reset_rng.jsonl", "reset_noise.jsonl", "contact_ids.jsonl"):
        a, b = [records(path, name) for path in paths]
        if name == "reset_rng.jsonl":
            if any(x.pop("replay") for x in a) or not all(x.pop("replay") for x in b):
                raise ValueError("Expected recorded then replayed resets")
        for row in a + b:
            row.pop("pid", None)
        if not a or a != b:
            raise ValueError(f"Mismatch in {name}")


def collect(path):
    turns = sorted((path / "result/stateless").glob("turn_*.json"))
    wire = records(path, "planner_hashes.jsonl")
    if not turns or len(wire) != len(turns):
        raise ValueError("Cannot pair requests one-to-one with turns, check retries")
    actions = records(path, "result/code_policy/calls.jsonl")
    for file, digest in zip(turns, wire, strict=True):
        data = json.loads(file.read_text())
        n = data["planner_turn"]
        yield {
            "turn": n,
            "messages_tools": digest["body"],
            "images": digest["images"],
            "input_tokens": data["usage"]["input_tokens"],
            "output_tokens": data["usage"]["output_tokens"],
            "code": data["code"],
            "actions": [(a["tool"], a["arguments"]) for a in actions if a["cell"] == n],
            "stop": data["execution"]["stop_reason"],
        }


def audit(stock, ultra, dest):
    paths = [p / "evaluation" for p in (stock, ultra)]
    verify_resets(paths)
    a, b = [list(collect(path)) for path in paths]
    rows = []
    for x, y in zip(a, b):
        if x["turn"] != y["turn"]:
            raise ValueError("Mismatched turn indices")
        row = {"turn": x["turn"]}
        for key in ("messages_tools", "images", "code", "actions", "stop"):
            row[key + "_equal"] = x[key] == y[key]
        for key in ("input_tokens", "output_tokens", "stop"):
            row["stock_" + key] = x[key]
            row["ultrafast_" + key] = y[key]
        rows.append(row)
    with (dest / "pairing.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    matches = sum(r["messages_tools_equal"] for r in rows)
    same_code = sum(r["code_equal"] for r in rows)
    with (dest / "REPORT.md").open("a") as out:
        out.write(
            "\n## 闭环对拍\n\n"
            "诊断时官方分割服务关闭共享内存响应。双方使用同一套标识生成规则，"
            "重放仿真重置随机状态。检查通过的项目包括仿真初始噪声与接触标识的命名空间。"
            f"官方 {len(a)} 轮，Ultrafast {len(b)} 轮。按轮次配对 {len(rows)} 轮，"
            f"其中 {matches} 轮的消息及工具定义哈希相同，{same_code} 轮的代码逐字符相同。"
            "异步中断与动作独立执行，未对比输出 token ID。见[逐轮对拍](pairing.csv)。\n"
        )


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
