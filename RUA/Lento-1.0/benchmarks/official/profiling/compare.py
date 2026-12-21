"""Rebuild both per-run profiles and their comparison from the immutable raw events."""

import json
import os
import sys
from pathlib import Path

if __package__:
    from .analyze import analyze, save_table, records
    from .schema import STAGES as LABELS
else:
    from analyze import analyze, save_table, records
    from schema import STAGES as LABELS


def num(v):
    if v is None:
        return "—"
    return f"{v:,.2f}"


def feedback_policy(paths):
    policies = []
    for folder in paths:
        file = folder / "feedback_policy.json"
        policies.append(json.loads(file.read_text()) if file.exists() else None)
    if policies[0] != policies[1]:
        raise ValueError("Planner feedback policies differ between the two runs")
    return policies[0]


def compare(stock, ultra, dest):
    dest.mkdir(exist_ok=True, parents=True)
    paths = [p.resolve() / "evaluation" for p in (stock, ultra)]

    def same(file):
        a, b = [(p / file).read_bytes() for p in paths]
        assert a == b, file

    # An integrated client has extra source hashes after the two upstream entrypoints.
    def entrypoints(folder):
        lines = (folder / "sources.txt").read_text().splitlines()
        assert len(lines) >= 4
        return [line.split()[0] for line in lines[2:4]]

    assert entrypoints(paths[0]) == entrypoints(paths[1])
    same("result/stateless/system_prompt.txt")
    policy = feedback_policy(paths)
    commands = [
        json.loads((p / "e2e_run_summary.json").read_text())["command"] for p in paths
    ]
    for path, cmd in zip(paths, commands, strict=True):
        if "--model-settings" in cmd:
            idx = cmd.index("--model-settings") + 1
            snapshot = path / "model-settings.json"
            if not snapshot.exists():
                snapshot = Path(cmd[idx].removeprefix("@"))
            cmd[idx] = json.loads(snapshot.read_text())
    assert commands[0][:-1] == commands[1][:-1] and commands[0][-2] == "--output-dir"
    data = [analyze(p) for p in paths]
    assert data[0]["outcome"]["stack"] == "lento"
    variant = data[1]["outcome"]["stack"]
    assert variant in ("lento-ultrafast", "lento-integrated")
    if variant == "lento-integrated":
        assert "ultrafast_bridge.py" in (paths[1] / "sources.txt").read_text()
    assert data[0]["outcome"]["task"] == data[1]["outcome"]["task"]
    for idx, p in enumerate(paths):
        config = next(x for x in records(p / "events.jsonl") if x["name"] == "solve")
        stripped = {
            key: config[key]
            for key in (
                "layout",
                "max_cells",
                "budget",
                "max_tokens",
                "evict",
                "context",
            )
        }
        stripped["observer"] = {
            k: v for k, v in config["observer"].items() if k != "model"
        }
        if idx == 0:
            baseline = stripped
        else:
            assert stripped == baseline
    task = data[0]["outcome"]["task"]
    lines = [
        "# Lento 单样本 Profiling",
        "",
        f"8×A800，{task['suite']}，任务 {task['task']}，seed {task['seed']}。官方 run_e2e_suite.py 与 RPent CLI 在各组运行一次，第二组使用 {variant}。两次的入口文件、系统提示词、控制参数和 Observer 配置已核对，输出目录和服务标识按运行区分。以下耗时单位为 ms。",
        "",
    ]
    if policy:
        lines += [
            "**诊断模式**　两组 Planner 提示词均省略 "
            + "、".join(policy["excluded"])
            + f"。米制位置保留 {policy['decimals']} 位小数。原始回执和时延统计不变。",
            "",
        ]
    if not all(d["outcome"]["valid"] for d in data):
        lines += [
            "**存在 RPent 标记为无效的回合。以下仅作诊断，不能计为正式有效对照。**",
            "",
        ]

    def table(title, items):
        lines.extend(
            ["## " + title, "", "| 指标 | 官方 vLLM | Ultrafast |", "|---|---:|---:|"]
        )
        for label, f in items:
            lines.append("| " + " | ".join([label] + [str(f(d)) for d in data]) + " |")
        lines.append("")

    table(
        "回合核验",
        [
            (
                "环境成功 / RPent 有效",
                lambda d: f"{d['outcome']['success']} / {d['outcome']['valid']}",
            ),
            ("终止原因", lambda d: d["outcome"]["termination_reason"]),
            ("规划轮数", lambda d: d["outcome"]["turns"]),
            ("实际动作 / 仿真 step 调用", lambda d: f"{d['actions']} / {d['steps']}"),
            (
                "Observer 完成 / 错误",
                lambda d: f"{d['observer']['completed']} / {d['observer']['errors']}",
            ),
            ("Observer 中断代码次数", lambda d: d["observer"]["cell_interrupts"]),
            ("RPent 循环时间，秒", lambda d: num(d["outcome"]["elapsed_s"])),
            ("动作执行段合计，秒", lambda d: num(d["motion_s"])),
            ("首次 Planner 调用，含冷启动", lambda d: num(d["cold_ms"])),
            (
                "重决策样本的间隔编号",
                lambda d: ", ".join(map(str, d["first5"]["indices"])) or "—",
            ),
            (
                "vLLM 或自有引擎匹配数 / Planner 调用数",
                lambda d: f"{d['models']['matched']} / {d['models']['requests']}",
            ),
            ("轮末驱逐返回值", lambda d: str(d["evict"])),
        ],
    )
    rows = []

    def breakdown(title, items):
        lines.extend(
            [
                "## " + title,
                "",
                "| 指标 | 官方 n | 官方均值 | 官方 P50 | Ultrafast n | Ultrafast 均值 | Ultrafast P50 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, values in items:
            cols = []
            for role, x in zip(("stock", variant.removeprefix("lento-")), values):
                rows.append(dict(section=title, metric=name, role=role, **x))
                cols.extend([str(x["n"]), num(x.get("mean")), num(x.get("p50"))])
            lines.append("| " + " | ".join([name] + cols) + " |")
        lines.append("")

    breakdown(
        "动作间隔",
        [
            ("全部相邻动作，含采集", [d["raw_all"] for d in data]),
            ("时间顺序前五个相邻动作，含采集", [d["raw5"] for d in data]),
            ("连续执行，无新规划，含采集", [d["direct"] for d in data]),
            ("全部重决策，扣采集", [d["all_replans"]["replan"] for d in data]),
            ("前五个重决策，含采集", [d["first5"]["raw"] for d in data]),
            ("前五个重决策，扣采集", [d["first5"]["replan"] for d in data]),
            (
                "旧脚本范围，前五中有地图刷新且扣采集",
                [d["legacy5"]["replan"] for d in data],
            ),
        ],
    )
    for tag, title in (
        ("first5", "前五个重决策间隔"),
        ("all_replans", "全部重决策间隔"),
    ):

        def stage(k):
            return [d[tag]["breakdown"].get(k, dict(n=0)) for d in data]

        breakdown(
            title + "的分阶段耗时",
            [
                (name, stage(k))
                for k, name in LABELS.items()
                if k != "stage_unmatched" or any(t.get("mean") for t in stage(k))
            ]
            + [("合计，扣采集", [d[tag]["replan"] for d in data])],
        )
        breakdown(
            title + "的交叉检查，不能再加到上表",
            [
                (name, stage(k))
                for k, name in [
                    ("capture_ms", "已扣除的观测采集"),
                    ("before_ms", "首次规划调用前，扣采集"),
                    ("planner_ms", "规划调用累计"),
                    ("after_ms", "末次规划返回至首动作"),
                ]
            ],
        )
    for tag, title in (("first5", "前五个重决策间隔内"), ("all", "全回合含首次冷启动")):

        def model(d):
            return d["models"] if tag == "all" else d[tag]["model"]

        table(
            title + "的 Planner 指标",
            [
                (
                    "匹配 / 调用",
                    lambda d: f"{model(d)['matched']} / {model(d)['requests']}",
                ),
                (
                    "缓存 tokens / 输入 tokens",
                    lambda d: f"{model(d)['cached_tokens']:,} / {model(d)['input_tokens']:,}",
                ),
                ("前缀命中率，%", lambda d: num(model(d)["prefix_pct"])),
                ("Decode，tokens/s", lambda d: num(model(d)["decode_tps"])),
                (
                    "DFlash2 平均接收长度，含首个 token",
                    lambda d: num(model(d)["acceptance_length"]),
                ),
                ("投机计数可核验的请求数", lambda d: model(d)["spec_matched"]),
            ],
        )
        breakdown(
            title + "的单次 Planner 请求",
            [
                (name, [model(d)[k] for d in data])
                for k, name in (
                    ("n", "输入 tokens"),
                    ("computed", "实际计算 Prefill tokens"),
                    ("k", "输出 tokens"),
                    ("prefill_ms", "Prefill 至首 token"),
                    ("decode_ms", "Decode"),
                    ("other_ms", "调用内其他耗时"),
                    ("ms", "Planner 调用"),
                )
            ],
        )
    breakdown(
        "独立调用时长，含异步重叠",
        [
            (name, [d["stages"].get(k, dict(n=0)) for d in data])
            for k, name in (
                ("observer", "Observer API"),
                ("observer_wait", "等待 Observer"),
                ("map", "语义地图刷新合计"),
                ("segmenter", "视觉前端 RPC"),
                ("ground", "Molmo 定位 RPC"),
                ("capture", "观测采集函数"),
                ("render", "相机渲染 RPC"),
            )
        ],
    )
    lines.extend(
        [
            "## 计时与对照限制",
            "",
            "- 相邻动作从上个工具末次 step 返回时刻算到下个工具首次 step 进入。首次规划没有上一动作，单列。剔除运动段后仍有 CPU 处理和仿真数据读写。重决策再扣 RPent 的 capture_s，保留地图、Observer 等待、规划、代码执行与动作准备。",
            "- 按时间选前五个有新规划请求的动作间隔，多次规划合并计时，支持中断后跳过地图的路径。缺少唯一采集边界时不补位。单请求表以请求为单位，分阶段表以间隔为单位，无该阶段记零。各段均值可加，中位数不可加。",
            "- 只计主线程显式等待 Observer 的时间。后台 Observer 调用可以与运动和推理重叠。代码、定位、地图等嵌套耗时已去重。其他开销含序列化、传输、排队、调度等，不能等同 CPU 时间。",
            "- 官方 Prefill 从 vLLM 调度到首 token，Decode 从首 token 到末 token。Ultrafast 分别取设备开始到首 token、首 token 到末 token。两者起点有差异，外层 Planner 调用用相同 RPent 边界计时。速率为输出减每次首 token 后的总数除以 Decode 总时间。",
            "- vLLM 在独立进程轮询引擎计数，按请求时间和输入、输出长度唯一匹配。Ultrafast 使用 GPU 记录并与 RPent 回执逐条核对。命中率按 Planner 命中 token 总数除以输入 token 总数，排除 Observer。未匹配请求不按零命中统计。",
            "- DFlash2 K=7，平均接收长度按 1 + 接收草稿 token 数 / 草稿轮数。vLLM 取无其他 Observer 调用重叠且输出长度校验通过的增量。Ultrafast 使用每个请求的设备统计。",
            "- 两条路径均使用官方 RPent 客户端。Ultrafast 使用贪心验证、固定视觉网格，原先嵌入定制客户端的 GPU 地图、三维反投影和提前预览未启用。单样本轨迹可能不同，结果不代表套件性能。",
            "",
            "## 原始证据",
            "",
        ]
    )
    for role, p in zip(("官方 vLLM", "Ultrafast"), paths):
        rel = os.path.relpath(p, dest)
        lines.append(
            "- "
            + role
            + " "
            + " · ".join(
                f"[{label}]({rel}/{file})"
                for label, file in [
                    ("官方结果", "result/result.json"),
                    ("回合报告", "result/stateless/report.json"),
                    ("逐间隔", "profile/gaps.csv"),
                    ("逐请求", "profile/planner.csv"),
                    ("计时事件", "events.jsonl"),
                    ("汇总", "profile/summary.json"),
                ]
            )
        )
    (dest / "REPORT.md").write_text("\n".join(lines) + "\n")
    save_table(dest / "comparison.csv", rows)
    return data


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
