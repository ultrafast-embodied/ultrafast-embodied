"""Write the paired and pooled latency tables next to the rolling suite summaries."""

from pathlib import Path
import json
import sys

if __package__:
    from .schema import STAGES, STACKS
else:
    from schema import STAGES, STACKS


def num(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:,.2f}"
    return str(v)


def fmt(data):
    return " / ".join(num(data.get(k)) for k in ("n", "mean", "p50"))


def render(dest, info):
    a, b = [info[k] for k in STACKS]
    complete = a["episodes"] == b["episodes"] == 50 and not info["missing_profiles"]
    status = "" if complete else "（进行中）"
    if not complete and (dest / "PAUSED").is_file():
        status = f"（已暂停，官方 {a['episodes']} 局，Ultrafast {b['episodes']} 局）"
    lines = [
        "# LIBERO-10 双路径 Profiling" + status,
        "",
        "两组都使用官方 RUAInfer E2E 启动器、RPent CLI、standard LIBERO、异步 Observer、Molmo 定位和语义地图。任务 0–9 各用初态 0–4。相同任务与初态的启动器、CLI、命令参数、系统提示词及控制参数经过核对。每次启动独立的客户端和仿真器，组内服务常驻，不额外清空跨回合前缀缓存。",
        "",
        "官方组使用上游 A800 配置和 vLLM，Qwen TP8、DFlash2 K=7、max_num_batched_tokens=32768、max_num_seqs=2。Ultrafast 组为集成版，包含外围 CUDA 优化、GPU 地图、异步预计算和调度改动。两条自主轨迹可以不同，差值反映整套实现。",
        "",
    ]

    def table(title, rows):
        lines.extend(
            [
                "## " + title,
                "",
                "| 指标 | 官方 vLLM | Ultrafast 集成版 |",
                "|---|---:|---:|",
            ]
        )
        for key, fn in rows:
            lines.append("| " + " | ".join([key, num(fn(a)), num(fn(b))]) + " |")
        lines.append("")

    table(
        "回合与有效性",
        [
            ("已分析的 rollout", lambda x: x["episodes"]),
            ("环境成功，含无效回合", lambda x: x["success"]),
            ("RPent valid", lambda x: x["valid"]),
            ("valid 且无 Planner 错误", lambda x: x["eligible"]),
            ("有效回合内环境成功", lambda x: x["eligible_success"]),
            ("Planner 调用数", lambda x: x["turns"]),
            ("仿真步数", lambda x: x["steps"]),
            (
                "等待 Observer 达上限次数 / 等待总次数",
                lambda x: f"{x['timeouts']} / {x['waits']}",
            ),
            ("单局闭环均值，秒", lambda x: x["elapsed"].get("mean")),
            ("首次 Planner 调用，样本数 / 均值 / 中位数，ms", lambda x: fmt(x["cold"])),
        ],
    )
    if info["missing_profiles"]:
        lines.append(
            "已生成原始结果但尚未完成分析的目录为 "
            + "、".join(info["missing_profiles"])
            + "。\n"
        )
    lines.extend(
        [
            "以相邻两段动作之间上一动作最后一个仿真步返回到下一动作首个仿真步开始为边界，保留包含重新决策的间隔。每局按时间取前五个，再核对是否仅有一次可扣除的观测采集，不能扣除的跳过且不后补。首轮规划、动作自身仿真耗时不计入。一次间隔内多次 Planner 调用仍算一个间隔。按样本直接合并计算，未对各局均值再平均。",
            "",
            "以下三列数字依次为样本数、平均值、中位数。耗时单位为 ms。",
            "",
        ]
    )
    table(
        "重新决策动作间隔",
        [
            ("每局前五次，所有可计时回合", lambda x: fmt(x["first5"]["interval"])),
            ("每局前五次，有效回合", lambda x: fmt(x["valid5"]["interval"])),
            (
                "双方同任务、初态、决策序号均可计时",
                lambda x: fmt(x["paired"]["interval"]),
            ),
            ("双方均有效且同序号可计时", lambda x: fmt(x["paired_valid"]["interval"])),
            (
                "全程重新决策，所有可计时回合",
                lambda x: fmt(x["all_replans"]["interval"]),
            ),
            ("原始前五个动作间隔，含连续动作及采集", lambda x: fmt(x["raw5"])),
            (
                "前五次中未产生的间隔数",
                lambda x: x["first5"]["counts"].get("no_more_decisions", 0),
            ),
            (
                "前五次中缺采集计时或边界不符",
                lambda x: x["first5"]["counts"].get("capture_or_boundary", 0),
            ),
        ],
    )
    for which, name in (
        ("first5", "每局前五次，所有可计时回合"),
        ("valid5", "每局前五次，有效回合"),
        ("all_replans", "全程重新决策"),
    ):
        for x in [a, b]:
            if x[which]["interval"]["n"]:
                assert (
                    abs(
                        sum(x[which]["stages"][k]["mean"] for k in STAGES)
                        - x[which]["interval"]["mean"]
                    )
                    < 0.01
                )
        table(
            name + "的阶段均值，ms",
            [
                (label, lambda x, k=k: x[which]["stages"][k].get("mean"))
                for k, label in STAGES.items()
            ]
            + [
                ("合计", lambda x: x[which]["interval"].get("mean")),
                (
                    "其中正式 Planner 调用合计",
                    lambda x: x[which]["stages"]["planner_ms"].get("mean"),
                ),
                (
                    "已扣除的采集耗时",
                    lambda x: x[which]["stages"]["capture_ms"].get("mean"),
                ),
            ],
        )
        table(
            name + "的 Planner 指标",
            [
                ("Planner 总调用数", lambda x: x[which]["model"]["requests"]),
                ("引擎计时匹配数", lambda x: x[which]["model"]["matched"]),
                ("平均输入 tokens", lambda x: x[which]["model"]["n"].get("mean")),
                (
                    "平均实际计算 Prefill tokens，含同轮预计算复用部分",
                    lambda x: x[which]["model"]["computed"].get("mean"),
                ),
                ("跨轮前缀命中率，%", lambda x: x[which]["model"]["prefix_pct"]),
                ("平均输出 tokens", lambda x: x[which]["model"]["k"].get("mean")),
                ("Decode 速率，tokens/s", lambda x: x[which]["model"]["decode_tps"]),
                ("DFlash2 统计匹配数", lambda x: x[which]["model"]["spec_matched"]),
                (
                    "平均接收长度，含保底 token",
                    lambda x: x[which]["model"]["acceptance_length"],
                ),
                ("预计算总行数", lambda x: x[which]["preview_rows"]),
                ("正式请求复用预计算 tokens", lambda x: x[which]["preview_reused"]),
            ],
        )
    table(
        "分任务前五次，样本数 / 均值 / 中位数，ms",
        [(str(t), lambda x, t=t: fmt(x["by_task"][t])) for t in range(10)],
    )
    lines.extend(
        [
            "## 统计说明",
            "",
            "- 所有可计时回合用于复现原有延迟口径，含 RPent 标记无效的诊断数据。正式有效子集要求 valid 为真且无 Planner 错误，环境成功单列。配对仅匹配任务、初态和决策序号，不能保证生成的动作相同。",
            "- 主线程等待 Observer 与 Planner 预计算存在重叠。正式 Prefill 只计最终请求，预计算单列，避免在关键路径上重复加总。分阶段表按墙钟时间拆分，未匹配请求列入未拆分项。",
            "- 引擎指标只对可匹配的正式 Planner 请求计算。前缀命中率按总 token 数加权，实际计算量为输入减跨轮命中，未计图填充或被丢弃的预计算。Decode 速率为各请求首 token 之后的总输出数除以总 Decode 时间。平均接收长度按 1 加接受的草稿 token 总数除以草稿轮数计算。",
            "- 地图、定位与接口时间可含 CPU、GPU 和传输。分项中位数不能相加。",
            "",
            "[逐局](profiles/episodes.csv) · [逐间隔](profiles/intervals.csv) · [逐请求](profiles/planner.csv) · [汇总](profiles/summary.json) · [初态清单](initial_states.json) · [进度](progress.log)",
            "",
        ]
    )
    tmp = dest / "REPORT.tmp"
    tmp.write_text("\n".join(lines))
    tmp.replace(dest / "REPORT.md")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    render(root, json.loads((root / "profiles/summary.json").read_text()))
