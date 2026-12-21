"""Compare an integrated rollout with an Ultrafast or integrated reference."""

import json
from pathlib import Path
from statistics import mean
import sys

if __package__:
    from .analyze import analyze, records, save_table
else:
    from analyze import analyze, records, save_table


def contention(rows, spans):
    """One row per preview. Match observer spans on host, GPU clocks on rank 0."""
    result = []
    for turn, call in enumerate((r for r in rows if r["role"] == "planner"), 1):
        p = call.get("preview")
        if not p:
            continue
        row = dict(
            turn=turn,
            preview_rows=p["rows"],
            reused=p["reused"],
            planner_padding=call["graph_rows"]
            + call["cached"]
            + p["reused"]
            - call["n"],
            preview_tail_ms=max(0, p["end"] - call["start"]) * 1000,
        )
        if "ms" in call:
            row["preview_to_response_ms"] = (call["start"] - p["begin"]) * 1000 + call[
                "ms"
            ]
        result.append(row)
        post = [
            s
            for s in spans.get("observer", [])
            if s["mode"] == "post_act"
            and s["start"] < p["end"]
            and s["end"] > p["begin"]
        ]
        if len(post) != 1:
            continue
        matches = [
            r
            for r in rows
            if r["role"] == "observer"
            and post[0]["start"] <= r["start"]
            and r["start"] + r["ms"] / 1000 <= post[0]["end"]
        ]
        if len(matches) != 1:
            continue
        obs = matches[0]
        row.update(observer_ms=obs["ms"], observer_n=obs["n"], observer_k=obs["k"])
        if "graph_rows" in obs:
            row["observer_padding"] = obs["graph_rows"] - obs["n"]
        if "device_begin_ns" in obs and p.get("clock_device") == 0:
            a, b = obs["device_begin_ns"], p["device_begin_ns"]
            end = min(a + obs["device_duration_ns"], b + p["device_duration_ns"])
            row["overlap_ms"] = max(0, end - max(a, b)) / 1e6
    return result


def compare(reference, integrated):
    def read(path):
        return json.loads(path.read_text())

    ref, cur = [p.resolve() / "evaluation" for p in (reference, integrated)]
    a = read(ref / "profile/summary.json")
    b = analyze(cur)
    same_client = a["outcome"]["stack"] == "lento-integrated"
    assert same_client or a["outcome"]["stack"] == "lento-ultrafast"
    assert b["outcome"]["stack"] == "lento-integrated"
    assert a["outcome"]["task"] == b["outcome"]["task"]

    def signature(folder):
        rec = next(r for r in records(folder / "events.jsonl") if r["name"] == "solve")
        return (
            [
                line.split()[0]
                for line in (folder / "sources.txt")
                .read_text()
                .splitlines()[2 : None if same_client else 4]
            ],
            (folder / "result/stateless/system_prompt.txt").read_bytes(),
            read(folder / "e2e_run_summary.json")["command"][:-1],
            {
                k: rec[k]
                for k in (
                    "observer",
                    "budget",
                    "max_tokens",
                    "max_cells",
                    "layout",
                    "model",
                    "context",
                    "evict",
                )
            },
        )

    assert signature(ref) == signature(cur), (
        "Launcher, system prompt or client settings changed"
    )
    rows = records(cur.parent / "requests.jsonl")

    def role(k):
        return [x for x in rows if x["role"] == k]

    spans = read(cur / "profile/spans.json")
    pre = [x["preview"] for x in role("planner") if x.get("preview")]
    maps = role("segmenter")
    assert maps and all(x.get("backend") == "gpu_map" for x in maps)
    assert len(spans["map"]) == len(maps)
    assert len(spans.get("target", [])) == len(role("target"))
    cancelled = len(b.get("cancelled_before_dispatch", []))
    assert len(role("observer")) + cancelled == b["observer"]["completed"]
    metrics = []
    header = [
        "# LIBERO-10 单样本接入验证",
        "",
        "两次使用同一份 RUAInfer 测评脚本和 RPent CLI 入口。已核对任务、初态、启动参数、系统提示词、上下文预算和 Observer 配置。集成版在 RPent 客户端启用了扩展，使用相同的成功判定。",
        "",
    ]

    if same_client:
        header[0] = "# LIBERO-10 集成版调度对照"
        header[2] = (
            "两次均使用集成版。已核对任务、初态、测评脚本和客户端源文件清单中的哈希、启动参数、系统提示词、上下文预算和 Observer 配置。"
        )
        header.extend(
            ["", f"对照目录 `{ref.parent.name}`，本次目录 `{cur.parent.name}`。"]
        )

    def show(v):
        if v is None:
            return "—"
        return f"{v:,.2f}" if isinstance(v, float) else str(v)

    def section(title):
        header.extend(
            [
                "",
                "## " + title,
                "",
                "| 指标 | 调整前 | 调整后 |"
                if same_client
                else "| 指标 | 原版客户端 + Ultrafast | 集成版 |",
                "|---|---:|---:|",
            ]
        )

    def metric(name, get):
        vals = [get(x) for x in (a, b)]
        header.append("| " + " | ".join([name, *map(show, vals)]) + " |")
        metrics.append(dict(metric=name, original=vals[0], integrated=vals[1]))

    section("完整回合")
    for key, label in [
        ("environment_success", "环境成功"),
        ("valid", "RPent 有效"),
        ("turns", "Planner 请求数"),
        ("elapsed_s", "闭环时间，秒"),
    ]:
        metric(label, lambda x: x["outcome"][key])
    metric("仿真步数", lambda x: x["steps"])
    metric("Observer 完成数", lambda x: x["observer"]["completed"])
    metric("Observer 错误数", lambda x: x["observer"]["errors"])
    ref_spans = read(ref / "profile/spans.json")

    if same_client:
        section("Observer 与 Planner 预计算")
        data = []
        for key, requests, events in [
            ("before", records(ref.parent / "requests.jsonl"), ref_spans),
            ("after", rows, spans),
        ]:
            samples = contention(requests, events)
            data.extend(dict(run=key, **v) for v in samples)
        save_table(cur.parent / "contention.csv", data)

        def timeouts(x):
            waits = (ref_spans if x is a else spans).get("observer_wait", [])
            if waits and all("value" in w for w in waits):
                return sum(w["value"] is False for w in waits)

        metric("等待达到 600 ms 上限的次数", timeouts)

        def average(x, field):
            selected = [
                d[field]
                for d in data
                if d["run"] == ("before" if x is a else "after") and field in d
            ]
            return mean(selected) if selected else None

        for field, name in (
            ("preview_rows", "平均预计算行数"),
            ("planner_padding", "正式 Planner 平均填充行数，限有预计算的轮次"),
            ("preview_to_response_ms", "预计算开始到正式 Planner 服务返回，ms"),
            ("preview_tail_ms", "正式请求到达后预计算剩余时间，ms"),
            ("observer_ms", "并发的动作后 Observer 服务耗时，ms"),
            ("observer_k", "并发的 Observer 输出 tokens"),
            ("observer_padding", "并发的 Observer 平均填充行数"),
            ("overlap_ms", "两段设备时间线平均重叠，ms"),
        ):
            metric(name, lambda x: average(x, field))
        header.extend(
            [
                "",
                "[逐轮明细](contention.csv) 仅将与预计算相交且能唯一匹配的动作后请求计入并发统计。设备时间取 GPU 0 的时间戳，缺失时留空。预计算剩余时间与正式请求耗时有重叠。",
            ]
        )
        section("闭环阶段")

    def map_elapsed(x):
        samples = (ref_spans if x is a else spans)["map"][1:]
        return mean(item["ms"] for item in samples) if samples else None

    metric("地图刷新均值，含分割和传输，排除两次初始化，ms", map_elapsed)
    for stage, label in [
        ("capture", "采集"),
        ("localize", "定位，含 Molmo"),
        ("observer_wait", "等待 Observer"),
    ]:
        metric(label + " 均值，ms", lambda x: x["stages"].get(stage, {}).get("mean"))
    for window, title in [
        ("first5", "前五次重新决策"),
        ("all_replans", "所有重新决策"),
    ]:
        section(title)
        for key, label in [
            ("n", "间隔样本数"),
            ("mean", "平均间隔，ms"),
            ("p50", "间隔中位数，ms"),
        ]:
            metric(title + label, lambda x: x[window]["replan"].get(key))
        for k, label in [
            ("ms", "正式 Planner 调用，ms"),
            ("prefill_ms", "正式 Prefill，ms"),
            ("decode_ms", "Decode，ms"),
            ("n", "输入 tokens"),
            ("k", "输出 tokens"),
        ]:
            metric(title + "平均 " + label, lambda x: x[window]["model"][k].get("mean"))
        metric(title + "前缀命中率，%", lambda x: x[window]["model"]["prefix_pct"])
    for scope, name in [("first5", "前五次"), ("all_replans", "全部")]:
        section(name + "重决策的分阶段均值")
        for key, label in [
            ("stage_vision", "视觉前端"),
            ("stage_map", "地图其余部分"),
            ("stage_encode", "单独占时的图像编码"),
            ("stage_observer_wait", "等待 Observer"),
            ("stage_history", "历史整理"),
            ("stage_prefill", "正式 Prefill"),
            ("stage_decode", "Decode"),
            ("stage_other", "Planner 其他"),
            ("stage_ground", "定位 RPC"),
            ("stage_localize", "定位其余部分"),
            ("stage_code", "代码执行"),
            ("stage_misc", "其他"),
        ]:
            metric(
                name + " " + label + "，ms",
                lambda x: x[scope]["breakdown"].get(key, {}).get("mean"),
            )
    reused = sum(v["reused"] for v in pre)
    overlaps = sum(
        max(0, min(p["end"], w["end"]) - max(p["launch"], w["start"]))
        for p in pre
        for w in spans.get("observer_wait", [])
    )
    checks = role("verify_initial")
    captures = [x["graph_rows"] for x in role("planner") if x.get("captured")]
    if not all("captured" in x for x in role("planner")):
        captures = [
            int(line.split(", ")[-1].rstrip(")"))
            for line in (cur.parent / "server.log").read_text().splitlines()
            if line.startswith("capturing ('rolling', ")
        ]
    closed = sum(x.get("value") is not None for x in spans.get("end_motion", []))
    boundary = f"采图和地图刷新前结束了 {closed} 次 Mid-Act 监测。"
    if "wake" in spans and "end_motion" not in spans:
        wakes = sum(x.get("value") is not None for x in spans["wake"])
        boundary = f"旧版在动作结束时唤醒了 {wakes} 次待处理的末帧。"
    waits = spans.get("observer_wait", [])
    timed_out = sum(x.get("value") is False for x in waits)
    recorded = all("value" in x for x in waits)
    post = [x for x in spans["observer"] if x["mode"] == "post_act"]
    full_hits = 0
    for call in post:
        matches = [
            v
            for v in role("observer")
            if call["start"] <= v["start"]
            and v["start"] + v["ms"] / 1000 <= call["end"]
        ]
        if len(matches) == 1 and matches[0]["encoder_hits"] == 4:
            full_hits += 1
    header.extend(
        [
            "",
            "## 集成版执行记录",
            "",
            f"- 正式规划开始后首次录制的计算图行数为 {captures}。"
            if captures
            else "- 正式规划期间未发生新计算图录制。",
            f"- 首帧另以同一份 RGB-D 和本地原始掩码核对 CPU 计算。{checks[0]['objects']} 个对象、{checks[0]['relations']} 条关系通过对照，点云最大绝对误差 {checks[0]['max_error_m']:.3g} 米。该检查在初始地图刷新内执行，不在重决策间隔内。"
            if checks
            else "- 本次未启用首帧 CPU 对照。",
            f"- GPU 地图更新 {len(maps)} 次，设备关联阶段平均 {mean(x['association_ms'] for x in maps):.3f} ms。该阶段只覆盖 GPU 更新与摘要复制。",
            f"- GPU 三维定位 {len(role('target'))} 次，其中 {sum(x['resident'] for x in role('target'))} 次复用本帧设备点云。",
            f"- {boundary}记录到 {len(role('observer_views'))} 次 Observer 图像预取。",
            f"- {len(post)} 次动作后 Observer 请求中，可唯一匹配且四张图像全部命中编码缓存的有 {full_hits} 次。命中包含之前缓存的参考图。",
            f"- {len(waits)} 次等待中有 {timed_out} 次达到原版 600 ms 等待上限，后续告警仍由 RPent 处理。"
            if recorded
            else "- 本轮未记录等待函数的返回值。",
            f"- 执行 {len(pre)} 次预览，共计算 {sum(x['rows'] for x in pre):,} 个文本 token，正式请求复用 {reused:,} 个。预览提交至返回与等待 Observer 的主机时间重叠共 {1000 * overlaps:.2f} ms。",
            f"- 预览设备耗时共 {sum(x['first_ms'] for x in pre):.2f} ms。正式 Prefill 列未计这部分提前执行的工作。动作间隔包含预览在关键路径上的开销，不能把重叠时间直接当作加速收益。",
            "",
            "两次均直接使用设备掩码，轨迹和生成长度仍可能变化。"
            if same_client
            else "原版客户端的分割 RPC 在默认共享内存路径下可能覆盖同批次的掩码。集成版直接使用设备上的原始掩码，因而地图和请求内容可能变化。两次运行的差值不能单独归因于硬件执行效率。",
            "",
            "按相邻动作之间需要重新规划的间隔统计，扣除观测采集时间。前缀命中率仅计跨轮复用。每种配置各一条自主轨迹，单样本结果不代表套件成绩。若 valid 为 False，仅用于诊断。",
            "",
            "[逐次请求](requests.jsonl) · [逐轮耗时](evaluation/profile/planner.csv) · [动作间隔](evaluation/profile/gaps.csv) · [官方判定](evaluation/checked.json)",
        ]
    )
    if (cur.parent / "mask_transport.log").is_file():
        header.extend(
            [
                "",
                "[相同 24 张掩码在开启与关闭共享内存响应下的结果](mask_transport.log) · [单元测试](tests.log)",
            ]
        )
    (cur.parent / "REPORT.md").write_text("\n".join(header) + "\n")
    save_table(cur.parent / "comparison.csv", metrics)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
