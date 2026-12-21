"""Standalone stage comparison. All numbers are derived from recorded spans."""

from html import escape
from pathlib import Path
import csv
import json
from statistics import mean
import sys

COLORS = ["#1750a0", "#10a697", "#f2ad40", "#8272c6", "#de7055", "#8997a8"]
GROUPS = [
    ("Prefill", ("prefill",)),
    ("Decode", ("decode",)),
    ("视觉与地图", ("vision", "map")),
    ("等待 Observer", ("observer_wait",)),
    ("目标定位", ("ground", "localize")),
    ("其余开销", ("code", "misc", "history", "encode", "other", "unmatched")),
]
STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f2f5f9;color:#182f4d;font:15px/1.6 system-ui,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1080px;margin:auto;padding:38px 24px}
header{border-top:4px solid #1750a0;padding:18px 0 4px}
h1{font-size:clamp(26px,4vw,38px);margin:0;letter-spacing:-1px}
h2{font-size:20px;margin:6px 0 14px}
p,small{color:#52667d}
small{font-size:13px}
section{background:white;padding:24px;border:1px solid #dfe5ee;border-radius:13px;margin:18px 0}
label{display:inline-block;cursor:pointer;padding:8px 14px;color:#294866;font-weight:600;border-radius:8px}
input{position:absolute;opacity:0}
input:focus-visible+label{outline:2px solid #1750a0}
input:checked+label{background:#19385d;color:white}
.panel{display:none}
#first:checked~.first,#all:checked~.all{display:block}
.legend{display:flex;gap:8px 16px;flex-wrap:wrap;margin-bottom:18px}
i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:6px}
details{border-bottom:1px solid #edf1f6}
summary{cursor:pointer;display:grid;grid-template-columns:120px minmax(60px,1fr) 90px;align-items:center;gap:12px;padding:9px 0}
summary:hover{background:#f6f9fd}summary::-webkit-details-marker{display:none}
.bar{display:flex;background:#f0f3f7;border-radius:4px;overflow:hidden;height:19px}
.big .bar{height:32px}
.val{text-align:right;font-weight:650}
h3{font-size:16px;margin:24px 0 4px}
.warn{background:#fff0d7;color:#734514;padding:12px;border-radius:6px}
.wrap{overflow:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap}
th,td{border-bottom:1px solid #e6ebf1;padding:7px 10px;text-align:right}
th{font-weight:600;color:#536982}td:first-child,th:first-child{text-align:left}
@media(max-width:650px){main{padding:16px 10px}section{padding:14px}summary{grid-template-columns:85px minmax(35px,1fr) 63px;gap:6px;font-size:13px}}
"""


def load(folder, label):
    directory = folder / "evaluation/profile"
    data = json.loads((directory / "summary.json").read_text())

    def rows(name):
        with (directory / name).open() as f:
            return list(csv.DictReader(f))

    return label, data, rows("gaps.csv"), rows("planner.csv")


def table(head, rows):
    def tr(row, tag):
        return (
            "<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in row) + "</tr>"
        )

    return (
        '<div class="wrap"><table><thead>'
        + tr(head, "th")
        + "</thead><tbody>"
        + "".join(tr(row, "td") for row in rows)
        + "</tbody></table></div>"
    )


def panel(both, scope, css):
    def group(g):
        return [sum(float(g["stage_" + col]) for col in keys) for _, keys in GROUPS]

    profiles = []
    for label, data, gaps, plans in both:
        sub = data[scope]
        selected = [r for r in gaps if int(r["gap"]) in sub["indices"]]
        values = [group(r) for r in selected]
        avgs = [mean(col) for col in zip(*values)] if values else []
        profiles.append((label, sub, selected, values, avgs))
    maximum = max(
        [sum(vals) for _, _, _, values, _ in profiles for vals in values] + [1]
    )
    max_mean = max([sum(p[-1]) for p in profiles] + [1])

    def bar(label, values, limit, description):
        if not values:
            return "<p>本组无可用间隔</p>"
        blocks = "".join(
            f'<span title="{name} {v:.2f} ms" style="width:{max(v, 0) * 100 / limit:.5f}%;background:{c}"></span>'
            for (name, _), v, c in zip(GROUPS, values, COLORS)
        )
        return (
            f'<details><summary><span>{label}</span><span class="bar">{blocks}</span><span class="val">{sum(values):,.0f}</span></summary><small>{description}</small>'
            + table([g[0] for g in GROUPS], [[f"{v:.2f}" for v in values]])
            + "</details>"
        )

    html = f'<div class="panel {css}"><section><h2>重新决策间隔 · ms</h2>'
    rows = []
    for label, sub, selected, _, _ in profiles:
        s = sub["replan"]
        rows.append(
            [
                label,
                len(selected),
                sub["model"]["requests"],
                *[f"{s[k]:,.2f}" if k in s else "—" for k in ("mean", "p50")],
            ]
        )
    html += table(["路径", "间隔数", "Planner 调用", "均值", "中位数"], rows)
    html += (
        '<h3>平均每个间隔的构成</h3><div class="legend">'
        + "".join(
            f'<span><i style="background:{c}"></i>{name}</span>'
            for (name, _), c in zip(GROUPS, COLORS)
        )
        + '</div><div class="big">'
    )
    for label, sub, _, _, avgs in profiles:
        html += bar(label, avgs, max_mean, "各阶段按间隔取均值，无该阶段的间隔计零。")
    html += "</div><p>点击色条展开分项。各段按类别堆叠，长度表示耗时。已扣除动作执行与观测采集。</p></section>"
    html += "<section><h2>单次 Planner 调用</h2>"
    model_rows = []
    for label, sub, *_ in profiles:
        m = sub["model"]
        if not m["matched"]:
            continue
        model_rows.append(
            [
                label,
                m["matched"],
                f"{m['prefix_pct']:.2f}%",
                *[
                    f"{m[k]['mean']:,.1f}"
                    for k in ("computed", "k", "prefill_ms", "decode_ms", "ms")
                ],
            ]
        )
    html += table(
        [
            "路径",
            "匹配数",
            "缓存命中",
            "实算输入",
            "输出",
            "Prefill ms",
            "Decode ms",
            "调用 ms",
        ],
        model_rows,
    )
    html += "<small>缓存按命中 token 总数除以 Planner 输入 token 总数计算。长度和时间为每次请求的均值。</small></section>"
    html += "<section><h2>逐间隔检查 · ms</h2><small>编号按所有相邻动作排序。两条路径共用一个长度标尺，动作序列可以不同。</small>"
    for label, sub, selected, values, _ in profiles:
        html += f"<h3>{label}</h3>"
        for r, v in zip(selected, values):
            desc = f"{r['previous']} → {r['following']} · Planner 轮次 {r['turns']} · 采集 {float(r['capture_ms']):.1f} ms · 含采集 {float(r['gap_ms']):.1f} ms"
            html += bar(f"间隔 {r['gap']}", v, maximum, escape(desc))
    return html + "</section></div>"


def render(a, b, out):
    both = [load(a, "官方 vLLM"), load(b, "Ultrafast")]
    task = both[0][1]["outcome"]["task"]
    text = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lento · LIBERO-10 Profiling</title><style>{STYLE}</style><main><header><small>8 × A800　 /　LIBERO-10　 /　TASK {task["task"]}　 /　SEED {task["seed"]}</small><h1>Lento 动作间延迟</h1>
<p>官方 RPent 控制循环 · 两种推理服务各一次自主决策。单样本仅用于定位耗时，不能推断套件加速比。</p></header>"""
    for label, d, _, _ in both:
        if not d["outcome"]["valid"]:
            text += (
                f'<p class="warn">{label} 的 RPent 标记为 valid=false，保留作诊断。</p>'
            )
    text += '<input name="scope" id="first" type="radio" checked><label for="first">前五个重决策间隔</label><input name="scope" id="all" type="radio"><label for="all">全部重决策间隔</label>'
    text += panel(both, "first5", "first") + panel(both, "all_replans", "all")
    text += "<section><h2>全程 · 含采集的原始动作间隔</h2>"
    text += table(
        ["路径", "环境成功", "有效", "动作数", "间隔数", "均值 ms", "中位数 ms"],
        [
            [
                name,
                d["outcome"]["success"],
                d["outcome"]["valid"],
                d["actions"],
                d["raw_all"]["n"],
                *[
                    f"{d['raw_all'][k]:,.2f}" if k in d["raw_all"] else "—"
                    for k in ("mean", "p50")
                ],
            ]
            for name, d, _, _ in both
        ],
    )
    text += "<p>原始间隔从上一动作末次 step 返回到下一动作首次 step 进入，含连续动作。上方重决策指标只取间隔中发起了新规划的样本，扣除采集，保留显式等待 Observer 的时间。</p><small>官方 Prefill 从 vLLM 调度计到首 token，Ultrafast 从设备启动计到首 token。Decode 均计首 token 至末 token。其余开销包含代码执行、历史处理、请求传输和调度。</small></section></main></html>"
    (out / "profile.html").write_text(text)


if __name__ == "__main__":
    render(*map(Path, sys.argv[1:]))
