"""Stable runtime identifiers and the ordered, non-overlapping latency breakdown."""

STACKS = {"stock": "lento", "integrated": "lento-integrated"}
STAGES = {
    "stage_vision": "视觉前端，含传输",
    "stage_map": "地图更新其余部分",
    "stage_encode": "独占的图像编码",
    "stage_observer_wait": "主线程等待 Observer",
    "stage_history": "历史整理及压缩",
    "stage_prefill": "正式 Planner Prefill",
    "stage_decode": "Planner Decode",
    "stage_other": "Planner 其余耗时",
    "stage_unmatched": "无法拆分的 Planner 请求",
    "stage_ground": "Molmo 定位 RPC",
    "stage_localize": "三维定位其余部分",
    "stage_code": "执行代码与动作准备",
    "stage_misc": "其他",
}
