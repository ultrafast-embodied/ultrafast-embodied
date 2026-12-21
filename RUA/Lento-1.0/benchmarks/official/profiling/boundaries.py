"""Run the upstream CLI with read-only CPython monitoring of selected boundaries."""

import sys
import json
import time
import threading
import os
from pathlib import Path
import atexit

names = {
    "LiberoEnvClient.step": "step",
    "LiberoEnvClient.chunk_step": "step",
    "LentoLiberoToolkit.execute_tool": "act",
    "LentoObservationCache.capture": "capture",
    "ApiStatelessBackend.submit_turn": "planner",
    "AsyncEnvironmentObserver._call_openai": "observer",
    "InferenceContext.evict_planner": "evict",
    "StatelessCodeLoop._compaction_target_tokens": "budget",
    "StatelessCodeLoop.solve": "solve",
    "SemanticMap.refresh": "map",
    "RemoteMap.refresh": "map",
    "RemoteCloud.locate_target": "target",
    "AsyncEnvironmentObserver.end_motion": "end_motion",
    "GrounderClient.ground": "ground",
    "SegmenterClient.perceive": "segmenter",
    "AsyncEnvironmentObserver.await_cell_pending": "observer_wait",
    "MolmoSurfaceGrounding.ground_on_observation": "localize",
    "CodePolicyTools.python": "code",
    "build_fitted_turn_context": "history",
    "LentoObservation.observe_images": "encode",
    "LiberoEnvClient.render_camera": "render",
}
m = sys.monitoring
tool = m.PROFILER_ID
root = os.environ["LENTO_TRACE_ROOT"]


def main_trace():
    folder = Path(os.environ["LENTO_TRACE_DIR"])
    if os.getenv("LENTO_ALIGN_FEEDBACK") == "1":
        import align_feedback

        align_feedback.install()
        (folder / "feedback_policy.json").write_text(json.dumps({
            "excluded": sorted(align_feedback.WALL_TIMES),
            "positions_m": sorted(align_feedback.POSITIONS_M),
            "decimals": align_feedback.DECIMALS,
        }, indent=2) + "\n")
    log = open(folder / "events.jsonl", "x", buffering=1)
    fixed = os.getenv("LENTO_OBSERVER_PROTOCOL") == "step-v1"
    steps = []
    if fixed:
        names["AsyncEnvironmentObserver.submit_act_step"] = "observer_step"
    views = None
    if os.getenv("LENTO_SAVE_PLANNER_VIEWS") == "1":
        views = folder / "planner_views"
        views.mkdir(mode=0o700)

    def begin(code, offset):
        name = names.get(code.co_qualname)
        if not name or not code.co_filename.startswith(root):
            return m.DISABLE
        t = time.perf_counter()
        args = sys._getframe(1).f_locals
        rec = dict(t=t, name=name, ev="start", tid=threading.get_ident())
        if name == "observer_step":
            obj = args["self"]
            if obj.should_observe_mid_act(args["tool_name"], args["arguments"]):
                steps.append([args["cell_index"], args["act_index"], args["step_index"]])
            return
        if name == "act":
            rec["tool"] = args["name"]
        if name == "planner":
            rec["turn"] = args.get("turn")
            if views:
                # Match RPent's final turn file if a submission is retried.
                for i, image in enumerate(args["images"]):
                    (views / f"view_{args['turn']}_{i}.png").write_bytes(image.png_bytes)
        if name == "observer":
            rec["mode"] = args["event"].mode
            rec["request_id"] = args["event"].request_id
            if fixed and rec["mode"] == "mid_act":
                event = args["event"]
                rec["control_steps"] = event.receipt["control_steps"]
                rec["cameras"] = [img.meta["camera"] for img in event.images]
                rec["finger_gap_m"] = event.receipt["telemetry"]["finger_gap_m"]
        if name == "solve":
            obj = args["self"]
            rec.update(
                max_cells=obj.max_cells,
                budget=obj.max_input_tokens,
                max_tokens=obj.backend.max_tokens,
                layout=obj.full_feedback_layout,
                evict=obj.evict_on_turn_end,
                context=bool(obj.inference_context),
                model=obj.backend.model_name,
            )
            if obj.async_observer:
                rec["observer"] = {
                    k: v
                    for k, v in vars(obj.async_observer.config).items()
                    if "key" not in k
                }
        if name == "evict":
            rec.update(turn=args.get("turn"), mode=args.get("mode"))
        log.write(json.dumps(rec, default=str) + "\n")

    def end(code, offset, value):
        name = names.get(code.co_qualname)
        if not name or name == "observer_step" or not code.co_filename.startswith(root):
            return m.DISABLE
        rec = dict(
            t=time.perf_counter(), name=name, ev="end", tid=threading.get_ident()
        )
        if name in ("evict", "budget", "end_motion", "observer_wait"):
            rec["value"] = value
        if name == "capture":
            rec["capture_ms"] = value.capture_s * 1000
        if name == "planner":
            rec.update(
                n=value.input_tokens,
                k=value.output_tokens,
                requests=value.requests,
                cached=value.cached_input_tokens,
            )
        if name == "map":
            rec["timing"] = {
                key: v
                for key, v in sys._getframe(1).f_locals["self"].last_timing.items()
                if key.endswith("_s")
            }
        log.write(json.dumps(rec, default=str) + "\n")

    m.use_tool_id(tool, "cli-boundary")
    m.register_callback(tool, m.events.PY_START, begin)
    m.register_callback(tool, m.events.PY_RETURN, end)
    m.set_events(tool, m.events.PY_START | m.events.PY_RETURN)

    @atexit.register
    def shutdown():
        m.set_events(tool, 0)
        m.free_tool_id(tool)
        log.close()
        if fixed:
            (folder / "observation_steps.json").write_text(json.dumps(steps) + "\n")
