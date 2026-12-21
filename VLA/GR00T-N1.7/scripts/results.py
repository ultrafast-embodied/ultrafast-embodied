"""Render a compact report using only the current run."""
import math


def timing_actions(tasks, limits):
    """Compare each untimed control output at the timing seed with PyTorch CUDA Graph."""
    failed = []
    worst = dict(relative_action=0., max_action=0., action_rmse=0.)
    count = 0
    for task in tasks:
        pair = task["timing"]
        columns = (pair["fixtures"], pair["seeds"],
                   pair["original_gr00t"]["actions"], pair["4090_best"]["actions"])
        if any(len(items) != 2 for items in columns):
            raise ValueError("Expected two observations per task")
        for frame, seed, ref, test in zip(*columns):
            for value in (ref, test):
                if len(value) != 1 or len(value[0]) != 16 or any(len(row) != 7 for row in value[0]):
                    raise ValueError("Expected 16 seven-dimensional actions")
            gold, out = ([v for row in chunk[0] for v in row] for chunk in (ref, test))
            diff = [x - y for x, y in zip(out, gold)]
            norm = math.hypot(*diff)
            errors = dict(relative_action=norm / max(math.hypot(*gold), 1e-12),
                          max_action=max(map(abs, diff)), action_rmse=norm / math.sqrt(len(diff)))
            if not all(map(math.isfinite, errors.values())):
                raise ValueError("Non-finite action error")
            for key, value in errors.items():
                worst[key] = max(value, worst[key])
            if any(value > limits[key] for key, value in errors.items()):
                failed.append(dict(frame=frame, seed=seed, **errors))
            count += 1
    if count != 20:
        raise ValueError("Expected 20 original and optimized action pairs")
    return dict(total=count, within_limits=count - len(failed), worst=worst, failures=failed)


def markdown(result):
    header = f"**{result['gpu']} · {result['model']}**"
    if result.get("revision"):
        header += f" · `{result['revision'][:12]}`"
    if result["mode"] == "libero":
        scope = "full suite" if result["full_suite"] else "subset"
        return (f"{header}\n\nLIBERO-10 ({scope}) · `{result['variant']}` · "
                f"{result['successes']}/{result['total']} ({result['success_rate']:.1%})\n")
    lines = [header, "", f"Inputs · `{result['input']}`. Validation checks passed."]
    if "frames_checked" in result:
        lines[-1] = f"Decoded actions within tolerance on {result['frames_passed']}/{result['frames_checked']} frames."
        for miss in result["failures"]:
            lines.append(f"- {miss['frame']}, seed {miss['seed']}, relative L2 {miss['relative_action']:.4f}, "
                         f"max absolute {miss['max_action']:.4f}, RMSE {miss['action_rmse']:.4f}")
    if result["mode"] == "verify":
        return "\n".join(lines) + "\n"
    if "prompts" in result:
        lines += ["", "End-to-end latency, per-task percentiles.",
                  "", "| Task (tokens) | Runtime | P50 (ms) | P95 (ms) |", "|---:|---|---:|---:|"]
        for tokens, prompt in result["prompts"].items():
            for name, item in prompt["latency"].items():
                lines.append(f"| {tokens} ({prompt['tokens']}) | {name} | {item['p50_ms']:.3f} | {item['p95_ms']:.3f} |")
        lines += ["", f"Pooled P50 · {result['pooled_p50_ms']['5090_best']:.3f} ms · "
                  f"{result['speedup']:.2f}× vs. BF16 eager."]
    else:
        lines += ["", "| Runtime | Calls | E2E P50 (ms) | E2E P95 (ms) | Model P50 (ms) |",
                  "|---|---:|---:|---:|---:|"]
        names = {"original_gr00t": "PyTorch CUDA Graph", "gr00t_official": "GR00T Official"}
        for key, item in result["latency"].items():
            lines.append(f"| {names.get(key, key)} | {item['n']} | {item['p50_ms']:.3f} | "
                         f"{item['p95_ms']:.3f} | {item['model_p50_ms']:.3f} |")
        if result.get("variant") == "gr00t_official":
            lines += ["", f"Official and staged actions checked on {result['frames_passed']} frames. "
                      f"Maximum absolute difference {result['max_staged_action_error']:.6g}."]
        else:
            check = result["timing_actions"]
            lines += ["", f"Decoded actions within limits at timing seeds · {check['within_limits']}/{check['total']}."]
            if check["failures"]:
                lines.append("See `timing_actions.failures` in `summary.json` for the affected frames and seeds.")
            lines += ["", f"{result['speedup']['original_gr00t']:.2f}× end-to-end vs. PyTorch CUDA Graph."]
        clocks = result["clocks_mhz"]
        lines += ["", f"GPU clock samples · {min(clocks)}–{max(clocks)} MHz ({result['clock_policy']})."]
    return "\n".join(lines) + "\n"
