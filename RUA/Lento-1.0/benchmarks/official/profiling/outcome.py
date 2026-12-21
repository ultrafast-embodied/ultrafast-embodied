"""Validate the official launcher and result files without overriding validity."""

from collections import Counter
import json


def check(folder, *, diagnostic=False):
    def load(file):
        return json.loads((folder / file).read_text())

    launch = load("e2e_run_summary.json")
    failed = bool(launch["returncode"] or launch["status"] != "ok")
    if failed and not diagnostic:
        raise ValueError("RUAInfer E2E launcher failed")
    if launch["command"] != load("dry_run.json")["command"]:
        raise ValueError("The executed command differs from the dry run")
    result = load("result/result.json")
    report = load("result/stateless/report.json")
    task = result["task"]
    for flag in ("suite", "task", "seed"):
        cmd = launch["command"]
        if str(task[flag]) != cmd[cmd.index("--" + flag) + 1]:
            raise ValueError(f"RPent returned unexpected {flag}")
    keys = (
        "task",
        "success",
        "environment_success",
        "valid",
        "termination_reason",
        "stop_info",
        "planner_error",
    )
    summary = {k: result[k] for k in keys}
    summary.update(
        stack=launch["stack"]["stack"],
        turns=report["turns"],
        calls=report["calls"],
        elapsed_s=report["elapsed_s"],
        tokens=report["tokens"],
    )
    if launch["stack"]["roles"] != load("manifest.json")["roles"]:
        raise ValueError("Service roles changed during launch")
    if summary["stack"] in ("lento-ultrafast", "lento-integrated"):
        rows = [
            json.loads(line)
            for line in (folder.parent / "requests.jsonl").read_text().splitlines()
        ]
        summary["served"] = dict(Counter(row["role"] for row in rows))
        planner = [row for row in rows if row["role"] == "planner"]
        summary["resident_turns"] = sum(row["resident"] for row in planner)
        for field, name in [
            ("n", "input"),
            ("k", "output"),
            ("cached", "cached_input"),
        ]:
            if sum(row[field] for row in planner) != report["tokens"][name]:
                raise ValueError(f"Server and RPent disagree on {name} tokens")
        if not planner:
            raise ValueError("No Ultrafast planner requests")
    summary["eligible_for_aggregation"] = (
        not failed and result["valid"] is True and not result["planner_error"]
    )
    if diagnostic:
        summary["launcher_returncode"] = launch["returncode"]
        summary["launcher_status"] = launch["status"]
        summary["eligible_for_aggregation"] = False
        (folder / "diagnostic.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary
    print(json.dumps(summary, indent=2))
    (folder / "checked.json").write_text(json.dumps(summary, indent=2) + "\n")
    if result["planner_error"] or not report["turns"]:
        raise ValueError("RPent did not complete a normal planning loop")
    return summary
