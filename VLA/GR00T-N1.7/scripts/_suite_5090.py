"""Reproduce the RTX 5090 benchmark, block profile and optimized LIBERO-10 run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from rollouts import run_tasks

FLASH = "f0653da8ed18505d2bd2177c78f9eac6cb6626ee"
CUTLASS = "da5e086dab31d63815acafdac9a9c5893b1c69e2"


def checkout(folder, repo, revision, offline):
    if not folder.exists():
        if offline:
            raise SystemExit(f"Missing offline checkout for {repo} at {folder}")
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            src = Path(tmp) / "checkout"
            git = ["git", "-C", str(src)]
            subprocess.run(["git", "init", "-q", src], check=True)
            subprocess.run(git + ["fetch", "--depth=1", f"https://github.com/{repo}.git",
                                  revision], check=True)
            subprocess.run(git + ["checkout", "--detach", "FETCH_HEAD"], check=True)
            src.rename(folder)
    head = subprocess.check_output(["git", "-C", folder, "rev-parse", "HEAD"], text=True)
    if head.strip() != revision:
        raise SystemExit(f"Expected {repo} at {revision} in {folder}")


def build_flash(cache, env, offline, script):
    flash = cache / ("FlashRT-" + FLASH[:10])
    cutlass = cache / ("cutlass-" + CUTLASS[:10])
    checkout(flash, "flashrt-project/FlashRT", FLASH, offline)
    checkout(cutlass, "NVIDIA/cutlass", CUTLASS, offline)
    env["CUTLASS_DIR"] = str(cutlass)
    subprocess.run(["bash", script, flash],
                   env=env, check=True)
    return flash


def report(folder, data):
    (folder / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    sim = data.get("libero")
    lines = ["# GR00T N1.7 on RTX 5090", "",
             "Task 0 smoke check" if data["smoke"] else "10-task comparison", "",
             "GR00T-N1.7-LIBERO · P50 across all timed calls per runtime.", ""]
    verify = data["verify"]
    lines += [f"Decoded actions within tolerance on {verify['frames_passed']}/{verify['frames_checked']} frames.", ""]
    if verify["failures"]:
        lines += ["See `verify/summary.json` for the per-frame errors.", ""]
    if sim:
        lines += ["LIBERO-10 (fine-tuned 5090_best only)  "
                  f"{sim['successes']}/{sim['total']} ({sim['success_rate']:.1%})", ""]
    else:
        lines += ["LIBERO-10 simulation skipped.", ""]
    for name in ("benchmark", "profile"):
        lines += ["## " + name.title(), ""]
        lines.extend((folder / name / "results.md").read_text().splitlines()[2:])
    (folder / "results.md").write_text("\n".join(lines) + "\n")


def run(opts, q, driver):
    """Run the 5090 suite with the shared launcher's input and cache options."""
    cache, gpu = opts.cache, "5090"
    if not shutil.which("cmake"):
        raise SystemExit("Install CMake before starting.")
    nvcc = q.toolkit(gpu)
    cache.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="suite-5090-", dir=cache))
    print(f"Run directory: {folder}", flush=True)
    bench = argparse.Namespace(**vars(opts))
    bench.benchmark_all, bench.libero = True, False
    py, packages = q.environment(bench, gpu, nvcc)
    data = dict(gpu=gpu, driver=driver, nvcc=nvcc, packages=packages,
                isaac=q.ISAAC, cosmos=q.COSMOS, flashrt=FLASH, cutlass=CUTLASS,
                checkpoint=q.LIBERO_MODEL, smoke=opts.smoke)
    with ThreadPoolExecutor(max_workers=1) as pool:
        flash = pool.submit(build_flash, cache, os.environ.copy(), opts.offline,
                            q.version(gpu) / "scripts/build_flashrt.sh")
        q.prepare_inputs(bench, gpu, py)
        subprocess.run(["bash", q.version(gpu) / "scripts/build.sh"], check=True)
        bench.flashrt = flash.result()
    if not (bench.flashrt / "flash_rt").is_dir():
        raise SystemExit("Missing flash_rt in the pinned FlashRT checkout")
    if opts.setup_only:
        if opts.libero:
            data["libero"] = run_tasks(opts, gpu, py, folder)
        data["prepared"] = True
        (folder / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        print(f"PREPARED: {folder / 'summary.json'}")
        return
    verify = argparse.Namespace(**vars(opts))
    verify.libero, verify.verify_only = False, True
    profile = argparse.Namespace(**vars(bench))
    profile.benchmark_all, profile.profile = False, True
    for name, args in (("verify", verify), ("benchmark", bench), ("profile", profile)):
        print(f"Running {name}", flush=True)
        path = folder / name
        path.mkdir()
        data[name] = q.run_5090(args, path, py, build=False)
        (path / "summary.json").write_text(json.dumps(data[name], indent=2, allow_nan=False) + "\n")
    if data["verify"]["failures"]:
        print("WARNING - action checks failed. See", folder / "verify/summary.json", flush=True)
    if opts.libero:
        total = len(opts.tasks) * opts.episodes
        print(f"Running LIBERO-10 with 5090_best, {total} episodes", flush=True)
        data["libero"] = run_tasks(opts, gpu, py, folder)
        score = data["libero"]
        if score["total"] != total or score["variant"] != "5090_best":
            raise ValueError("Incomplete or unexpected LIBERO run")
    report(folder, data)
    if data["verify"]["failures"]:
        raise SystemExit(f"Action checks failed. Results: {folder / 'summary.json'}")
    if opts.libero:
        print(f"LIBERO-10: {score['successes']}/{score['total']} ({score['success_rate']:.1%})")
    print(f"COMPLETED: {folder / 'summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", choices=["5090"], default="5090")
    parser.add_argument("--smoke", action="store_true", help="task 0, 20 calls, one episode per task")
    parser.add_argument("--skip-libero", action="store_true", help="Finish after verification, benchmark and block profile")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/gr00t-libero")
    opts = parser.parse_args()
    # The original standalone command includes simulation unless explicitly skipped.
    from quickstart import main as quickstart
    argv = ["--gpu", opts.gpu, "--baselines", "all", "--cache", str(opts.cache)]
    if opts.smoke:
        argv.append("--smoke")
    if not opts.skip_libero:
        argv.append("--libero")
        if opts.smoke:
            argv.extend(["--tasks", *map(str, range(10))])
    quickstart(argv)


if __name__ == "__main__":
    main()
