"""Steps 2 and 3 of reproduce/: answer the questions on the GPU with the project's own scripts, then score the answers.

Usage (from the repository root, in the vLLM environment that reproduce/tools/helpers.py makes; the notebooks in
reproduce/ do all of this):
    python reproduce/tools/gpu_runs.py --models qwen3-1.7b --precisions fp16 int8 nf4 gptq awq \
        --tasks bfcl-free bfcl-constrained --limit 5 --results-dir <new folder>

For every config (configs/<model>_<precision>.yaml) it gets the weights: FP16 and NF4 from the pinned Hugging Face
model (vLLM makes NF4 while loading), INT8 made here by src/quantize.py, GPTQ and AWQ downloaded from the project's
Hugging Face repositories at the commit used for the paper. Then for each task it runs src/run_eval.py and
src/score.py, or src/latency.py for "latency". This is the code of notebooks 03-08, in one place.

Tasks: bfcl-free, bfcl-constrained (BFCL's 1,390 non-live questions), stress-free, stress-constrained (the 175-question
schema-stress suite), latency (35 questions one at a time, both decoding modes). The precision fp16-kv8 (FP16 weights,
8-bit KV cache) was run in free decoding only, so its constrained tasks are skipped.

New results go to --results-dir, never over the saved ones in results/. A run that is already complete there is
skipped, so a stopped session can simply be started again.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
MODELS = ["qwen3-1.7b", "qwen3-4b", "qwen3-8b", "llama-3.2-1b", "llama-3.2-3b"]
PRECISIONS = ["fp16", "int8", "nf4", "gptq", "awq", "fp16-kv8"]
TASKS = {  # task -> (questions, decoding mode)
    "bfcl-free": ("non_live", "free"),
    "bfcl-constrained": ("non_live", "constrained"),
    "stress-free": ("stress", "free"),
    "stress-constrained": ("stress", "constrained"),
}
ALL_TASKS = list(TASKS) + ["latency"]

# The 4-bit checkpoints of the paper (Update 6: AWQ, Update 9: GPTQ), public on Hugging Face, pinned to the commit used
HF_CHECKPOINT_USER = "shawalkabir"
CHECKPOINT_COMMITS = {
    "qwen3-1.7b_gptq": "7803089b341f86527b23c2a49f9bd4cc95662352",
    "qwen3-4b_gptq": "a82f18018d851518178ef4ce6cae34118c55da21",
    "qwen3-8b_gptq": "bec7853f0aae7bd4b51c30b6301f386caf584f53",
    "llama-3.2-1b_gptq": "b14742c0f416130b2e2ce2c595be390f15463c2b",
    "llama-3.2-3b_gptq": "59872d087ea389a4a30197553d7fe1b6d82770e7",
    "qwen3-1.7b_awq": "3cc45f1ddb6c1fcd967a26f5b649556d884360f2",
    "qwen3-4b_awq": "e8a7317cb3f6f927bea3e442b00e487d4a2d9ec1",
    "qwen3-8b_awq": "6f1d2a83ad23b41709e98366253f7f86fcf0a9ea",
    "llama-3.2-1b_awq": "e8cd172864e551542651600ebfbcbfc667328c90",
    "llama-3.2-3b_awq": "6f9fd9e999f07abdfe75085e85e0f9f784cad923",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--precisions", nargs="+", default=PRECISIONS[:5], choices=PRECISIONS)
    parser.add_argument("--tasks", nargs="+", default=["bfcl-free"], choices=ALL_TASKS)
    parser.add_argument("--limit", type=int, help="only the first N questions of each category (default: all)")
    parser.add_argument("--latency-per-category", type=int, default=5,
                        help="timed questions per BFCL category for the latency task (default 5, as in the paper)")
    parser.add_argument("--results-dir", required=True, type=Path, help="where the new results go")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path.home() / "checkpoints",
                        help="where INT8, GPTQ and AWQ checkpoints are kept while they are needed")
    parser.add_argument("--delete-models", action="store_true",
                        help="delete each checkpoint after its runs and each model after its last run (saves disk)")
    parser.add_argument("--run-timeout-min", type=int, default=None,
                        help="stop one run after this many minutes (default: 30 with --limit, else 240)")
    return parser.parse_args()


# ---- GPU ------------------------------------------------------------------------------------------------------------

def gpus():
    """[(total MiB, free MiB)] for each GPU."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return [tuple(int(x) for x in line.split(",")) for line in out.strip().splitlines()]


def wait_for_free_gpus(limit_mib=1000, wait_s=120):
    """A finished run should leave the GPUs empty; wait briefly if they are not yet."""
    start = time.time()
    while time.time() - start < wait_s:
        if all(total - free < limit_mib for total, free in gpus()):
            return
        time.sleep(5)


def config_for_this_machine(config, cfg, config_dir):
    """The config to use here. If other programs (such as the screen of a desktop PC) already use GPU memory, vLLM
    would refuse to start with the config's share of the memory, so a copy with a smaller share is written. The file
    keeps its name, so the run id and the checkpoint folder stay the same. Only the room for the KV cache changes."""
    wait_for_free_gpus()
    tp = cfg.get("tensor_parallel_size", 1)
    room = min(free / total for total, free in gpus()[:tp]) - 0.03
    if cfg["gpu_memory_utilization"] <= room:
        return config
    changed = {**cfg, "gpu_memory_utilization": round(room, 2)}
    path = config_dir / config.name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(changed, f, sort_keys=False)
    print(f"  Note: part of the GPU memory is in use already, so this run uses {room:.2f} of it instead of "
          f"{cfg['gpu_memory_utilization']} (config copy: {path}). Only the KV-cache room changes.")
    return path


# ---- runs -----------------------------------------------------------------------------------------------------------

def tail(path, n=25):
    with open(path, encoding="utf-8", errors="replace") as f:
        return "".join(f.readlines()[-n:])


def run_logged(args, log, timeout_min):
    """Runs a script of the repository in this environment; returns its exit code, or None after a timeout."""
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        try:
            return subprocess.run([sys.executable, *map(str, args)], cwd=REPO, stdout=f, stderr=subprocess.STDOUT,
                                  timeout=timeout_min * 60).returncode
        except subprocess.TimeoutExpired:
            print(f"  stopped after {timeout_min} minutes")
            return None


def run_id_of(stem, task, limit):
    questions, mode = TASKS[task]
    return f"{stem}_{mode}" + ("_stress" if questions == "stress" else "") + (f"_limit{limit}" if limit else "")


def is_done(results, run_id):
    raw, meta, scores = (results / "raw" / f"{run_id}.jsonl", results / "meta" / f"{run_id}.json",
                         results / "scores" / f"{run_id}.jsonl")
    if not (raw.exists() and meta.exists() and scores.exists()):
        return False
    with open(raw, encoding="utf-8") as f, open(scores, encoding="utf-8") as g:
        return sum(1 for _ in f) == sum(1 for _ in g)


def get_checkpoint(config, cfg, stem, log):
    """INT8: made by src/quantize.py. GPTQ and AWQ: downloaded at the pinned commit. Returns True if it is ready."""
    target = Path(os.environ["CHECKPOINT_DIR"]) / stem
    if (target / "quantize_info.json").exists():
        return True
    method = cfg["quantize"]["method"]
    if method in ("gptq", "awq"):
        from huggingface_hub import snapshot_download
        repo_id = f"{HF_CHECKPOINT_USER}/{cfg['model'].split('/')[-1]}-{method.upper()}-W4A16-g128"
        with open(log, "w", encoding="utf-8") as f:
            try:
                snapshot_download(repo_id, revision=CHECKPOINT_COMMITS[stem], local_dir=target,
                                  token=os.environ.get("HF_TOKEN") or None)
                f.write(f"Downloaded {repo_id} at {CHECKPOINT_COMMITS[stem][:7]}\n")
                return True
            except Exception as e:
                f.write(f"Could not download {repo_id}: {type(e).__name__}: {str(e)[:500]}\n")
                return False
    return run_logged(["src/quantize.py", "--config", config], log, 30) == 0


def model_access(model, revision):
    """None if the model's files can be downloaded, else the reason."""
    from huggingface_hub import hf_hub_download
    try:
        hf_hub_download(model, "config.json", revision=revision, token=os.environ.get("HF_TOKEN") or None)
        return None
    except Exception as e:
        return f"{type(e).__name__}: {str(e)[:200]}"


def main():
    args = parse_args()
    results = args.results_dir.resolve()
    logs = results / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    os.environ["CHECKPOINT_DIR"] = str(args.checkpoint_dir.resolve())
    run_timeout = args.run_timeout_min or (30 if args.limit else 240)
    n_gpus = len(gpus())

    # What to run: (config, cfg, [tasks])
    plan, skipped = [], []
    access = {}
    for model in args.models:
        for precision in args.precisions:
            config = REPO / "configs" / f"{model}_{precision}.yaml"
            with open(config, encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            tasks = [t for t in args.tasks if not (precision == "fp16-kv8" and t.endswith("constrained"))]
            if not tasks:
                continue
            if cfg.get("tensor_parallel_size", 1) > n_gpus:
                skipped.append((config.stem, f"needs {cfg['tensor_parallel_size']} GPUs, this machine has {n_gpus}: "
                                             "run it on Kaggle (GPU T4 x2)"))
                continue
            if cfg["model"] not in access:
                access[cfg["model"]] = model_access(cfg["model"], str(cfg.get("revision", "main")))
            if access[cfg["model"]]:
                reason = ("needs a Hugging Face token whose account Meta has approved for Llama 3.2"
                          if "llama" in model else access[cfg["model"]])
                skipped.append((config.stem, reason))
                continue
            plan.append((config, cfg, tasks))
    for stem, reason in skipped:
        print(f"Skipped {stem}: {reason}")
    print(f"To run: {len(plan)} configs x tasks {', '.join(args.tasks)}"
          + (f", the first {args.limit} questions of each category" if args.limit else ", all questions")
          + f". Results: {results}\n", flush=True)

    status, minutes = {}, {}
    last_config_of = {cfg["model"]: config for config, cfg, _ in plan}
    for config, cfg, tasks in plan:
        stem = config.stem
        todo = []
        for task in tasks:
            if task == "latency":
                name = f"latency {stem}"
                done = (results / "latency" / f"{stem}.json").exists()
            else:
                name = run_id_of(stem, task, args.limit)
                done = is_done(results, name)
            if done:
                status[name] = "already done"
            else:
                todo.append((name, task))
        if todo:
            ready = True
            if "quantize" in cfg:
                print(f"=== {stem}: checkpoint, started {time.strftime('%H:%M:%S')}", flush=True)
                log = logs / f"checkpoint_{stem}.log"
                ready = get_checkpoint(config, cfg, stem, log)
                print("  " + (tail(log, 1).strip() if ready else f"FAILED. End of {log}:\n{tail(log)}"), flush=True)
            for name, task in todo:
                if not ready:
                    status[name] = "CHECKPOINT FAILED"
                    continue
                print(f"=== {name}: started {time.strftime('%H:%M:%S')}", flush=True)
                use = config_for_this_machine(config, cfg, results / "configs_used")
                start = time.time()
                log = logs / f"{name.replace(' ', '_')}.log"
                if task == "latency":
                    run_logged(["src/latency.py", "--config", use, "--per-category", args.latency_per_category,
                                "--results-dir", results, "--overwrite"], log, 60)
                    ok = (results / "latency" / f"{stem}.json").exists()
                    status[name] = "OK" if ok else "FAILED"
                else:
                    questions, mode = TASKS[task]
                    command = ["src/run_eval.py", "--config", use, "--mode", mode, "--categories", questions,
                               "--results-dir", results, "--overwrite"]
                    if args.limit:
                        command += ["--limit", args.limit]
                    run_logged(command, log, run_timeout)
                    ok = (results / "meta" / f"{name}.json").exists()
                    if ok:
                        ok = run_logged(["src/score.py", results / "raw" / f"{name}.jsonl", "--results-dir", results],
                                        logs / f"score_{name}.log", 30) == 0
                    status[name] = "OK" if ok else "FAILED"
                minutes[name] = (time.time() - start) / 60
                if ok:
                    lines = [line.strip() for line in tail(log, 12).splitlines()
                             if line.startswith(("Done:", "free:", "constrained:"))]
                    print("  " + ("\n  ".join(lines) if lines else "done"))
                else:
                    print(f"  FAILED. End of {log}:\n{tail(log)}")
                print(f"  {status[name]} after {minutes[name]:.1f} min", flush=True)
        if args.delete_models:
            shutil.rmtree(Path(os.environ["CHECKPOINT_DIR"]) / stem, ignore_errors=True)
            if last_config_of[cfg["model"]] == config:
                from huggingface_hub import constants
                cache = Path(constants.HF_HUB_CACHE) / f"models--{cfg['model'].replace('/', '--')}"
                shutil.rmtree(cache, ignore_errors=True)

    print("\nSummary:")
    for name, s in status.items():
        took = f"  ({minutes[name]:.1f} min)" if name in minutes else ""
        print(f"  {name:45s} {s}{took}")
    for stem, reason in skipped:
        print(f"  {stem:45s} skipped: {reason}")
    print(f"  total: {sum(minutes.values()) / 60:.1f} hours of runs")
    old = {}
    status_file = results / "run_status.json"
    if status_file.exists():
        with open(status_file, encoding="utf-8") as f:
            old = json.load(f)
    old.update({name: {"status": s, "minutes": round(minutes.get(name, 0), 1)} for name, s in status.items()})
    with open(status_file, "w", encoding="utf-8") as f:
        json.dump(old, f, indent=2)


if __name__ == "__main__":
    main()
