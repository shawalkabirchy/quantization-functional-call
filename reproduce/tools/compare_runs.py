"""Steps 2 and 3 of reproduce/: compare new runs with the runs behind the paper.

Usage (from the repository root; standard library only; the saved answers in results/raw/ make the comparison
word for word, without them only right/wrong is compared):
    python reproduce/tools/compare_runs.py --new <results dir of reproduce/tools/gpu_runs.py> --report report.md

For every new run it takes the same questions from the saved run (a run with --limit N is compared on its N questions
per category) and counts: the same prompt (must be all: same questions, same prompt code), the same answer word for
word, the same verdict (right or wrong), and the right answers in each. For complete BFCL runs it also shows the
Overall accuracy next to the paper's, and for latency runs the speed.
"""

import argparse
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ORDER = ["qwen3-1.7b", "qwen3-4b", "qwen3-8b", "llama-3.2-1b", "llama-3.2-3b",
         "fp16", "fp16-kv8", "int8", "nf4", "gptq", "awq", "free", "constrained"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return {row["id"]: row for row in map(json.loads, f)}


def sort_key(run_id):
    """Model, precision, mode order; the name breaks ties. A tuple, so ids with more parts (stress, limit) sort too."""
    return [ORDER.index(part) if part in ORDER else len(ORDER) for part in run_id.split("_")], run_id


def number(value, digits):
    return "–" if value is None else f"{value:.{digits}f}"


def overall(summary_path, run_id):
    if not summary_path.exists():
        return None
    with open(summary_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["run_id"] == run_id and row["category"] == "non_live_overall":
                return float(row["accuracy"])
    return None


def pct(a, b):
    return f"{a} of {b} ({100 * a / b:.0f}%)" if b else "–"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new", required=True, type=Path, help="results folder of the new runs")
    parser.add_argument("--saved", type=Path, default=REPO / "results", help="results of the paper (default results/)")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    rows, totals, gpus = [], {"n": 0, "prompt": 0, "answer": 0, "verdict": 0, "compared_text": 0}, set()
    full = []
    for path in sorted((args.new / "scores").glob("*.jsonl"), key=lambda p: sort_key(p.stem)):
        run_id = path.stem
        saved_id = re.sub(r"_limit\d+$", "", run_id)
        saved_path = args.saved / "scores" / f"{saved_id}.jsonl"
        meta_path = args.new / "meta" / f"{run_id}.json"
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                gpus.update(json.load(f).get("gpus") or [])
        if not saved_path.exists():
            rows.append(f"| {run_id} | no saved run to compare with | | | | |")
            continue
        new, saved = read_jsonl(path), read_jsonl(saved_path)
        ids = [i for i in new if i in saved]
        new_raw_path, saved_raw_path = args.new / "raw" / f"{run_id}.jsonl", args.saved / "raw" / f"{saved_id}.jsonl"
        same_prompt = same_answer = None
        if new_raw_path.exists() and saved_raw_path.exists():
            new_raw, saved_raw = read_jsonl(new_raw_path), read_jsonl(saved_raw_path)
            same_prompt = sum(new_raw[i]["prompt"] == saved_raw[i]["prompt"] for i in ids)
            same_answer = sum(new_raw[i]["output"] == saved_raw[i]["output"] for i in ids)
            totals["prompt"] += same_prompt
            totals["answer"] += same_answer
            totals["compared_text"] += len(ids)
        same_verdict = sum(new[i]["valid"] == saved[i]["valid"] for i in ids)
        right_new, right_saved = sum(new[i]["valid"] for i in ids), sum(saved[i]["valid"] for i in ids)
        totals["n"] += len(ids)
        totals["verdict"] += same_verdict
        rows.append(f"| {run_id} | {len(ids)} | {'–' if same_prompt is None else pct(same_prompt, len(ids))} | "
                    f"{'–' if same_answer is None else pct(same_answer, len(ids))} | {pct(same_verdict, len(ids))} | "
                    f"{right_new} | {right_saved} |")
        if len(ids) == len(saved):  # a complete run
            now, paper = overall(args.new / "summary.csv", run_id), overall(args.saved / "summary.csv", saved_id)
            if now is not None and paper is not None:
                full.append(f"| {run_id} | {now:.2f} | {paper:.2f} | {now - paper:+.2f} |")
            else:  # the stress suite has no Overall: right answers out of 175
                full.append(f"| {run_id} | {right_new} of {len(ids)} | {right_saved} of {len(ids)} | "
                            f"{right_new - right_saved:+d} |")

    latency = []
    for path in sorted((args.new / "latency").glob("*.json"), key=lambda p: sort_key(p.stem)):
        saved_path = args.saved / "latency" / path.name
        if not saved_path.exists():
            continue
        with open(path, encoding="utf-8") as f, open(saved_path, encoding="utf-8") as g:
            now, paper = json.load(f)["summary"], json.load(g)["summary"]
        for mode in now:
            if mode not in paper:
                continue
            latency.append(f"| {path.stem} | {mode} | {number(now[mode]['output_tokens_per_second'], 1)} | "
                           f"{number(paper[mode]['output_tokens_per_second'], 1)} | "
                           f"{number(now[mode]['first_token_ms_median'], 0)} | "
                           f"{number(paper[mode]['first_token_ms_median'], 0)} |")

    lines = ["# New runs compared with the runs behind the paper", "",
             f"Date: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC · GPU: {', '.join(sorted(gpus)) or 'unknown'} · "
             "The paper's runs: Kaggle, NVIDIA Tesla T4", ""]
    if totals["n"]:
        summary = [f"**In short:** {len(rows)} runs, {totals['n']:,} answers compared."]
        if totals["compared_text"]:
            summary.append(f"Same prompt: {pct(totals['prompt'], totals['compared_text'])}. "
                           f"Same answer word for word: {pct(totals['answer'], totals['compared_text'])}.")
        summary.append(f"Same verdict (right or wrong): {pct(totals['verdict'], totals['n'])}.")
        lines += [" ".join(summary), "",
                  "| Run | Questions | Same prompt | Same answer, word for word | Same verdict | Right now | "
                  "Right in the paper's run |", "|---|---:|---:|---:|---:|---:|---:|", *rows, ""]
    else:
        lines += ["No finished runs to compare yet.", ""]
    if full:
        lines += ["## Complete runs: accuracy now and in the paper", "",
                  "BFCL runs: Non-Live Overall accuracy (%). Stress-suite runs: right answers out of 175.", "",
                  "| Run | Now | In the paper | Difference |", "|---|---:|---:|---:|", *full, ""]
    if latency:
        lines += ["## Latency at batch size 1 (medians)", "",
                  "| Config | Decoding | Tokens/s now | Tokens/s in the paper | First token now (ms) | "
                  "First token in the paper (ms) |", "|---|---|---:|---:|---:|---:|", *latency, "",
                  "Speed depends on the GPU, and Kaggle's T4s varied by about 20% between sessions.", ""]
    lines += [
        "## How to read this", "",
        "- **Same prompt** should be 100%: the questions and the prompt are built by the same code. Anything less "
        "means the code or the questions changed.",
        "- **Same answer** is usually high but not 100%. The GPU model, the number of questions answered together and "
        "small library details change the order of floating-point additions; greedy decoding then picks a different "
        "token where two were almost tied, and the rest of the answer can change. In our own repeat runs on Kaggle's "
        "T4s, about 95% of answers came out word for word the same; on another GPU, expect fewer.",
        "- What matters is that the **verdicts** and the **accuracy** stay close to the paper's: the conclusions rest "
        "on differences of several points, tested over 1,150 paired questions.",
        "",
    ]
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"Compared {totals['n']:,} answers of {len(rows)} runs. Report: {args.report}")


if __name__ == "__main__":
    main()
