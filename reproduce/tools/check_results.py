"""Step 1 of reproduce/: rebuild every score, table and figure from the saved answers, and compare with the repository.

Usage (from the repository root, in the environment of reproduce/tools/requirements-check.txt, with the saved answers
in results/raw/; the notebooks in reproduce/ do all of this):
    python reproduce/tools/check_results.py --expected-dir <work folder> --report check_report.md

1. Copies every file that the scripts below write, as it is in the repository, to --expected-dir.
2. Deletes those files here, so a script that fails cannot leave the old file behind and look right.
3. Runs the scripts in order: src/score.py on all saved runs, then the tables, the tests, the figures and
   src/final_table.py, and two checks (src/stress_suite.py --check, src/check_scorer.py).
4. Compares each rebuilt file with the copy: line endings are ignored and results/summary.csv is compared row by row.
   Figures are compared byte for byte, and if the bytes differ, pixel by pixel: PNG files of the same picture can
   differ between operating systems and library builds (compression, metadata). A figure with other pixels is
   reported as "redrawn", to be compared by eye.
Writes the report as Markdown (--report) and JSON (same name, .json). Exit code 0 when every score file and table
matches and both checks pass.
"""

import argparse
import csv
import difflib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

TABLES = [
    "results/summary.csv",
    "results/main_table.md",
    "results/main_table_constrained.md",
    "results/taxonomy_free.csv",
    "results/taxonomy_constrained.csv",
    "results/significance_free.csv",
    "results/significance_constrained.csv",
    "results/gap.csv",
    "results/transitions.csv",
    "results/stress_accuracy.csv",
    "results/stress_failures.csv",
    "results/stress_significance.csv",
    "results/kv_cache.csv",
    "results/kv_cache_stress.csv",
    "results/latency.csv",
    "results/latency.md",
    "final_table/README.md",
    "final_table/bfcl_by_category.md",
    "final_table/significance.md",
    "final_table/stress_suite.md",
    "final_table/failure_classes.md",
    "final_table/speed_memory.md",
    "final_table/setup_checks.md",
    "final_table/final_table.csv",
]
FIGURES = {
    "results/figures/taxonomy_free.png": "Failure classes, free decoding",
    "results/figures/taxonomy_constrained.png": "Failure classes, constrained decoding",
    "results/figures/penalty_by_size_free.png": "Change from FP16 by model size, free decoding",
    "results/figures/penalty_by_size_constrained.png": "Change from FP16 by model size, constrained decoding",
    "results/figures/constrained_gap.png": "Free vs. constrained decoding",
    "results/figures/accuracy_memory_latency.png": "Accuracy vs. memory and latency",
}


def steps(runs):
    """(label, script and arguments, kind): kind "build" writes files, kind "check" only checks."""
    return [
        (f"Score all {len(runs)} saved runs again with BFCL's checker", ["src/score.py"]
         + [f"results/raw/{r}.jsonl" for r in runs], "build"),
        ("Main table, free decoding", ["src/main_table.py"], "build"),
        ("Main table, constrained decoding", ["src/main_table.py", "--mode", "constrained"], "build"),
        ("Failure classes, free", ["src/taxonomy.py", "--mode", "free"], "build"),
        ("Failure classes, constrained", ["src/taxonomy.py", "--mode", "constrained"], "build"),
        ("Significance tests, free", ["src/significance.py", "--mode", "free"], "build"),
        ("Significance tests, constrained", ["src/significance.py", "--mode", "constrained"], "build"),
        ("Free vs. constrained decoding", ["src/gap.py"], "build"),
        ("Schema-stress suite", ["src/stress_analysis.py"], "build"),
        ("8-bit KV cache", ["src/kv_cache.py"], "build"),
        ("Latency tables", ["src/latency_table.py"], "build"),
        ("Figure: failure classes, free", ["src/figures.py", "taxonomy", "--mode", "free"], "build"),
        ("Figure: failure classes, constrained", ["src/figures.py", "taxonomy", "--mode", "constrained"], "build"),
        ("Figure: change by model size, free", ["src/figures.py", "penalty", "--mode", "free"], "build"),
        ("Figure: change by model size, constrained", ["src/figures.py", "penalty", "--mode", "constrained"], "build"),
        ("Figure: free vs. constrained", ["src/figures.py", "gap"], "build"),
        ("Figure: accuracy vs. memory and latency", ["src/figures.py", "tradeoff"], "build"),
        ("Final table (final_table/)", ["src/final_table.py"], "build"),
        ("Check: the stress-suite files are what its generator makes", ["src/stress_suite.py", "--check"], "check"),
        ("Check: our scorer gives BFCL's own verdicts (Update 2 answers)", ["src/check_scorer.py"], "check"),
    ]


def text(path):
    return path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def compare_text(new, old):
    if not new.exists():
        return "MISSING", "The script did not write this file."
    if text(new) == text(old):
        return "MATCH", ""
    diff = difflib.unified_diff(text(old).splitlines(), text(new).splitlines(), "in the repository", "rebuilt",
                                lineterm="", n=0)
    return "DIFF", "\n".join(list(diff)[:16])


def read_summary(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["run_id"], r["category"]): r for r in csv.DictReader(f)}


def compare_summary(new, old):
    if not new.exists():
        return "MISSING", "src/score.py did not write it.", 0
    before, after = read_summary(old), read_summary(new)
    missing = sorted(before.keys() - after.keys())
    extra = sorted(after.keys() - before.keys())
    changed = sorted(k for k in before.keys() & after.keys() if before[k] != after[k])
    if not (missing or extra or changed):
        return "MATCH", "", len(before)
    lines = [f"missing row {k}" for k in missing[:5]] + [f"new row {k}" for k in extra[:5]]
    for k in changed[:5]:
        lines.append(f"{k}: repository {dict(before[k])}")
        lines.append(f"{' ' * len(str(k))}  rebuilt    {dict(after[k])}")
    return "DIFF", f"{len(missing)} missing, {len(extra)} new and {len(changed)} changed rows\n" + "\n".join(lines), \
        len(before)


def compare_figure(new, old):
    """MATCH: the same file. SAME PICTURE: other file bytes, but every pixel the same. REDRAWN: some pixels differ."""
    if not new.exists():
        return "MISSING", "the script did not write this file"
    if new.read_bytes() == old.read_bytes():
        return "MATCH", ""
    import numpy as np
    from PIL import Image
    with Image.open(new) as image:
        rebuilt = np.asarray(image.convert("RGBA"))
    with Image.open(old) as image:
        committed = np.asarray(image.convert("RGBA"))
    if rebuilt.shape != committed.shape:
        return "REDRAWN", (f"other size: {rebuilt.shape[1]} x {rebuilt.shape[0]} pixels, in the repository "
                           f"{committed.shape[1]} x {committed.shape[0]}")
    changed = int((rebuilt != committed).any(axis=-1).sum())
    if changed == 0:
        return "SAME PICTURE", "other file bytes, every pixel the same"
    total = rebuilt.shape[0] * rebuilt.shape[1]
    return "REDRAWN", f"{changed:,} of {total:,} pixels differ ({100 * changed / total:.2f}%)"


def code_version():
    try:
        return subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%h %s (%ci)"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "a copy without git history"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--expected-dir", required=True, type=Path,
                        help="work folder for the repository's versions of the rebuilt files (emptied first)")
    parser.add_argument("--report", required=True, type=Path, help="Markdown report; a .json file goes next to it")
    args = parser.parse_args()
    expected = args.expected_dir.resolve()
    log_dir = args.report.resolve().parent / "check_logs"
    shutil.rmtree(expected, ignore_errors=True)
    shutil.rmtree(log_dir, ignore_errors=True)
    log_dir.mkdir(parents=True)

    runs = sorted(p.stem for p in (REPO / "results" / "scores").glob("*.jsonl"))
    missing = [r for r in runs if not (REPO / "results" / "raw" / f"{r}.jsonl").exists()]
    if not runs or missing:
        sys.exit(f"The saved answers are missing for {len(missing)} of {len(runs)} runs (first: {missing[:3]}). "
                 "Download them first (reproduce/README.md).")
    score_files = [f"results/scores/{r}.jsonl" for r in runs]
    answers = 0
    for r in runs:
        with open(REPO / "results" / "raw" / f"{r}.jsonl", encoding="utf-8") as f:
            answers += sum(1 for _ in f)

    # 1-2: keep the repository's versions, then delete them here
    for rel in TABLES + list(FIGURES) + score_files:
        source = REPO / rel
        if not source.exists():
            sys.exit(f"{rel} is not in the repository copy; this script expects the files of the repository.")
        (expected / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, expected / rel)
        source.unlink()
    print(f"Kept the repository's versions of {len(TABLES) + len(FIGURES) + len(score_files)} files and deleted "
          "them here; now rebuilding them.\n", flush=True)

    # 3: run the scripts
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
    ran = []
    started = time.time()
    for i, (label, script, kind) in enumerate(steps(runs), 1):
        log = log_dir / f"{i:02d}_{Path(script[0]).stem}.log"
        t0 = time.time()
        with open(log, "w", encoding="utf-8", errors="replace") as f:
            code = subprocess.run([sys.executable, *script], cwd=REPO, env=env, stdout=f,
                                  stderr=subprocess.STDOUT).returncode
        seconds = time.time() - t0
        ran.append({"step": label, "kind": kind, "ok": code == 0, "seconds": round(seconds, 1), "log": str(log)})
        print(f"{'OK    ' if code == 0 else 'FAILED'} {label} ({seconds:.0f} s)", flush=True)
        if code != 0:
            with open(log, encoding="utf-8", errors="replace") as f:
                print("       end of its log:\n" + "".join("       " + line for line in f.readlines()[-15:]))

    # 4: compare
    rows, problems = [], []
    same = [rel for rel in score_files if (REPO / rel).exists() and text(REPO / rel) == text(expected / rel)]
    differ = [rel for rel in score_files if rel not in same]
    rows.append({"file": "results/scores/",
                 "note": f"{len(runs)} runs, {answers:,} answers: right or wrong, and BFCL's error type",
                 "result": "MATCH" if not differ else "DIFF",
                 "detail": "" if not differ else f"{len(differ)} files differ, e.g. {', '.join(differ[:5])}"})
    for rel in TABLES:
        if rel == "results/summary.csv":
            result, detail, n = compare_summary(REPO / rel, expected / rel)
            rows.append({"file": rel, "note": f"{n} rows: accuracy per run and category", "result": result,
                         "detail": detail})
        else:
            result, detail = compare_text(REPO / rel, expected / rel)
            rows.append({"file": rel, "note": "", "result": result, "detail": detail})
    figures = []
    for rel, title in FIGURES.items():
        result, detail = compare_figure(REPO / rel, expected / rel)
        figures.append({"file": rel, "title": title, "result": result, "detail": detail,
                        "committed": str(expected / rel), "rebuilt": str(REPO / rel)})
    problems += [r for r in rows if r["result"] != "MATCH"]
    problems += [f for f in figures if f["result"] == "MISSING"]
    problems += [s for s in ran if not s["ok"]]

    # report
    minutes = (time.time() - started) / 60
    checks = [s for s in ran if s["kind"] == "check"]
    if not problems:
        headline = (f"**Result: everything matches.** All {len(runs)} score files, all {len(TABLES)} tables and "
                    f"both checks agree with the repository")
        redrawn = sum(f["result"] == "REDRAWN" for f in figures)
        headline += (f"; {len(figures) - redrawn} of {len(figures)} figures have exactly the same pixels"
                     + (f", and {redrawn} differ in some pixels (compare them by eye below)." if redrawn else "."))
    else:
        headline = f"**Result: {len(problems)} problem(s), listed below.**"
    lines = [
        "# Step 1: every result rebuilt from the saved answers", "",
        headline, "",
        f"Code: {code_version()} · Date: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC · "
        f"Python {platform.python_version()} on {platform.system()} · Time: {minutes:.1f} minutes", "",
        "The saved answers of every run were scored again with BFCL's checker, and every table, test, figure and the "
        "final table were rebuilt with the scripts in `src/`. Each rebuilt file was then compared with the file in "
        "the repository. A match means the numbers in the repository follow from the saved answers and the code.", "",
        "## Files", "",
        "| File | Result |", "|---|---|",
    ]
    lines += [f"| `{r['file']}`" + (f" ({r['note']})" if r["note"] else "") + f" | {r['result']} |" for r in rows]
    lines += [f"| `{f['file']}`" + (f" ({f['detail']})" if f["detail"] else "") + f" | {f['result']} |"
              for f in figures]
    lines += ["", "## Checks", "", "| Check | Result |", "|---|---|"]
    lines += [f"| {s['step'].removeprefix('Check: ')} | {'PASSED' if s['ok'] else 'FAILED'} |" for s in checks]
    lines += ["", "## Steps", "", "| Step | Result | Time (s) |", "|---|---|---:|"]
    lines += [f"| {s['step']} | {'OK' if s['ok'] else 'FAILED'} | {s['seconds']:.0f} |" for s in ran]
    details = [r for r in rows if r["detail"]]
    if details:
        lines += ["", "## Differences", ""]
        for r in details:
            lines += [f"**{r['file']}**", "", "```", r["detail"], "```", ""]
    failed = [s for s in ran if not s["ok"]]
    if failed:
        lines += ["", "## Failed steps", ""]
        for s in failed:
            with open(s["log"], encoding="utf-8", errors="replace") as f:
                lines += [f"**{s['step']}** (end of `{s['log']}`)", "", "```", "".join(f.readlines()[-20:]).rstrip(),
                          "```", ""]
    if any(f["result"] == "SAME PICTURE" for f in figures):
        lines += ["", "SAME PICTURE: the PNG file has other bytes than the one in the repository (compression and "
                  "metadata depend on the library build and the operating system), but every pixel is the same."]
    if any(f["result"] == "REDRAWN" for f in figures):
        lines += ["", "REDRAWN: some pixels differ from the figure in the repository. That happens when the font or "
                  "image library differs slightly; the numbers behind each figure are in the tables above."]
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(args.report.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump({"ok": not problems, "runs": len(runs), "answers": answers, "files": rows, "figures": figures,
                   "steps": ran}, f, indent=2)
    print(f"\n{headline.replace('**', '')}\nReport: {args.report}")
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
