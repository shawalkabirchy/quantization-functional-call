# Silent Tool-Call Failures

**How Quantization Changes Function Calling and Structured Output in Small LLMs**

CSE498R Directed Research · Supervisor: Dr. Mohammad Shifat-E-Rabbi
**Status:** research complete. All experiments are finished and frozen (22 Nov): quantization sweep, failure classifier, significance tests, constrained runs, the free vs. constrained comparison, the schema-stress results, the 8-bit KV cache (stretch item), the latency benchmark and the accuracy vs. memory and latency figure. Notebooks to check and re-run everything on Kaggle, Colab or a local PC were added and tested in December. The paper is written and checked ([`paper/paper.pdf`](paper/paper.pdf)); revisions after the supervisor's feedback and the v1.0 release are still to come · [Progress log](UPDATES.md) · [Roadmap](ROADMAP.md)

**Paper:** [`paper/paper.pdf`](paper/paper.pdf), the results in the IEEE conference format.

**Project report:** [`report/report.pdf`](report/report.pdf), the whole project in one document.

**Run it yourself:** [`reproduce/`](reproduce/README.md) checks every result without a GPU (about 5-15 minutes) and
runs the experiments again, on Kaggle, on Google Colab or on your own PC.

---

## Problem

Local and on-device agents almost always run quantized models, usually at 4-bit. Practitioners
report a typical failure pattern: chat quality and standard benchmark scores look unchanged, but a
JSON field is silently given the wrong type, an enum value drifts, or a tool is called with a
plausible but wrong argument. A wrong tool argument is not a badly worded sentence. It is a wrong
database query, a wrong transaction, or a wrong command sent to a device.

This project measures how much of that degradation is caused by quantization. It separates
**syntactic** failures (invalid JSON, schema violations) from **semantic** ones (valid output, but
the wrong tool or the wrong argument value). It then tests whether the standard fix,
grammar-constrained decoding, removes the failures that matter.

## Research questions

| | Question |
|---|---|
| **RQ1** | How much does quantization hurt function-calling accuracy, and how does that depend on model size and quantization method? |
| **RQ2** | How much of that damage is syntactic, and how much is semantic? |
| **RQ3** | How much of the quantization penalty does grammar-constrained decoding remove, and which errors remain? |
| **RQ4** | Which schema features (nesting, enums, integer vs. float, optional fields, unicode, large tool menus) break first? |

Answers so far: [`research_questions/`](research_questions/README.md). Main findings and score changes:
[`findings/`](findings/README.md). Every score in one place: [`final_table/`](final_table/README.md).

## Planned setup

| | Core | Stretch (if time allows) |
|---|---|---|
| **Benchmarks** | BFCL v4 AST categories (simple, multiple, parallel, parallel-multiple, irrelevance); schema-stress suite (175 questions) | API-Bank, ToolACE |
| **Models** | Qwen3-1.7B/4B/8B (thinking mode off), Llama-3.2-1B/3B-Instruct | Qwen3-0.6B, Phi-4-mini, xLAM-2-1b |
| **Precisions** | FP16 (baseline), INT8, NF4, GPTQ-4bit, AWQ-4bit | KV-cache quantization |
| **Decoding** | Free generation vs. JSON-schema-constrained decoding | |
| **Extras** | Accuracy vs. memory and latency | Pre-execution verifier |

The core study is 5 models × 5 precisions × 2 decoding modes = **50 evaluation runs**.

**Hardware:** Kaggle (2× NVIDIA T4). T4 GPUs do not support BF16, so FP16 is the full-precision
baseline.

## Failure taxonomy

| Type | Class | Example |
|---|---|---|
| Syntactic | S1 Unparseable output | Truncated or malformed JSON |
| Syntactic | S2 Schema violation | `"count": "5"` where an integer is required; value outside an enum; a function or argument that is not defined |
| Semantic | M1 Wrong function | Calls `get_weather` instead of `get_forecast` |
| Semantic | M2 Wrong argument value | Valid schema, but `unit: "celsius"` where the query asked for Fahrenheit |
| Semantic | M3 Wrong number of calls | Two calls expected, one produced |
| Semantic | M4 Unneeded tool call | A tool called for a query that needs none |
| Semantic | M5 Missed tool call | No call when one was required |

Rule: output that fails JSON parsing or schema validation is **syntactic**. Output that passes the
schema but fails the BFCL checker is **semantic**. Classifier: [`src/taxonomy.py`](src/taxonomy.py);
results for the free runs: [`results/taxonomy_free.md`](results/taxonomy_free.md); free vs. constrained:
[`results/constrained_vs_free.md`](results/constrained_vs_free.md); schema-stress suite:
[`results/stress.md`](results/stress.md).

## Repository layout

```
configs/            one config per model x precision
src/                evaluation, scoring and taxonomy code
data/stress_suite/  schema-stress suite: 175 questions in 7 groups (made by src/stress_suite.py)
results/            summary tables and figures
final_table/        every score of the project in one place (made by src/final_table.py)
findings/           main findings and score changes, in one place
research_questions/ the four research questions and their answers so far
notebooks/          Kaggle notebooks and analysis
reproduce/          run it yourself: notebooks for Kaggle, Google Colab and your own PC
notes/              related work, design decisions
paper/              the paper (LaTeX source, references and PDF)
report/             the project report for the supervisor (LaTeX source and PDF)
docs/               project proposal and roadmap
```

## Running an evaluation

To check the results or run the experiments again, start with [`reproduce/`](reproduce/README.md): its notebooks
do the steps below for you, on Kaggle, on Google Colab or on your own PC.

GPU runs happen in Kaggle notebooks (see [`notebooks/`](notebooks/)), in a Python 3.11 environment
with `bfcl-eval==2026.3.23` and vLLM 0.8.5. The exact package versions are in
[`results/meta/requirements-freeze_update13_A.txt`](results/meta/requirements-freeze_update13_A.txt) (the last GPU
runs) and [`reproduce/tools/requirements-check.txt`](reproduce/tools/requirements-check.txt) (the analysis, no GPU).
The saved model answers (`results/raw/`) are the file `raw.zip` of the release
[`answers-v1`](https://github.com/shawalkabirchy/quantization-functional-call/releases/tag/answers-v1). From the
repository root:

```
python src/run_eval.py --config configs/qwen3-4b_fp16.yaml --mode free   # raw answers -> results/raw/
python src/score.py results/raw/qwen3-4b_fp16_free.jsonl                # scores -> results/summary.csv
python src/taxonomy.py --mode free                                      # failure classes -> results/taxonomy_free.csv
python src/figures.py taxonomy --mode free                              # figure (needs matplotlib)
python src/significance.py --mode free                                  # tests -> results/significance_free.csv
python src/figures.py penalty --mode free                               # change from FP16, by model size
python src/gap.py                                                       # free vs. constrained -> results/gap.csv
python src/figures.py gap                                               # both changes from FP16 in one figure
python src/figures.py tradeoff                                          # accuracy vs. memory and latency
python src/stress_analysis.py                                           # stress suite -> results/stress_*.csv
python src/kv_cache.py                                                  # 8-bit KV cache vs. FP16 -> results/kv_cache*.csv
python src/latency.py --config configs/qwen3-4b_awq.yaml                # batch-size-1 latency -> results/latency/
python src/latency_table.py                                             # latency tables -> results/latency.md
python src/final_table.py                                               # every score in one place -> final_table/
```

`--mode constrained` forces every answer to match the functions' JSON schema. `--categories stress` runs
the schema-stress suite instead of BFCL's questions (`python src/stress_suite.py --check` checks the suite).
Every run also saves its model revision, software versions, GPU, memory and speed in `results/meta/`.

## Progress

Progress is presented to the supervisor twice a week (Monday and Wednesday), and each update is
pushed here before the meeting. See [UPDATES.md](UPDATES.md) for the dated log and
[ROADMAP.md](ROADMAP.md) for the full plan.

## License

[MIT](LICENSE)
