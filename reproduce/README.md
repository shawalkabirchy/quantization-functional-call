# Run It Yourself

This folder lets anyone check the results of the project and run its experiments again: on **Kaggle**, on
**Google Colab** or on their **own PC**. Each of the three folders has the same three notebooks; only the setup
differs.

| Folder | Where it runs | Start here |
|---|---|---|
| [`kaggle/`](kaggle/) | Kaggle notebooks: free, with 2× NVIDIA T4, the GPUs of the paper | [kaggle/README.md](kaggle/README.md) |
| [`colab/`](colab/) | Google Colab: free, with one NVIDIA T4 | [colab/README.md](colab/README.md) |
| [`local/`](local/) | your own PC: Step 1 on plain Windows; Steps 2 and 3 need an NVIDIA GPU (on Windows through WSL2) | [local/README.md](local/README.md) |

## The three steps

| Step | Notebook | What it shows | GPU | Time |
|---|---|---|---|---|
| 1 | `1_check_results.ipynb` | Every score, table, statistical test and figure in the repository follows from the saved model answers and the code in `src/` | no | about 5-15 min |
| 2 | `2_quick_gpu_test.ipynb` | The pipeline runs on a GPU and gives the paper's answers again: Qwen3-1.7B at all five precisions, free and constrained decoding, 35 questions per run | yes | about 20-40 min |
| 3 | `3_full_rerun.ipynb` | Any part of the study run again with all its questions, next to the paper's results | yes | hours per part, about 30 GPU hours in all |

Start with Step 1, then Step 2. Step 3 is for running more of the study again; it is split into seven parts that
each fit in one Kaggle session (the table is in the notebook).

## What each step needs

- **Kaggle:** a Kaggle account with a verified phone number (needed for internet access in notebooks).
- **Colab:** a Google account.
- **Your own PC:** see [local/README.md](local/README.md).
- **Llama models only:** a Hugging Face account that Meta has approved for Llama 3.2, and its access token. Steps 1
  and 2 as set, and every Qwen3 run, need no token.

## What to expect

- **Step 1:** every file MATCH, and both checks PASSED. A figure shows SAME PICTURE when its PNG file has other bytes
  (compression and metadata differ between operating systems) but every pixel is the same. A figure shows REDRAWN
  if some pixels differ; it is then shown next to the original to compare by eye.
- **Steps 2 and 3:** the same prompt for every question (100%), and mostly the same answers. Answers can differ a
  little: the GPU model, the number of questions answered together and library details change the rounding, and
  greedy decoding can then pick another token where two were almost tied. In our own repeat runs on Kaggle's T4s,
  about 95% of answers came out word for word the same; on another GPU, expect fewer. The verdicts (right or wrong)
  and the accuracy stay close to the paper's.

## Where the inputs come from

- **The code:** this repository (the notebooks clone it, or use the copy they are in).
- **The saved answers** of all 112 runs (`results/raw/`) are too large for git. They are the file `raw.zip` of the
  GitHub release
  [`answers-v1`](https://github.com/shawalkabirchy/quantization-functional-call/releases/tag/answers-v1); the notebooks
  download it and check that every run is complete.
- **The models:** FP16 and NF4 from the Hugging Face models pinned in [`configs/`](../configs/); INT8 is made again by
  [`src/quantize.py`](../src/quantize.py) (a minute or two per model); the 4-bit GPTQ and AWQ checkpoints of the study
  are public on Hugging Face ([shawalkabir](https://huggingface.co/shawalkabir)) and are downloaded at the commits
  used for the paper.
- **The software:** Step 1 installs the packages in [`tools/requirements-check.txt`](tools/requirements-check.txt) as
  they were on 17 Nov 2026; Steps 2 and 3 install exactly the package versions of the paper's last GPU runs
  ([`results/meta/requirements-freeze_update13_A.txt`](../results/meta/requirements-freeze_update13_A.txt): vLLM 0.8.5,
  PyTorch 2.6.0, bfcl-eval 2026.3.23).

## How it works

The notebooks are short. They get the code, make a Python 3.11 environment with [uv](https://docs.astral.sh/uv/), and
call the scripts in [`tools/`](tools/):

| Script | Does |
|---|---|
| [`helpers.py`](tools/helpers.py) | environments, the saved answers, the GPU check, the Hugging Face token, showing the reports |
| [`check_results.py`](tools/check_results.py) | Step 1: keeps the repository's version of every generated file, deletes it, runs the scripts in `src/` again and compares |
| [`gpu_runs.py`](tools/gpu_runs.py) | Steps 2 and 3: gets each checkpoint and runs `src/run_eval.py`, `src/score.py` and `src/latency.py`, the code that made the paper's results; a run already done is skipped |
| [`compare_runs.py`](tools/compare_runs.py) | Steps 2 and 3: compares the new runs with the saved ones, question by question |

The notebooks in [`notebooks/`](../notebooks/) are the original Kaggle notebooks of each update, with their outputs:
the record of what was run. The ones here are for running it again.
