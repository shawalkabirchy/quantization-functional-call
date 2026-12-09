# Run on Kaggle

Kaggle gives free GPUs: two NVIDIA T4s per notebook (the GPUs of the paper) for about 30 hours a week. Notebooks need
internet access, which Kaggle allows only for accounts with a verified phone number (kaggle.com → your picture →
**Settings → Phone verification**).

| Step | Notebook | Accelerator | Time |
|---|---|---|---|
| 1 · Check the results | [`1_check_results.ipynb`](1_check_results.ipynb) | None | about 5-15 min |
| 2 · Quick GPU test | [`2_quick_gpu_test.ipynb`](2_quick_gpu_test.ipynb) | GPU T4 x2 | about 20-40 min |
| 3 · Full re-run | [`3_full_rerun.ipynb`](3_full_rerun.ipynb) | GPU T4 x2 | 1.5-7 h per part |

## For each notebook

1. **Download it:** open the notebook on GitHub and click **Download raw file** (the download icon at the top right
   of the file).
2. **Import it:** on kaggle.com, **Create → New Notebook**, then **File → Import Notebook**, and upload the file.
3. **Settings** (right panel): the **Accelerator** from the table above, and **Internet → On**.
4. **Run:** Steps 1 and 2: **Run All**. Step 3: choose the part in the settings cell, then
   **Save Version → Save & Run All (Commit)**: it runs in the background for up to 12 hours, also with the browser
   closed.

## Llama models (Step 3)

Llama 3.2 needs a Hugging Face token of an account that Meta has approved (on huggingface.co, open
`meta-llama/Llama-3.2-1B-Instruct` and accept the license; the token is under **Settings → Access Tokens**). In the
notebook: **Add-ons → Secrets → Add secret**, label `HF_TOKEN`, the token as the value, and switch it on for the
notebook. Without a token, the Llama runs are skipped with a message and the Qwen3 runs go ahead.

## The results

- Steps 1 and 2 show their report at the end of the notebook. The files are in `/kaggle/working`: `check_report.md`,
  or `quick_test_report.md` and `quick_test_results/`.
- Step 3: open the saved version, tab **Output**: `rerun_results/` has the new answers (`raw/`), scores, `summary.csv`,
  the log of every run (`logs/`) and the comparison with the paper (`rerun_report.md`).
