# Run on Google Colab

Colab runs notebooks on Google's computers for free, with one NVIDIA T4 GPU when one is free. Click a link to open the
notebook in Colab (it opens a copy; nothing changes on GitHub):

| Step | Open | Runtime | Time |
|---|---|---|---|
| 1 · Check the results | [Open in Colab](https://colab.research.google.com/github/shawalkabirchy/quantization-functional-call/blob/main/reproduce/colab/1_check_results.ipynb) | CPU (the default) | about 5-15 min |
| 2 · Quick GPU test | [Open in Colab](https://colab.research.google.com/github/shawalkabirchy/quantization-functional-call/blob/main/reproduce/colab/2_quick_gpu_test.ipynb) | T4 GPU | about 20-40 min |
| 3 · Full re-run | [Open in Colab](https://colab.research.google.com/github/shawalkabirchy/quantization-functional-call/blob/main/reproduce/colab/3_full_rerun.ipynb) | T4 GPU | 1.5-7 h per part |

## For each notebook

1. Open it with the link above and sign in with a Google account.
2. For Steps 2 and 3: **Runtime → Change runtime type → T4 GPU → Save**.
3. **Runtime → Run all.** Colab warns that the notebook was not written by Google: click **Run anyway**.

## Good to know

- **Free GPU time is limited** and Google changes the limits. If Colab says no GPU is available, try again later, or
  use Kaggle.
- **Step 3 saves to Google Drive** (folder `qfc-rerun-results`); allow access when asked. If Colab stops the session,
  run the notebook again: finished runs are skipped and it continues where it stopped.
- **One GPU only:** Qwen3-8B in FP16 needs two T4s, so Step 3 skips it on Colab with a message. Run it on Kaggle.
- **Llama models** (Step 3) need a Hugging Face token of an account that Meta has approved for Llama 3.2. In Colab:
  the key icon on the left (**Secrets**) → **Add new secret**, name `HF_TOKEN`, the token as the value, and switch on
  **Notebook access**. Without it, the notebook asks for the token: paste it, or press Enter to skip the Llama runs
  (the Qwen3 runs go ahead).
- The reports of Steps 1 and 2 are shown at the end of the notebook; the files are in `/content` (the folder icon on
  the left) and are deleted when the session ends.
