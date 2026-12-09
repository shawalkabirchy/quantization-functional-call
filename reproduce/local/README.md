# Run on Your Own PC

| Step | Notebook | Needs | Time |
|---|---|---|---|
| 1 · Check the results | [`1_check_results.ipynb`](1_check_results.ipynb) | Windows or Linux; no GPU | about 5-15 min |
| 2 · Quick GPU test | [`2_quick_gpu_test.ipynb`](2_quick_gpu_test.ipynb) | Linux (on Windows: WSL2) and an NVIDIA GPU | about 20-40 min on a T4 |
| 3 · Full re-run | [`3_full_rerun.ipynb`](3_full_rerun.ipynb) | the same as Step 2 | hours per part |

The notebooks work on a copy of the repository in `qfc-work` in your home folder, so your own copy never changes.
They install everything they need there (Python 3.11 and the packages), with [uv](https://docs.astral.sh/uv/).

## Step 1 on Windows (no GPU)

1. **Install uv** (one time). In PowerShell:

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   Then close PowerShell and open it again.
2. **Get the repository:** `git clone https://github.com/shawalkabirchy/quantization-functional-call`, or on GitHub
   **Code → Download ZIP** and unzip it.
3. **Start Jupyter** in that folder:

   ```powershell
   cd quantization-functional-call
   uvx jupyter lab
   ```

   Jupyter opens in the browser.
4. Open `reproduce/local/1_check_results.ipynb` and click **Run → Run All Cells**.

The report is shown at the end of the notebook and saved as `qfc-work\check_report.md` in your home folder. If
Step 1 does not work on Windows, run it inside WSL2 as described below: it works there the same way.

## Steps 2 and 3: WSL2 on Windows

vLLM, the inference engine of the study, runs only on Linux. On Windows, WSL2 gives a full Linux (Ubuntu) that uses
the Windows NVIDIA driver.

**What the GPU must be:**

- An NVIDIA GPU of the RTX 20, 30 or 40 series or a data-center GPU such as the T4, V100, A100 or L4 (compute
  capability 7.0 to 9.0).
- RTX 50-series GPUs are too new for PyTorch 2.6, the version of the study. The notebook stops with a message on one.
- At least 8 GB of GPU memory for Step 2. With 16 GB, Step 3 runs every config except Qwen3-8B in FP16, which needs
  two GPUs and is skipped on a PC with one (run it on Kaggle).

**Setup (one time):**

1. **The NVIDIA driver:** the normal Windows driver from nvidia.com or GeForce Experience. Do *not* install a
   Linux driver inside WSL.
2. **WSL2 with Ubuntu:** in PowerShell *as administrator*, run `wsl --install`, restart the PC, and open **Ubuntu**
   from the Start menu. It asks for a new Linux user name and password.
3. **In Ubuntu, check the GPU:** `nvidia-smi` must list it. If it does not, update the Windows driver.
4. **In Ubuntu, install the tools:**

   ```bash
   sudo apt update && sudo apt install -y build-essential git
   curl -LsSf https://astral.sh/uv/install.sh | sh
   source $HOME/.local/bin/env
   ```

   (`build-essential` gives the C compiler that Triton, a part of vLLM, needs.)
5. **Get the repository** into the Linux home folder (much faster than a folder under `/mnt/c`):

   ```bash
   cd ~
   git clone https://github.com/shawalkabirchy/quantization-functional-call
   ```

**Each time:**

```bash
cd ~/quantization-functional-call
uvx jupyter lab --no-browser
```

Copy the link it prints (`http://localhost:8888/lab?token=...`) into the Windows browser. Open
`reproduce/local/2_quick_gpu_test.ipynb` (or `3_full_rerun.ipynb`) and click **Run → Run All Cells**.

## Good to know

- **Memory:** WSL2 gets half of the PC's memory by default. If a run stops with `Killed` in its log, give WSL more:
  in Windows, make the file `.wslconfig` in your user folder (`C:\Users\<you>\.wslconfig`) with the two lines
  `[wsl2]` and `memory=24GB` (less than the PC has), then run `wsl --shutdown` in PowerShell and open Ubuntu again.
- **Disk:** the GPU environment (PyTorch, vLLM) and the models are large: plan for roughly 25 GB for Step 2 and more
  for Step 3 (Qwen3-8B alone is about 16 GB).
- **The GPU of the screen:** if Windows already uses part of the GPU's memory, the notebook lowers vLLM's share of
  it for that run (the changed config is saved in the results folder, under `configs_used/`).
- **Another GPU than the paper's T4:** expect more answers that differ word for word from the paper's; the report
  explains why.
- **Llama models** (Step 3) need a Hugging Face token of an account that Meta has approved for Llama 3.2. Run
  `export HF_TOKEN=<your token>` before `uvx jupyter lab`, or paste it when the notebook asks (press Enter there to
  skip the Llama runs).
- **To free the space afterwards,** delete `qfc-work` in the Linux home folder (`rm -rf ~/qfc-work`) and the
  downloaded models (`rm -rf ~/.cache/huggingface/hub`).
