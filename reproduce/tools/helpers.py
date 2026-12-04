"""Helpers for the notebooks in reproduce/: Python environments, the saved answers, the GPU, the token and the reports.

The notebooks import this file right after they get the code. It runs in the notebook's own Python and uses only the
standard library (and IPython to show the reports), so it works the same on Kaggle, Colab and a local PC.
"""

import base64
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "reproduce" / "tools"
GITHUB = "https://github.com/shawalkabirchy/quantization-functional-call"
RAW_ANSWERS_URL = f"{GITHUB}/releases/download/answers-v1/raw.zip"

# Step 1: the analysis packages, resolved as they were on this date (uv's --exclude-newer)
CHECK_REQUIREMENTS = TOOLS / "requirements-check.txt"
CHECK_PACKAGES_DATE = "2026-11-17T00:00:00Z"
# Steps 2 and 3: exactly the packages of the last GPU runs (Update 13, saved by that notebook)
GPU_REQUIREMENTS = REPO / "results" / "meta" / "requirements-freeze_update13_A.txt"
# If that exact list cannot be installed: the install command of notebooks 04-08
GPU_PACKAGES = ["bfcl-eval[oss_eval_vllm]==2026.3.23", "transformers==4.51.3", "openai>=1.86.0,<2", "fastapi<0.116",
                "pydantic<2.12", "setuptools>=77.0.3,<80", "soundfile", "bitsandbytes==0.45.5", "accelerate==1.6.0"]
# For the scripts: UTF-8 output also on Windows, and figures drawn without a screen
SCRIPT_ENV = {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}


# ---- files and commands ---------------------------------------------------------------------------------------

def remove(path):
    """Deletes a folder, including read-only files (such as git's files on Windows)."""
    path = Path(path)
    if not path.exists():
        return

    def unlock(func, p, _):
        os.chmod(p, stat.S_IWRITE)
        func(p)

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=unlock)
    else:
        shutil.rmtree(path, onerror=unlock)


def tail(path, n=30):
    with open(path, encoding="utf-8", errors="replace") as f:
        return "".join(f.readlines()[-n:])


def run(args, log=None, cwd=REPO):
    """Runs a command from the repository root and returns its exit code.

    Without log, the output is shown as it comes. With log, it goes to that file (added at the end).
    """
    args = [str(a) for a in args]
    env = {**os.environ, **SCRIPT_ENV}
    if log is not None:
        with open(log, "a", encoding="utf-8", errors="replace") as f:
            return subprocess.run(args, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    proc = subprocess.Popen(args, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", bufsize=1)
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


def pack(folder, name, work):
    """Zips a results folder into the work folder, to download it."""
    archive = shutil.make_archive(str(Path(work) / name), "zip", str(folder))
    print(f"Saved {archive}")
    return archive


# ---- Python environments ----------------------------------------------------------------------------------------

def uv():
    """The command for uv, a fast installer of Python and packages; installs it if it is missing."""
    found = shutil.which("uv")
    if found:
        return [found]
    if subprocess.run([sys.executable, "-m", "uv", "--version"], capture_output=True).returncode != 0:
        print("Installing uv (a fast installer for Python packages) ...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    return [sys.executable, "-m", "uv"]


def venv_python(folder):
    return Path(folder) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def make_venv(folder, label, requirements=None, packages=(), date=None):
    """A Python 3.11 environment with the given packages. If one with the same packages is already there, it is used."""
    folder = Path(folder)
    python = venv_python(folder)
    wanted = json.dumps({"requirements": Path(requirements).read_text(encoding="utf-8") if requirements else None,
                         "packages": list(packages), "date": date}, sort_keys=True)
    marker = folder / "reproduce-ready.json"
    if python.exists() and marker.exists() and marker.read_text(encoding="utf-8") == wanted:
        print(f"{label}: already installed in {folder}")
        return python

    remove(folder)
    log = folder.parent / f"{folder.name}-install.log"
    log.unlink(missing_ok=True)
    print(f"{label}: installing Python 3.11 and the packages (a few minutes) ...", flush=True)
    start = time.time()
    command = uv() + ["pip", "install", "--python", python]
    if requirements:
        command += ["-r", requirements]
    command += list(packages)
    if date:
        command += ["--exclude-newer", date]
    for step in (uv() + ["venv", folder, "--python", "3.11"], command):
        if run(step, log=log) != 0:
            raise RuntimeError(f"Installing failed. End of {log}:\n{tail(log)}")
    marker.write_text(wanted, encoding="utf-8")
    print(f"{label}: ready after {time.time() - start:.0f} s")
    return python


def make_check_env(work):
    """Step 1: bfcl-eval 2026.3.23 and the analysis packages (reproduce/tools/requirements-check.txt)."""
    return make_venv(Path(work) / "venv-check", "Analysis environment", requirements=CHECK_REQUIREMENTS,
                     date=CHECK_PACKAGES_DATE)


def make_gpu_env(work):
    """Steps 2 and 3: vLLM 0.8.5, bfcl-eval and bitsandbytes, with the package versions of the last GPU runs."""
    if os.name == "nt":
        raise RuntimeError("Steps 2 and 3 need Linux, because vLLM does not run on Windows. On a Windows PC, run "
                           "this notebook inside WSL2 (see reproduce/local/README.md), or use Kaggle or Colab.")
    folder = Path(work) / "venv-gpu"
    try:
        python = make_venv(folder, "vLLM environment (the exact versions of the last GPU runs)",
                           requirements=GPU_REQUIREMENTS)
    except RuntimeError as e:
        print(f"{e}\nTrying the install command of notebooks 04-08 instead.")
        python = make_venv(folder, "vLLM environment", packages=GPU_PACKAGES)
    check = ("import torch, vllm, bfcl_eval, xgrammar, bitsandbytes; from importlib.metadata import version; "
             "print('vllm', version('vllm'), '| torch', version('torch'), '| bitsandbytes', version('bitsandbytes'), "
             "'| GPU visible to PyTorch:', torch.cuda.is_available())")
    r = subprocess.run([str(python), "-c", check], capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode != 0 or "GPU visible to PyTorch: True" not in r.stdout:
        raise RuntimeError(f"The vLLM environment does not work on this machine:\n{r.stderr[-3000:]}")
    return python


# ---- the saved answers ------------------------------------------------------------------------------------------

def get_raw_answers(url=RAW_ANSWERS_URL, work="."):
    """Gets the saved answers of every run (results/raw/: 278 MB, about 24 MB zipped) and checks them.

    url is the GitHub release file, or the path of a zip on this machine. Every run with a score file in
    results/scores/ must have its answers, for the same questions in the same order.
    """
    if Path(str(url)).exists():
        zip_path = Path(url)
    else:
        zip_path = Path(work) / "raw.zip"
        if not (zip_path.exists() and zipfile.is_zipfile(zip_path)):
            print(f"Downloading the saved answers (about 24 MB) from {url} ...", flush=True)
            part = zip_path.with_name("raw.zip.part")
            urllib.request.urlretrieve(url, part)
            part.replace(zip_path)

    results = (REPO / "results").resolve()
    with zipfile.ZipFile(zip_path) as z:
        files = [(info, info.filename.replace("\\", "/")) for info in z.infolist() if not info.is_dir()]
        if all(name.startswith("raw/") for _, name in files):
            root = results
        elif all(name.startswith("results/raw/") for _, name in files):
            root = results.parent
        else:
            root = results / "raw"
        for info, name in files:
            target = (root / name).resolve()
            if not str(target).startswith(str(results / "raw")):
                raise RuntimeError(f"Unexpected file in the zip: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)

    problems, answers = [], 0
    runs = sorted(p.stem for p in (results / "scores").glob("*.jsonl"))
    for run_id in runs:
        raw = results / "raw" / f"{run_id}.jsonl"
        if not raw.exists():
            problems.append(f"{run_id}: no answers")
            continue
        with open(raw, encoding="utf-8") as f:
            raw_ids = [json.loads(line)["id"] for line in f]
        with open(results / "scores" / f"{run_id}.jsonl", encoding="utf-8") as f:
            score_ids = [json.loads(line)["id"] for line in f]
        if raw_ids != score_ids:
            problems.append(f"{run_id}: other questions than its score file")
        answers += len(raw_ids)
    if not (results / "raw" / "bfcl_repro" / "result").exists():
        problems.append("bfcl_repro/: the Update 2 answers are missing")
    if problems:
        raise RuntimeError("The saved answers are not complete:\n" + "\n".join(problems[:20]))
    print(f"Saved answers: {len(runs)} runs, {answers:,} answers, all present.")
    return len(runs)


# ---- GPU and Hugging Face ---------------------------------------------------------------------------------------

GPU_ADVICE = {
    "kaggle": "In the right panel: Settings -> Accelerator -> GPU T4 x2, then run the notebook again.",
    "colab": "Runtime -> Change runtime type -> T4 GPU, then run the notebook again.",
    "local": "nvidia-smi must work in the terminal that started Jupyter (inside WSL2 on Windows); see "
             "reproduce/local/README.md.",
}


def check_gpu(platform, min_gib=8):
    """Lists the NVIDIA GPUs and stops with advice if there is none, or if vLLM 0.8.5 cannot use it."""
    gpus = []
    for fields in ("index,name,memory.total,compute_cap", "index,name,memory.total"):
        try:
            r = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True)
        except FileNotFoundError:
            break
        if r.returncode == 0 and r.stdout.strip():
            for line in r.stdout.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                gpus.append({"index": int(parts[0]), "name": parts[1], "memory_gib": int(parts[2]) / 1024,
                             "compute_capability": float(parts[3]) if len(parts) > 3 else None})
            break
    if not gpus:
        raise RuntimeError("No NVIDIA GPU found. " + GPU_ADVICE[platform])
    for g in gpus:
        cc = f", compute capability {g['compute_capability']}" if g["compute_capability"] else ""
        print(f"GPU {g['index']}: {g['name']}, {g['memory_gib']:.1f} GiB{cc}")
    capabilities = [g["compute_capability"] for g in gpus if g["compute_capability"]]
    if capabilities and max(capabilities) >= 12.0:
        raise RuntimeError("This GPU (RTX 50 series or newer) is too new for vLLM 0.8.5 and PyTorch 2.6, the versions "
                           "used in the project. Please run Steps 2 and 3 on Kaggle or Colab.")
    if capabilities and min(capabilities) < 7.0:
        raise RuntimeError("vLLM needs an NVIDIA GPU with compute capability 7.0 or higher (2018 or newer).")
    if max(g["memory_gib"] for g in gpus) < min_gib:
        print(f"Warning: less than {min_gib} GiB of GPU memory; Qwen3-1.7B may not fit.")
    return gpus


def hf_token(platform, ask=True):
    """Finds a Hugging Face token: HF_TOKEN, Kaggle or Colab Secrets, a saved login, or (if ask) a prompt.

    Only the Llama models need one (and Meta's approval for that account). Returns True if a token was found.
    """
    token = os.environ.get("HF_TOKEN")
    if not token and platform == "kaggle":
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            token = None
    if not token and platform == "colab":
        try:
            from google.colab import userdata
            token = userdata.get("HF_TOKEN")
        except Exception:
            token = None
    if not token:
        saved = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "token"
        token = saved.read_text(encoding="utf-8").strip() if saved.exists() else None
    if not token and ask and platform != "kaggle":
        import getpass
        token = getpass.getpass("Hugging Face token for the Llama models (press Enter to skip them): ").strip()
    if token:
        os.environ["HF_TOKEN"] = token
        print("Hugging Face token: found.")
        return True
    print("No Hugging Face token: Llama models are skipped (the Qwen3 models need none).")
    return False


def colab_drive_folder(name):
    """A folder on Google Drive, so the results stay when Colab ends the session."""
    from google.colab import drive
    drive.mount("/content/drive")
    folder = Path("/content/drive/MyDrive") / name
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Results go to Google Drive: {folder}")
    return folder


# ---- showing the reports ----------------------------------------------------------------------------------------

def show_markdown(path):
    from IPython.display import Markdown, display
    display(Markdown(Path(path).read_text(encoding="utf-8")))


def show_figures(report_json):
    """Shows each figure of the repository next to the one rebuilt in Step 1."""
    from IPython.display import HTML, display
    with open(report_json, encoding="utf-8") as f:
        figures = json.load(f)["figures"]

    def img(path):
        if not Path(path).exists():
            return "(missing)"
        data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
        return f'<img src="data:image/png;base64,{data}" style="width:100%">'

    rows = "".join(f'<tr><td colspan="2"><b>{f["title"]}</b> ({f["result"]})</td></tr>'
                   f'<tr><td style="width:50%">{img(f["committed"])}</td><td>{img(f["rebuilt"])}</td></tr>'
                   for f in figures)
    display(HTML(f"<table><tr><th>In the repository</th><th>Rebuilt now</th></tr>{rows}</table>"))
