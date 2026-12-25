# Project Report

**Silent Tool-Call Failures: How Quantization Degrades Function Calling and Structured Output in Small LLMs**

CSE498R Directed Research · Shawal Kabir Chy. · Faculty Advisor: Dr. Mohammad Shifat-E-Rabbi · Department of
Electrical and Computer Engineering, North South University · Fall 2026

**Read the report: [`report.pdf`](report.pdf)**

The report follows the department's CSE498R report template: cover, approval, declaration, acknowledgements,
abstract, contents and lists, five chapters and references.

| Part | What it covers |
|---|---|
| Front matter | cover, approval (supervisor and chairman), declaration, acknowledgements, abstract, table of contents, lists of figures and tables |
| Chapter 1. Introduction | background and motivation; purpose and goal (objectives, the four research questions, scope, what the project adds); organization of the report |
| Chapter 2. Research Literature Review | existing research and its limitations |
| Chapter 3. Methodology | system design (the pipeline of every run); hardware and software components (models, data, precisions, decoding, tools); implementation (runner, checkpoints, failure classes, statistics, quality checks, problems solved, reproducibility) |
| Chapter 4. Investigation/Experiment, Result, Analysis and Discussion | the experiments, the answers to RQ1-RQ4, the 8-bit KV cache, memory and speed, a summary and a discussion |
| Chapter 5. Conclusions | summary and deliverables, limitations, future improvement |
| References | 27 references in IEEE style |

Every number in the report comes from the files in [`results/`](../results/) and [`final_table/`](../final_table/README.md),
and the notebooks in [`reproduce/`](../reproduce/README.md) rebuild all of them.

## Building the PDF

From this folder: `xelatex report` three times (the later runs fill in the contents, the lists and the references).
The report uses the template's font, Times New Roman, so it needs XeLaTeX (not pdfLaTeX) and that font installed.
The NSU logo is read from [`figures/`](figures/) and the result figures from [`../results/figures/`](../results/figures/).
On Overleaf: upload `report.tex` and a folder `figures/` with `nsu_logo.jpg` and the four PNG files it uses, and
compile with XeLaTeX.
