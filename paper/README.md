# Paper

**Silent Tool-Call Failures: How Quantization Changes Function Calling and Structured Output in Small LLMs**

Shawal Kabir Chy. and Mohammad Shifat-E-Rabbi · Department of Electrical and Computer Engineering, North South
University

**Read the paper: [`paper.pdf`](paper.pdf)** (IEEE conference format, 8 pages)

| File | What it is |
|---|---|
| [`main.tex`](main.tex) | the LaTeX source |
| [`refs.bib`](refs.bib) | the references (BibTeX); every entry was checked against its source |
| [`paper.pdf`](paper.pdf) | the compiled paper |

Every number in the paper comes from the files in [`results/`](../results/) and
[`final_table/`](../final_table/README.md), and the notebooks in [`reproduce/`](../reproduce/README.md) rebuild all of
them. The whole project, with more detail on the method and the problems met, is in the
[project report](../report/report.pdf).

## Building the PDF

From this folder: `pdflatex main`, `bibtex main`, `pdflatex main`, `pdflatex main`. The figures are read from
[`../results/figures/`](../results/figures/). The class file `IEEEtran.cls` and the style `IEEEtran.bst` come with
TeX Live and MiKTeX. On Overleaf: upload `main.tex`, `refs.bib` and a folder `figures/` with the four PNG files the
paper uses (`penalty_by_size_free.png`, `taxonomy_free.png`, `constrained_gap.png`, `accuracy_memory_latency.png`),
and compile with pdfLaTeX.
