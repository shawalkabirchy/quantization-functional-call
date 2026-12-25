# Progress Updates

Newest first. One entry per supervisor meeting (Monday and Wednesday, 4:00 pm), pushed before the
meeting.

---

## Update 16: The paper
Planned: Wed 25 Nov · Pushed: Sun 13 Dec

**Done:**
- The paper, [`paper/paper.pdf`](paper/paper.pdf) (8 pages, IEEE conference format; source
  [`paper/main.tex`](paper/main.tex), references [`paper/refs.bib`](paper/refs.bib), build notes in
  [`paper/README.md`](paper/README.md)), with Dr. Mohammad Shifat-E-Rabbi as co-author
- New title: "How Quantization *Changes* Function Calling ..." instead of "Degrades", because the small models move in
  both directions (Llama-3.2-3B gains up to 28 points with free decoding)
- 35 references as BibTeX, each checked against its source. Related Work now includes three NeurIPS 2026 workshop
  papers that also use BFCL (Roshaan et al., Singh, Ponrajan et al.); the Results compare our missed calls of
  Qwen3-1.7B at NF4 with those of Roshaan et al.
- Every number checked again against [`results/`](results/) and [`final_table/`](final_table/README.md) (13 Dec).
  Sentences that said more than the numbers were fixed: the constraint removes "most or all" of three losses (one of
  them only 68%); the best trade-off is Qwen3-4B with GPTQ or AWQ (NF4 is more than two points behind); the speed
  ratios are for free decoding
- Compiled on Kaggle (CPU only): no errors, no undefined references or citations

**Result:** the paper is complete and every number in it can be traced to a file in the repository.

**Problem:** for the three workshop papers only their abstracts were available, so the paper cites only what the
abstracts say.

**Next:** revisions after the supervisor's feedback (Update 17), then the v1.0 release (Update 18).

---

## Project report
Written for the supervisor · Pushed: Wed 9 Dec · Revised: Fri 25 Dec

**Done:**
- The project report, [`report/report.pdf`](report/report.pdf) (42 pages; LaTeX source
  [`report/report.tex`](report/report.tex)), in the format of the department's CSE498R report template: cover,
  approval (supervisor and chairman), declaration, acknowledgements, abstract, contents, five chapters and IEEE
  references. It covers the whole project in one document: the background and related work, the system design, tools
  and implementation (with the problems met and how they were solved), the results for RQ1-RQ4, the 8-bit KV cache,
  memory and speed, the discussion, the timeline, the limitations and future improvement
- Every number in the report checked against [`results/`](results/) and [`final_table/`](final_table/README.md), and
  every reference against its source (9 Dec, again on 25 Dec)
- Revised on 25 Dec: clearer wording, four more related papers, the irrelevance scores in Section 4.2, and corrections
  in the text (what ACBench measured with a quantized KV cache, the order in which the failure classes are checked, and
  two weak spots of the stress suite that appear only after quantization). No result changed
- The December test runs added to [`notes/compute_log.md`](notes/compute_log.md)

**Next:** the final paper and the v1.0 release.

---

## Run it yourself: notebooks for Kaggle, Colab and a local PC
Requested by the supervisor · Pushed: Fri 4 Dec · Test results added: Wed 9 Dec

**Done:**
- New folder [`reproduce/`](reproduce/README.md) with one folder each for Kaggle, Google Colab and a local PC. Each
  has the same three notebooks:
  1. Check the results without a GPU (about 5-15 minutes): the scripts in [`src/`](src/) rebuild every score, table,
     test and figure from the saved model answers, and each file is compared with the one in the repository
  2. Quick GPU test (about 20-40 minutes): Qwen3-1.7B at all five precisions, in free and constrained decoding, 35
     questions per run, compared answer by answer with the paper's runs
  3. Full re-run of any part of the study, in seven parts that each fit in one Kaggle session
- The saved model answers of all 112 runs (`results/raw/`, too large for git) are now the file `raw.zip` of the GitHub
  release [`answers-v1`](https://github.com/shawalkabirchy/quantization-functional-call/releases/tag/answers-v1)
- The ten GPTQ and AWQ checkpoints on Hugging Face ([shawalkabir](https://huggingface.co/shawalkabir)) are now
  public, each with a model card (recipe, scores, license). The Llama ones include Meta's license, Acceptable Use
  Policy and notice, as the Llama 3.2 license asks. The commits the paper used are unchanged
- Three rows in [`notes/decisions.md`](notes/decisions.md)

**Result:** anyone can check that the results follow from the code, without a GPU, and run any part of the study
again with the same checkpoints and package versions. No Hugging Face token is needed except for the Llama models.

**Tested (4-9 Dec):**
- Step 1 on Kaggle and on Colab: everything matches (all 112 score files, all 24 tables, both checks). The six figures
  have exactly the same pixels; only their PNG bytes differ between Windows, where they were drawn, and Linux, so the
  check now compares pixels
- Step 2 on Kaggle (T4 x2, 20 minutes): 10 of 10 runs; the same prompt for 350 of 350 answers, the same answer word for
  word for 342 (98%), the same verdict for 344 (98%). GPTQ and AWQ were downloaded from the public repositories
  without a token
- The local notebooks, run on a Kaggle T4 as if on a PC: Step 3 on 2 questions per category (FP16, GPTQ and the 8-bit
  KV cache; BFCL, stress suite and latency) finished 9 of 9 runs; started again, it skipped all 9 as already done,
  and the repository folder stayed unchanged. This test found one bug (sorting stress-suite runs in the comparison),
  now fixed

**Problem:** not tested on a real Windows PC or in WSL2, only on Linux. Steps 2 and 3 were not run on Colab (they need
a free Colab GPU), and the full re-run with all questions was not run again.

---

## Update 15: Experiments frozen; full paper body
Planned: Mon 23 Nov · Pushed: Sat 21 Nov

**Done:**
- Experiments frozen: no new runs after Update 13; everything from here uses the results already in
  [`results/`](results/)
- Paper ([`paper/main.tex`](paper/main.tex)): Results for RQ1-RQ4, the 8-bit KV cache and memory and speed, written
  as text; the main table now shows free and constrained decoding; new table for the KV cache and the
  accuracy vs. memory and latency figure; Discussion, Limitations, Conclusion and the abstract written. Only the
  references are left (Update 16)
- All six figures drawn again from one script ([`src/figures.py`](src/figures.py)): each is identical to the
  committed one. Every number in the paper's two accuracy tables was checked against
  [`results/summary.csv`](results/summary.csv) by a script (15 rows, no difference)

**Result:** the paper now states the main message in one place: for small models, quantization mostly changes
format habits; constrained decoding removes format losses but not content losses, and can turn a broken answer into
no call; Qwen3-4B with 4-bit weights is the best balance of accuracy, memory and speed.

**Problem:** the paper is built on Overleaf, not in the repository; this update has not been compiled yet. The
practical advice in the Discussion rests on five models from two families.

**Next (Update 16, planned Wed 25 Nov):** full draft to the supervisor: references as BibTeX, title, every number
checked against `results/`, proofreading.

---

## Update 14: Accuracy vs. memory and latency; Method section
Planned: Wed 18 Nov · Pushed: Sat 21 Nov

**Done:**
- One figure with Overall accuracy against the memory the weights take and against the time for a whole answer
  at batch size 1, for free and constrained decoding, with the Pareto frontier
  ([figure](results/figures/accuracy_memory_latency.png), `python src/figures.py tradeoff`). No new GPU runs: the
  accuracy comes from the main runs, memory and time from Update 13
- Paper ([`paper/main.tex`](paper/main.tex)): the Method section written as text (failure classes with a table,
  statistics, how much the constraint removes, the stress suite, the 8-bit KV cache, latency and memory)

**Result:** in all four panels the same kind of point marks the knee of the frontier: Qwen3-4B with 4-bit weights.
With 2.5 GiB of weights, Qwen3-4B AWQ (86.98 free, 87.48 constrained) and GPTQ (86.60 free) come within 2 points (AWQ:
1.6) of the most accurate run of any model (88.42 free, 89.04 constrained), with a third of the memory of Qwen3-4B in
FP16 (7.6 GiB) and a sixth of Qwen3-8B in FP16 (15.3 GiB). Below about 2 GiB only the small models fit, and their
accuracy depends on the method: Qwen3-1.7B AWQ is the best of them (75.94 free, 80.81 constrained at 1.3 GiB).

**Problem:** the paper was not compiled in this update; its LaTeX structure was checked by a script (braces,
environments, references). The memory axis shows the weights only; the KV cache fills whatever memory is left.

**Next (Update 15, planned Mon 23 Nov):** experiments frozen; all figures final; Results, Discussion and Limitations.

---

## Update 13: 8-bit KV cache (stretch item); latency benchmark
Planned: Mon 16 Nov · Pushed: Sat 21 Nov

**Done:**
- Stretch item: the five FP16 models answered BFCL's 1,390 questions and the stress suite again with an 8-bit KV
  cache (FP8 E4M3 in vLLM), in free decoding. Weights, prompts and decoding are those of the FP16 runs, so only the
  KV cache changes. Tested against FP16 as in Updates 7, 8 and 12 ([`src/kv_cache.py`](src/kv_cache.py),
  [report](results/kv_cache.md), [tests](results/kv_cache.csv), [stress tests](results/kv_cache_stress.csv))
- Latency at batch size 1 for all 30 configs (the 25 main ones and the 5 with the 8-bit KV cache): the same 35
  questions one at a time, in free and constrained decoding ([`src/latency.py`](src/latency.py),
  [tables](results/latency.md), [all values](results/latency.csv))
- Both ran on Kaggle in two parts ([A](notebooks/08_kv_latency_run_A.ipynb), [B](notebooks/08_kv_latency_run_B.ipynb),
  4.5 GPU hours, plus a short re-run of one model), and every step finished. Every answer was scored again on a PC with the same result, and every
  prompt is the same as in the main runs

**Result:** the 8-bit KV cache leaves four of the five models unchanged (-1.42 to +0.29 points, none significant).
Only Qwen3-1.7B changes significantly: it loses 58 AST answers and gains 28, mostly through its old habit of one
`}` too many (75 such answers at FP16, 102 with the 8-bit KV cache); 42 of its new invalid-JSON answers are right
once that brace is removed. No stress-suite group changes significantly. The same memory holds twice as many tokens
of keys and values, but writing is 14% to 23% slower on the T4, which has no FP8 hardware.

| Batch size 1, free decoding | FP16 | INT8 | NF4 | GPTQ | AWQ |
|---|---:|---:|---:|---:|---:|
| Tokens per second, Qwen3-4B | 25.2 | 6.1 | 21.6 | 58.9 | 41.1 |
| Time to the first token (ms), Qwen3-4B | 181 | 394 | 1,512 | 220 | 305 |

The pattern holds for all five models: GPTQ writes fastest (1.5 to 2.3 times FP16), INT8 (bitsandbytes) slowest
(3 to 7 times slower than FP16), and NF4 is 7 to 15 times slower to the first token. Constrained decoding adds
about 0.35 to 0.5 s before the first token (building the grammar) and leaves the writing speed about the same.

**Problem:** the first timing of Llama-3.2-3B FP16 was three times too slow, with the same answers, so the GPU was
slow, not the model; it was timed again on 21 Nov, and the GPU also slowed down during part of that run. With one
run per config, differences of about 20% or less are not meaningful. The 8-bit KV cache was not run with
constrained decoding.

**Next (Update 14, planned Wed 18 Nov):** accuracy vs. memory and latency curve; Method section.

---

## Update 12: Schema-stress results; Related Work
Planned: Wed 11 Nov · Pushed: Tue 10 Nov

**Done:**
- The schema-stress suite ran on all 25 model and precision combinations, in free and constrained decoding: 50 runs
  on Kaggle in two parts ([A](notebooks/07_stress_run_A.ipynb), [B](notebooks/07_stress_run_B.ipynb)), all
  finished. Every answer was scored again on a PC, with the same result
- Results by group and level, failure classes per group, and paired tests against FP16
  ([`src/stress_analysis.py`](src/stress_analysis.py), [report](results/stress.md),
  [accuracy](results/stress_accuracy.csv), [failure classes](results/stress_failures.csv),
  [tests](results/stress_significance.csv))
- Paper ([`paper/main.tex`](paper/main.tex)): Results for RQ4 with a table; Related Work written as text; RQ4 in
  the abstract and the Introduction. The literature was checked again, and two new preprints were added to
  [`notes/related_work.md`](notes/related_work.md)

**Result:** no schema feature breaks across the board as precision drops. The clearest case is objects nested three
levels deep in Qwen3-4B:

| Qwen3-4B, nested 3 levels deep (6 questions) | FP16 | INT8 | NF4 | GPTQ | AWQ |
|---|---:|---:|---:|---:|---:|
| Free decoding | 6 | 5 | 0 | 0 | 0 |
| Constrained decoding | 6 | 6 | 6 | 6 | 6 |

Each of these 19 failures is right once only its closing braces are fixed, so the constraint removes it, as in
Update 10. Qwen3-4B and Qwen3-8B get almost every question right at every precision. The weak spots of the smaller
models are already there at FP16: Qwen3-1.7B adds an extra brace after a number, and Llama-3.2-3B writes non-ASCII
letters as wrong `\u` escapes.

**Problem:** the groups are small (25 questions), so only large changes pass the significance test: 7 of 280 do,
and the Qwen3-4B nesting drop (25 to 19 in the group) does not. Llama-3.2-1B fails the plain control itself (23 of
25 empty answers at FP16), so its groups cannot be read against the control. In the number group, every wrong value
is in a product ID, not in the number; the suite stays as it was run, and a version 2 could leave the ID out.

**Next (Update 13, planned Mon 16 Nov):** one stretch item; latency benchmark.

---

## Update 11: Schema-stress suite v1; Introduction
Planned: Mon 9 Nov · Pushed: Fri 6 Nov

**Done:**
- Schema-stress suite v1: 175 questions in 7 groups of 25 ([`data/stress_suite/`](data/stress_suite/README.md)).
  Six groups each stress one schema feature (nested objects, enum codes, integer vs. float, optional
  arguments, non-ASCII strings, 50-function menus); the seventh is a plain control without any of them.
  Each group has 3 or 4 levels, for example the nesting depth or the number of codes
- The suite is made from templates with fixed seeds by [`src/stress_suite.py`](src/stress_suite.py). Its
  `--check` confirms that the files are exactly what the generator makes, that BFCL's checker accepts every
  correct call and the call matches the schema, and that 220 wrong calls are rejected
- `src/run_eval.py` and `src/score.py` now also run the suite (`--categories stress`). Re-scoring all 50
  existing runs gives byte-identical scores
- Kaggle notebook for the runs ([`notebooks/07_stress.ipynb`](notebooks/07_stress.ipynb)): all 25
  combinations, free and constrained, with a quick check before the long runs. All 175 schemas compile with
  XGrammar 0.1.18, the version vLLM uses (checked on a PC with the Qwen3 and Llama-3.2 tokenizers)
- First draft of the paper's Introduction ([`paper/main.tex`](paper/main.tex))

**Result:** the suite is ready to run; the results are Update 12. The longest prompt (a 50-function menu) is
3,662 tokens, within the 4,096-token prompt budget; every other prompt is under 700.

**Problem:** with a description for each argument, 50 functions need about 4,150 tokens and do not fit, so the
menu functions have no argument descriptions. Inside objects nested 2 or 3 levels deep, BFCL's checker compares
strings exactly (elsewhere it ignores case and some punctuation), so those questions state the values exactly.

**Next (Update 12, planned Wed 11 Nov):** run the suite on all 25 combinations in both modes; results by
group and level; Related Work section.

---

## Update 10: How much of the quantization penalty constrained decoding removes (headline)
Planned: Wed 4 Nov · Pushed: Thu 5 Nov

**Done:**
- Free vs. constrained for all 20 quantized runs: the change from FP16 in each mode, their difference with a
  bootstrap 95% interval, and the share of each significant free loss that the constraint removes
  ([`src/gap.py`](src/gap.py), [report](results/constrained_vs_free.md), [table](results/gap.csv),
  [figure](results/figures/constrained_gap.png))
- What happens under the constraint to the answers that failed on format ([transitions](results/transitions.csv))
- Failure classes and significance tests for the 25 constrained runs
  ([classes](results/taxonomy_constrained.csv), [figure](results/figures/taxonomy_constrained.png),
  [tests](results/significance_constrained.csv), [figure](results/figures/penalty_by_size_constrained.png))
- Results section of the paper outline filled in for RQ3 ([`paper/main.tex`](paper/main.tex))

**Result:** the constraint removes a quantization loss only when the loss is a format error over the right content.

| Significant free loss | Free change | Constrained change | Loss removed |
|---|---:|---:|---:|
| Qwen3-1.7B INT8 | -3.14 | +0.33 | 111% |
| Qwen3-1.7B GPTQ | -33.31 | -10.81 | 68% |
| Llama-3.2-1B-Instruct AWQ | -18.59 | -0.44 | 98% |
| Qwen3-4B NF4 | -2.35 | -2.13 | 9% (not different from 0) |
| Qwen3-8B GPTQ | -2.31 | -1.70 | 26% (not different from 0) |
| Llama-3.2-1B-Instruct NF4 | -20.38 | -30.36 | -49% (larger) |
| Llama-3.2-1B-Instruct GPTQ | -25.00 | -45.29 | -81% (larger) |

Format losses with the right content underneath go away (Qwen3-1.7B GPTQ: 279 of its 414 format failures become
right). Content losses stay (Qwen3-4B, Qwen3-8B). Llama-3.2-1B NF4 and GPTQ get worse: forced to write valid
JSON, they answer with no call. The free-mode gains of Llama-3.2-3B (+8.35 to +28.14) disappear, because the
constraint fixes FP16's format errors too. Syntactic failures fall from 6,844 to 53, but semantic ones rise from
4,781 to 8,902: the constraint fixes the format and shows the content errors behind it. Under the constraint,
8 of the 20 changes are significant.

**For the meeting:** is this the headline for the paper? Next is the schema-stress suite (Updates 11-12).

**Next (Update 11, planned Mon 9 Nov):** stress suite v1 (about 150 cases, 6 failure classes); Introduction drafted.

---

## Update 9: Constrained decoding for all 25 combinations
Planned: Mon 2 Nov · Pushed: Tue 3 Nov (delayed: campus closure and illness)

**Done:**
- JSON-schema-constrained runs (vLLM guided decoding with XGrammar) for all five core models at all five
  precisions, 1,390 BFCL `non_live` questions each: [report](results/constrained.md),
  [main table](results/main_table_constrained.md), [scores](results/summary.csv), notebooks:
  [template](notebooks/06_constrained.ipynb), [part A](notebooks/06_constrained_run_A.ipynb),
  [part B](notebooks/06_constrained_run_B.ipynb)
- All 25 runs re-scored on a PC: the same scores. Every prompt is the same as in the free run, and every
  answer that parses matches its schema
- INT8 and GPTQ checkpoints made again (the old ones were not kept): the GPTQ losses are identical to
  Update 6 on all 1,008 layers. The GPTQ checkpoints are now saved on Hugging Face (private)
- Setup section of the paper written ([`paper/main.tex`](paper/main.tex))

**Result** (Overall = BFCL's Non-Live Overall Acc, %, constrained):

| Model | FP16 | INT8 | NF4 | GPTQ | AWQ |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 82.46 | 82.79 | 78.50 | 71.65 | 80.81 |
| Qwen3-4B | 88.25 | 89.04 | 86.12 | 86.85 | 87.48 |
| Qwen3-8B | 88.58 | 88.21 | 88.27 | 86.88 | 88.83 |
| Llama-3.2-1B-Instruct | 48.19 | 45.50 | 17.83 | 2.90 | 47.75 |
| Llama-3.2-3B-Instruct | 71.04 | 69.42 | 65.96 | 64.71 | 68.98 |

24 of the 25 runs score higher than in free mode; FP16 rises for every model, most for Llama-3.2-3B
(+39.66 points). The exception is Llama-3.2-1B GPTQ (11.40 to 2.90): under the constraint it answers
with an empty list (no call) on 1,112 of the 1,150 AST questions. Only 93 of the 34,750 answers do not
parse: 81 were cut off at 4,096 tokens (mostly calls repeated without end) and 12 stopped early. The
tests and the split into syntactic and semantic failures are Update 10.

**Next (Update 10, planned Wed 4 Nov):** headline result: how much of the quantization penalty
constrained decoding removes.

---

## Update 8: Accuracy drop by precision and model size (midpoint)
Planned: Wed 28 Oct · Pushed: Tue 3 Nov (delayed: campus closure and illness)

**Done:**
- Key figure: change in accuracy from FP16 for each precision, models smallest first
  ([figure](results/figures/penalty_by_size_free.png))
- Significance tests for all 20 quantized runs, paired by question: McNemar's exact test with Holm's
  correction, and bootstrap 95% intervals ([`src/significance.py`](src/significance.py),
  [report](results/significance_free.md), [table](results/significance_free.csv))
- Paper outline: every section in bullet points, IEEE conference template ([`paper/main.tex`](paper/main.tex))
- Choices recorded in [`notes/decisions.md`](notes/decisions.md)

**Result:** 11 of the 20 changes are significant (Holm-adjusted p < 0.05).

| Model | Significant changes (points) | Not significant |
|---|---|---|
| Qwen3-1.7B | GPTQ -33.31, INT8 -3.14, AWQ +3.38 | NF4 |
| Qwen3-4B | NF4 -2.35 | INT8, GPTQ, AWQ |
| Qwen3-8B | GPTQ -2.31 | INT8, NF4, AWQ |
| Llama-3.2-1B-Instruct | GPTQ -25.00, NF4 -20.38, AWQ -18.59 | INT8 |
| Llama-3.2-3B-Instruct | GPTQ +28.14, NF4 +21.37, AWQ +8.35 | INT8 |

The larger Qwen3 models barely move, with only small changes (at most 2.35 points) significant.
Within each family the smallest model is hurt most, but size alone does not predict the change:
Llama-3.2-3B gains with every 4-bit method. INT8 is the gentlest precision: a significant change only
for Qwen3-1.7B. These are single greedy runs, so the tests cover the choice of questions, not
run-to-run noise.

**For the meeting:** choose one stretch item for Week 7 (pre-execution verifier, API-Bank or KV-cache
quantization), or drop it to catch up (the plan's first fallback rule); confirm the paper template.

**Next (Update 9, planned Mon 2 Nov):** constrained decoding for all 25 combinations; Setup section.

---

## Update 7: Syntactic vs. semantic failure classifier
Planned: Mon 26 Oct · Pushed: Tue 3 Nov (delayed: campus closure and illness)

**Done:**
- [`src/taxonomy.py`](src/taxonomy.py) sorts every failed answer into a class: S1 not valid JSON, S2 does
  not match the schema (syntactic); M1 wrong function, M2 wrong argument value, M3 wrong number of calls,
  M4 a call on an irrelevance question, M5 no call (semantic). The schema is the one constrained
  decoding enforces ([`src/schema.py`](src/schema.py), from Update 3)
- All 25 free runs classified: [report](results/taxonomy_free.md), [counts](results/taxonomy_free.csv),
  [figure](results/figures/taxonomy_free.png)
- Checked by hand on two random samples of 40 failures: the final version agrees on all 80
  ([`notes/taxonomy_check.md`](notes/taxonomy_check.md)). The counts match the scores on every run
- Rules recorded in [`notes/decisions.md`](notes/decisions.md): an invented argument or function name is
  syntactic, because the schema does not allow it

**Result:** 6,844 of the 11,625 failures in the 25 runs (58.9%) are syntactic.

| Model | Syntactic share of failures (5 precisions) |
|---|---|
| Qwen3-1.7B | 24.3% to 63.3% |
| Qwen3-4B | 6.5% to 9.6% |
| Qwen3-8B | 7.5% to 10.6% |
| Llama-3.2-1B-Instruct | 43.9% to 84.9% |
| Llama-3.2-3B-Instruct | 59.0% to 90.1% |

Qwen3-4B and Qwen3-8B fail mostly on argument values, at every precision. In the three smaller models,
quantization mostly moves the syntactic counts: Qwen3-1.7B GPTQ has 273 more syntactic failures than
FP16 and 63 more semantic ones; Llama-3.2-1B GPTQ has 481 more syntactic ones; Llama-3.2-3B GPTQ has
441 fewer. A format error hides any content error in the same answer, so the two counts are not
independent.

**Next (Update 8, planned Wed 28 Oct):** accuracy drop by precision and model size, with significance
tests; paper outline.

---

## Update 6: GPTQ and AWQ results; first main table
Planned: Wed 21 Oct · Pushed: Tue 3 Nov (delayed: campus closure and illness)

**Done:**
- GPTQ and AWQ runs for all five core models (free mode, 1,390 BFCL `non_live` questions each):
  [report](results/gptq_awq.md), [scores](results/summary.csv), notebooks:
  [GPTQ](notebooks/05_gptq_awq_run_gptq.ipynb), [AWQ](notebooks/05_gptq_awq_run_awq.ipynb),
  [Qwen3-8B AWQ](notebooks/05_gptq_awq_run_qwen3-8b_awq.ipynb)
- First main table: all 25 model and precision combinations ([main table](results/main_table.md))
- AWQ checkpoints saved on Hugging Face (private)
- All 10 runs re-scored on a PC: the same verdict on every question. Every prompt is the same as in
  the FP16 run

**Result** (Overall = BFCL's Non-Live Overall Acc, %):

| Model | FP16 | INT8 | NF4 | GPTQ | AWQ |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 72.56 | 69.42 | 69.06 | 39.25 | 75.94 |
| Qwen3-4B | 88.04 | 88.29 | 85.69 | 86.60 | 86.98 |
| Qwen3-8B | 88.29 | 87.27 | 88.00 | 85.98 | 88.42 |
| Llama-3.2-1B-Instruct | 36.40 | 34.94 | 16.02 | 11.40 | 17.81 |
| Llama-3.2-3B-Instruct | 31.38 | 34.02 | 52.75 | 59.52 | 39.73 |

Qwen3-4B and Qwen3-8B stay within 2.35 points of FP16 at every precision. The three smaller models move
a lot, and mostly through format. Qwen3-1.7B falls 33.31 points with GPTQ: 395 of its AST answers do
not parse (121 at FP16), 221 of them with one `}` too many. Llama-3.2-1B falls with NF4, GPTQ and AWQ,
often copying the function definition. Llama-3.2-3B rises with all three, partly because its habit of leaving
out the closing `]` fades. These are single runs, not yet tested for significance (Update 8).
Constrained decoding (Update 9) will show how much of each change is format.

**Problem:** Qwen3-8B AWQ needed three more settings that no other checkpoint uses: an FP16 copy of the
weights on disk (system memory), limits on AWQ's scales (an FP16 overflow made every value NaN), and
smaller working chunks (GPU memory). The quantization settings and calibration are unchanged; the
[report](results/gptq_awq.md) and [`notes/decisions.md`](notes/decisions.md) have the details.

**Next (Update 7, planned Mon 26 Oct):** syntactic vs. semantic failure classifier.

---

## Update 5: INT8 and NF4 results
Planned: Mon 19 Oct · Pushed: Mon 2 Nov (delayed: campus closure and illness)

**Done:**
- INT8 and NF4 runs for all five core models (free mode, 1,390 BFCL `non_live` questions each):
  [report](results/int8_nf4.md), [scores](results/summary.csv),
  [main notebook](notebooks/04_int8_nf4_run_main.ipynb),
  [Qwen3-8B NF4 rerun](notebooks/04_int8_nf4_run_qwen3-8b_nf4.ipynb)
- INT8 checkpoints made with [`src/quantize.py`](src/quantize.py), because vLLM only loads 8-bit
  bitsandbytes models that are already quantized; NF4 is quantized by vLLM while loading
- 4-bit checkpoints made with one recipe: GPTQ for all five models, AWQ for four; the recipe and the
  reasons for it are in [`notes/decisions.md`](notes/decisions.md)
- All 10 runs re-scored on a PC: the same verdict on every question. Every prompt is the same as in
  the FP16 run

**Result** (Overall = BFCL's Non-Live Overall Acc, %):

| Model | FP16 | INT8 | NF4 |
|---|---:|---:|---:|
| Qwen3-1.7B | 72.56 | 69.42 | 69.06 |
| Qwen3-4B | 88.04 | 88.29 | 85.69 |
| Qwen3-8B | 88.29 | 87.27 | 88.00 |
| Llama-3.2-1B-Instruct | 36.40 | 34.94 | 16.02 |
| Llama-3.2-3B-Instruct | 31.38 | 34.02 | 52.75 |

INT8 stays within about 3 points of FP16 on every model, and Qwen3-4B and 8B barely change in either
format. The two big moves are both Llama at NF4, and format plays a large part in both. Llama-3.2-1B
falls 20.38 points: 430 of its AST answers do not parse (109 at FP16), many of them copying the
function definition. Llama-3.2-3B rises 21.37 points, because its habit of leaving out the closing `]`
nearly disappears (503 answers at FP16, 76 at NF4). With the bracket repair from Update 4 applied to
both runs as a check, its gain is 9.60 points, and its irrelevance score falls from 60.42 to 26.25.
These are single runs, not yet tested for significance (Update 8).

**Problem:** The Qwen3-8B AWQ checkpoint is not ready. That job stopped in its first layer with no
error, most likely out of system memory. A fix is tested on small models and has not yet run on the
full model. AWQ failed on the T4 twice before that (GPU memory, then a compiled module we do not
build); both are fixed, and the other four checkpoints are made. Qwen3-8B also needed reruns for INT8
and NF4; the [report](results/int8_nf4.md) has the details.

**Next (Update 6, planned Wed 21 Oct):** GPTQ and AWQ runs; first main results table.

---

## 2026-10-12 (Update 4)

**Done:**
- FP16 baselines for all five core models with the Update 3 script (free mode, 1,390 BFCL `non_live`
  questions each): Qwen3-1.7B, Qwen3-4B and Qwen3-8B (thinking off), Llama-3.2-1B-Instruct and
  Llama-3.2-3B-Instruct ([notebook](notebooks/03_fp16_baselines.ipynb),
  [report](results/baseline_fp16.md), [scores](results/summary.csv))
- Qwen3-8B split across Kaggle's two T4s; the other models use one T4
- All five runs re-scored on a PC: the same verdict on every question

**Result** (Overall = BFCL's Non-Live Overall Acc, %):

| Model | Overall | Irrelevance | Parsed, AST questions |
|---|---:|---:|---:|
| Qwen3-1.7B | 72.56 | 77.92 | 89.48 |
| Qwen3-4B | 88.04 | 84.58 | 99.83 |
| Qwen3-8B | 88.29 | 87.08 | 99.91 |
| Llama-3.2-1B-Instruct | 36.40 | 82.92 | 90.52 |
| Llama-3.2-3B-Instruct | 31.38 | 91.25 | 52.00 |

Qwen3 gains a lot from 1.7B to 4B and very little from 4B to 8B. Llama-3.2-3B scores below
Llama-3.2-1B because 503 of its answers leave out the closing `]` of the JSON array, which our strict
parser counts as a failure (with the `]` added it would score 46.02). Llama-3.2-1B often makes no call
at all (288 of 1,150 AST questions).

**Problem:** For Qwen3-1.7B and Llama-3.2-3B, format failures are already large at FP16, so for these
two models a drop after quantization will mix format and content. The failure classifier (Update 7)
and constrained decoding (Update 9) are planned to separate the two.

**Next (Update 5, Mon 19 Oct):** INT8 and NF4 runs; GPTQ and AWQ checkpoints prepared.

---

## 2026-10-12 (Update 3)

**Done:**
- Our own evaluation script: [`src/run_eval.py`](src/run_eval.py) runs a model with vLLM in free or
  JSON-schema-constrained mode and saves every raw answer, plus the model revision, software versions,
  GPU, memory and speed; [`src/score.py`](src/score.py) scores the answers with BFCL's own AST checker.
  Design choices (prompt format, greedy decoding, strict parser) are in
  [`notes/decisions.md`](notes/decisions.md)
- Scorer checked against BFCL without a GPU: re-scoring the 1,390 Update 2 answers gives BFCL's verdict
  on every question ([`src/check_scorer.py`](src/check_scorer.py))
- Sanity check on Kaggle ([notebook](notebooks/02_eval_sanity_check.ipynb),
  [report](notes/eval_sanity_check.md), [scores](results/summary.csv))
- One config per model in [`configs/`](configs/), each pinned to a Hugging Face commit;
  [compute log](notes/compute_log.md) started

**Result:** The script works. On Qwen3-4B-Instruct-2507 (FP16, one T4) it scores 89.29% overall
(BFCL's Non-Live Overall Acc), against 87.81% (FC mode) and 86.31% (prompt mode) for BFCL's own
harness: 1.48 points from the closer run. Only 9 of 1,390 answers were invalid JSON, all in Java and
JavaScript questions where an argument is a string that contains JSON. Constrained decoding returned
valid JSON for all 21 test questions.

**Problem:** None. Access to Llama 3.2 has been approved, so the second model family stays as planned.

**Next (Update 4, Wed 14 Oct):** FP16 baselines for all 5 core models (Qwen3-1.7B, 4B and 8B,
Llama-3.2-1B and 3B).

---

## 2026-10-05 (Update 2)

**Done:**
- BFCL reproduced on Kaggle (one T4, FP16) with `Qwen/Qwen3-4B-Instruct-2507` in prompt and FC modes,
  on all 1,390 `non_live` questions ([notebook](notebooks/01_bfcl_reproduction.ipynb),
  [report](notes/bfcl_repro.md), [scores](results/bfcl_repro/))
- Related work grown from 5 to 16 directly related papers after a fresh novelty check on arXiv,
  Google Scholar and GitHub ([`notes/related_work.md`](notes/related_work.md))

**Result:** Reproduced. Overall non-live accuracy is 86.31% (prompt) and 87.81% (FC), against 86.44% and
87.88% on the leaderboard. Every category is within 2 points, and no category differs by more than
one question.

**Problem:** vLLM 0.8.5 raises BFCL's temperature of 0.001 to 0.01 and adds the model's default top-k
and top-p, so decoding is near-greedy rather than strictly greedy. Our own evaluation script will set
every decoding parameter explicitly.

**Next (Update 3, Mon 12 Oct):** our own evaluation script (raw outputs saved, scored with BFCL's AST
checker); configs for all models.

---

## 2026-10-03 (Update 1)

**Done:**
- Repository set up: README with the problem statement and four research questions, a 9-week
  [roadmap](ROADMAP.md), and the folder structure
- Project proposal and roadmap added to [`docs/`](docs/)
- Related-work notes started: 5 directly related papers and 10 background papers
  ([`notes/related_work.md`](notes/related_work.md))
- Design decisions log started ([`notes/decisions.md`](notes/decisions.md))

**Result:** Scope fixed: 5 models × 5 precisions × 2 decoding modes = 50 core evaluation runs.

**Problem:** No lab GPU is available, so all experiments will run on Kaggle (2× T4), with Google
Colab as backup. T4 GPUs do not support BF16, so FP16 will be the full-precision baseline.
Access to Llama 3.2 has been requested on Hugging Face and is awaiting approval.

**Next (Update 2, Wed 7 Oct):** reproduce BFCL on Qwen3-4B-Instruct-2507 (FP16, prompt and FC
modes) and compare against the leaderboard; grow related work to 12+ papers with a fresh check for any recent study on
quantization and function calling.
