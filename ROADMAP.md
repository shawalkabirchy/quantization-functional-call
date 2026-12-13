# Roadmap

**Timeline:** 4 October to 2 December 2026 (9 weeks)
**Updates:** presented to the supervisor every Monday (A) and Wednesday (B) at 4:00 pm (Bangladesh time), 18 in total; each update is pushed here before the meeting
**Experiment freeze:** 22 November
Full plan: [`docs/roadmap.tex`](docs/roadmap.tex)

## Week 1 (4-10 Oct): Setup and reproduction
- [x] **Update 1 (Mon 5 Oct):** repository setup: README, roadmap, progress log, related-work notes
- [x] **Update 2 (Wed 7 Oct):** BFCL reproduced on Qwen3-4B-Instruct-2507 (FP16, prompt and FC modes) and compared with the leaderboard; related work grown to 12+ papers

## Week 2 (11-17 Oct): Evaluation script and baselines
- [x] **Update 3 (Mon 12 Oct):** own evaluation script (raw outputs saved, scored with BFCL's AST checker); configs for all models
- [x] **Update 4 (Wed 14 Oct):** FP16 baselines for all 5 core models

## Week 3 (18-24 Oct): Quantization sweep
- [x] **Update 5 (Mon 19 Oct):** INT8 and NF4 runs; GPTQ/AWQ checkpoints prepared (pushed Mon 2 Nov; AWQ checkpoints moved to Update 6)
- [x] **Update 6 (Wed 21 Oct):** GPTQ and AWQ runs; **first main results table** (pushed Tue 3 Nov)

## Week 4 (25-31 Oct): Failure taxonomy and midpoint
- [x] **Update 7 (Mon 26 Oct):** syntactic vs. semantic failure classifier (pushed Tue 3 Nov)
- [x] **Update 8 (Wed 28 Oct):** **midpoint**: accuracy drop by precision and model size; paper outline (pushed Tue 3 Nov)

## Week 5 (1-7 Nov): Constrained decoding
- [x] **Update 9 (Mon 2 Nov):** JSON-schema-constrained runs for all model x precision combinations; Setup section (pushed Tue 3 Nov)
- [x] **Update 10 (Wed 4 Nov):** **headline result**: how much of the quantization penalty constrained decoding removes (pushed Thu 5 Nov)

## Week 6 (8-14 Nov): Schema-stress suite
- [x] **Update 11 (Mon 9 Nov):** stress suite v1 (~150 cases, 6 failure classes); Introduction drafted (175 questions: 6 groups of 25 and a control group of 25; pushed Fri 6 Nov)
- [x] **Update 12 (Wed 11 Nov):** stress-suite results by failure class; Related Work section (pushed Tue 10 Nov)

## Week 7 (15-21 Nov): Stretch item and accuracy per gigabyte
- [x] **Update 13 (Mon 16 Nov):** one stretch item; latency benchmark (stretch item: 8-bit KV cache; pushed Sat 21 Nov)
- [x] **Update 14 (Wed 18 Nov):** accuracy vs. memory and latency curve; Method section (pushed Sat 21 Nov)

## Week 8 (22-28 Nov): Freeze and full draft
- [x] **Update 15 (Mon 23 Nov):** experiments frozen (22 Nov); all figures final; Results, Discussion, Limitations (pushed Sat 21 Nov)
- [x] **Update 16 (Wed 25 Nov):** full paper draft to supervisor (paper finished and checked; pushed Sun 13 Dec)

## Week 9 (29 Nov - 2 Dec): Revisions and release
- [ ] **Update 17 (Mon 30 Nov):** revisions from supervisor feedback; release preparation
- [ ] **Update 18 (Wed 2 Dec):** final paper submitted; public release v1.0 (code, results, stress suite, reproduction steps)

## Added at the supervisor's request
- [x] **Run it yourself:** notebooks to check and re-run the study on Kaggle, Google Colab or a local PC ([`reproduce/`](reproduce/README.md)); saved model answers as a release file; GPTQ and AWQ checkpoints public on Hugging Face (pushed Fri 4 Dec, tested 4-9 Dec)
