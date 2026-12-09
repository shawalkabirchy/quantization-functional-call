# Compute Log

Kaggle GPU time, to keep track of the weekly GPU quota. Kaggle counts the whole session while a GPU
is attached, not only the time the GPU is busy.

| Date | Run | GPU | Time (h) | Notes |
|---|---|---|---:|---|
| 2026-10-03 | Update 2: BFCL reproduction, Qwen3-4B-Instruct-2507, prompt + FC mode (2 × 1,390 questions) | T4 ×2 (one used) | 0.3 | Notebook ran 18 minutes (08:21-08:40 UTC) |
| 2026-10-12 | Update 3: sanity check of our script, Qwen3-4B-Instruct-2507, free mode (1,390 questions) + constrained check (21 questions) | T4 ×2 (one used) | ~1.4 | Session from about 07:30 to 08:51 UTC, including a first try that stopped at the environment check (07:34) and pauses between steps; the GPU was busy for about 13 minutes |
| 2026-10-12 | Update 4: FP16 baselines, 5 models, free mode (5 × 1,390 questions) | T4 ×2 (both for Qwen3-8B, one for the others) | ≥0.6 | Notebook ran 36 minutes (15:02-15:38 UTC); loading and answering took about 34 of them. The session was open longer: the packages came from the cache of an earlier start in the same session, whose time was not recorded |
| 2026-10-29 | Update 5: INT8 and NF4 main session, 9 of 10 runs finished, plus the quick check and INT8 checkpoints | T4 ×2 (one used per run) | ~8.0 | Interactive session, 10:07-18:08 UTC. Includes the Qwen3-8B INT8 run that ran out of memory, the unfinished Qwen3-8B NF4 tries and idle time |
| 2026-10-29 | Update 5: Qwen3-8B NF4 rerun (1,390 questions) | T4 ×2 (one used) | 1.5 | Save & Run All, 18:21-19:49 UTC |
| 2026-10-29 | Update 6: GPTQ for all five models (quantize, then 1,390 questions each), plus the quick check | T4 ×2 (one used) | 1.9 | Save & Run All, 20:12-22:07 UTC. The quick check also tried AWQ, which ran out of GPU memory, so the AWQ runs were skipped |
| 2026-10-31 | Update 6: AWQ retry, stopped in the quick check (it asked for GPTQModel's compiled AWQ module, which we do not build) | T4 ×2 (one used) | 0.2 | 15:50-16:00 UTC |
| 2026-11-01 | Update 6: AWQ for all five models; four finished, Qwen3-8B stopped in its first layer (most likely out of system memory) | T4 ×2 (one used) | 3.4 | Save & Run All, 19:59-23:21 UTC. Two earlier starts stopped within a minute (31 Oct 19:08, Hugging Face token not attached; 1 Nov 19:57) |
| 2026-11-02 | Update 6: Qwen3-8B AWQ with the FP16 copy; stopped in layer 3 (all values NaN) | T4 ×2 (one used) | 0.25 | Save & Run All, 13:57-14:12 UTC |
| 2026-11-02 | Update 6: two read-only probe runs into Qwen3-8B AWQ's first layers, to find the NaN | T4 ×2 (one used) | ~0.6 | Kaggle scripts, about 19 and 18 minutes |
| 2026-11-02 | Update 6: Qwen3-8B AWQ with the scale limits; out of GPU memory at layer 22 of 36 | T4 ×2 (one used) | 1.1 | Save & Run All, 16:44-17:53 UTC |
| 2026-11-02 | Update 6: Qwen3-8B AWQ with smaller chunks (quantize, then 1,390 questions) | T4 ×2 (one used) | 2.1 | Save & Run All, 18:10-20:15 UTC |
| 2026-11-02 | Update 9: constrained decoding, part A (Qwen3-1.7B, Llama-3.2-1B, Llama-3.2-3B): INT8 and GPTQ checkpoints made again, AWQ downloaded, 15 runs of 1,390 questions | T4 ×2 (one used) | 6.0 | Save & Run All, 2 Nov 20:12 to 3 Nov 02:09 UTC |
| 2026-11-03 | Update 9: constrained decoding, part B (Qwen3-4B, Qwen3-8B): INT8 and GPTQ checkpoints made again, AWQ downloaded, 10 runs of 1,390 questions | T4 ×2 (both for FP16 Qwen3-8B, one for the others) | 6.7 | Save & Run All, 06:47-13:30 UTC |
| 2026-11-06 | Update 12: schema-stress suite, part A (Qwen3-1.7B, Llama-3.2-1B, Llama-3.2-3B): INT8 made again, GPTQ and AWQ downloaded, quick check, 30 runs of 175 questions | T4 ×2 (one used) | 2.4 | Save & Run All, 14:10-16:35 UTC |
| 2026-11-07 | Update 12: schema-stress suite, part B (Qwen3-4B, Qwen3-8B): INT8 made again, GPTQ and AWQ downloaded, quick check, 20 runs of 175 questions | T4 ×2 (both for FP16 Qwen3-8B, one for the others) | 2.6 | Save & Run All, 17:06-19:43 UTC |
| 2026-11-16 | Update 13: 8-bit KV cache and latency, part A (Qwen3-1.7B, Llama-3.2-1B, Llama-3.2-3B): KV-cache check, 6 KV-cache runs (1,390 and 175 questions), latency for 18 configs; INT8 made again, GPTQ and AWQ downloaded | T4 ×2 (one used) | 2.1 | Save & Run All, 17:41-19:49 UTC |
| 2026-11-16 | Update 13: part B (Qwen3-4B, Qwen3-8B): KV-cache check, 4 KV-cache runs, latency for 12 configs | T4 ×2 (both for FP16 Qwen3-8B, one for the others) | 2.4 | Save & Run All, 20:21-22:45 UTC |
| 2026-11-21 | Update 13: Llama-3.2-3B FP16 and FP16 with the 8-bit KV cache timed again (latency only) | T4 ×2 (one used) | ≥0.2 | Save & Run All; the runs took 15:45-15:58 UTC, plus the installation before (not recorded) |
| 2026-12-04 | Run it yourself: Step 1 (check the results), twice | CPU only | 0 | No GPU quota used |
| 2026-12-04 | Run it yourself: Step 2 (quick GPU test: Qwen3-1.7B, 10 runs of 35 questions) | T4 ×2 (one used) | 0.33 | 1,181 s of GPU quota |
| 2026-12-04 | Run it yourself: test of the local notebooks, stopped after 2 minutes by an error in the test notebook | T4 ×2 | ~0.03 | Not a run of the study |
| 2026-12-09 | Run it yourself: test of the local notebooks, twice (before and after a fix in `reproduce/tools/compare_runs.py`) | T4 ×2 (one used) | 0.58 | 2,091 s of GPU quota for both |
