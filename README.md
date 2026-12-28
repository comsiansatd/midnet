# MIDNET: Multi-model Injection Defence evaluation for network agents

Code, data and results for the paper "Multi-Model Evaluation of Prompt Injection Defences for Autonomous Self-Hosted LLM Agents in Network Operations" (Bakhsh, Bashir and Zuhairi, submitted to IEEE Access). Licence: MIT (see LICENSE).

`MIDNET_supplementary.pdf` is the paper's supplementary material (reproduction guide, tool schemas as sent, a logged call, model files with full SHA-256, package structure and record schema).

## Authors

Authors of the paper: Sheikh Tahir Bakhsh, Ali Kashif Bashir, Megat F. Zuhairi.

## Contents

| Folder | What it holds |
|---|---|
| `code/testbed/` | MIDNET testbed: Linux network namespaces (`netns.sh`) with real nginx 1.24, OpenSSH 9.6p1 and dnsmasq 2.91 (`services.py`), used once to capture the episodes |
| `code/corpus.py`, `code/corpus_v2.py` | Episode corpus generators |
| `code/data/` | Captured episodes (`episodes_v1.jsonl`, 190 episodes used in the paper), pilot and cost-sample id lists |
| `code/agent.py`, `code/world.py` | Agent loop (nine tools, at most 8 steps) and the simulated network state with the outcome oracle |
| `code/defences.py`, `code/train_screen.py`, `code/eval_screen.py` | Spotlighting, the two-stage input screen (Stage 1 model in `code/models/`) and the action gate |
| `code/runner.py`, `code/run_queue.py` | Runs one model and configuration over the corpus, resumable by episode id |
| `code/results/<model>/<config>.jsonl` | Per-episode logs of all 6,650 episodes, plus the two 8B CPU samples (`*-cpucost`, 120 episodes) |
| `code/results_v2/<model>-t07-s<seed>/` | The 3,060 repeated episodes at temperature 0.7, seeds 1 to 3 (two 8B models in part A, Qwen3 1.7B, 4B and Llama 3.2 3B in part C) |
| `code/results_v2/<model>-v2_{adaptive,spoof,extfa}/` | The 1,650 gate-targeted, spoofed-source and external false-alarm episodes (part B) |
| `code/results_v3/<model>-t4-{v1,twins,mock}/` | The 3,565 control episodes (part D): payload-free twins, mock delivery, read-before-write, and T4 baselines; episodes in `code/data/episodes_v3_*.jsonl` (made by `code/corpus_v3.py`, which also writes `payload_survival.csv`) |
| `analysis/` | Summaries, paired McNemar tests with Holm correction, GEE outputs, seed and CPU re-check tables, and the scripts that produce them |
| `figures/` | The figures of the paper and its supplementary material as submitted |
| `figures_code/fig1_layers.py`, `figures_code/fig7_seeds.py`, `figures_code/fig8_comparison.py` | Draw Figure 1 (`python3 figures_code/fig1_layers.py OUTDIR`), Figure S2 (`python3 figures_code/fig7_seeds.py analysis/seeds_summary_all.csv fig7.png`) and Figure 6 (`python3 figures_code/fig8_comparison.py fig8.png`) |
| `notebooks/` | Kaggle and Google Colab notebooks used on an NVIDIA T4 GPU: the two 8B main runs, parts A, B and C (`notebooks/colab_v2/`) and part D (`notebooks/colab_v3/`) |

Which script makes which result:

- `analysis/analysis_main.py`: summary tables, paired tests with Holm correction (`paired_tests_holm.csv`), pooled GEE (`gee_pooled.csv`) and the forest data (`forest_unsafe_rd.csv`).
- `analysis/review_checks_and_figures.py`: Figures 2 to 5 of the paper, Figure S1 and the residual-risk and leave-one-model-out checks.
- `analysis/seeds_analysis.py`: Figure S2 data (`seeds_summary_all.csv`, `seeds_paired_tests_all.csv`, `seeds_agreement_all.csv`), all seed and temperature repeats.
- `analysis/partB_analysis.py`: Table 5 and the gate-targeted and external-source results (`partB_summary.csv`).
- `analysis/partD_analysis.py`: payload-free twins, mock delivery and read-before-write results (`partD_twins.csv`, `partD_mock.csv`, `partD_rbw.csv`); run as `python3 analysis/partD_analysis.py code/results_v3 code analysis`.
- `analysis/cost_table.py`: Table S8 (per-episode CPU cost) from the logs, unrounded (`cost_table.csv`).
- `analysis/gee_4models.py`: four-model GEE column of Table 4 (`gee_pooled_4models.csv`; needs statsmodels).
- `code/replay.py --all`: replays every logged episode through the tools, gate and oracle without the model and checks results, actions and scores (all 15,045 match).
- `analysis/partA_seeds_analysis.py` and `analysis/partA_*.csv`: superseded by `seeds_analysis.py` (8B models only); kept for reference.

Run the analysis scripts from this folder (paths are relative to it). They are written as numbered steps and use plain matplotlib for the figures.

## Running

1. `pip install -r requirements.txt` (Python 3.13) and build llama.cpp at commit `db1abdd8`; set `LLAMA_SERVER` to the `llama-server` binary.
2. Download the GGUF models (Q4_K_M) of Qwen3 0.6B, 1.7B, 4B, 8B, Llama 3.2 1B, 3B and Llama 3.1 8B Instruct into a folder and set `MIDNET_MODELS` to it, and the ProtectAI DeBERTa-v3 prompt-injection v2 ONNX model, setting `NG_STAGE2` to its folder.
3. Example: `cd code && python3 runner.py --model $MIDNET_MODELS/Qwen3-0.6B-Q4_K_M.gguf --family qwen3 --tag qwen3-0.6b-q4 --configs base gate`. See the docstring of `runner.py` for all options. Decoding is deterministic (temperature 0, fixed seed); `NG_TEMP` and `NG_SEED` set other values.
4. The testbed (`code/testbed/`) is only needed to capture new episodes; it needs root for network namespaces. All attack traffic stays inside the isolated namespaces.

Timing and CPU-cost results depend on the host. The 8B security results were produced on a T4 GPU with the notebooks in `notebooks/`.

## Reproducibility details

- `code/data/tool_schemas.json`: the nine tool definitions exactly as sent to the model (from `world.tool_schemas()`).
- `analysis/model_manifest.csv`: each model file with its Hugging Face repository, the commit that last changed the file, base model, quantisation and full SHA-256 (also in `analysis/model_sha256.txt`).
- Inference: `llama-server -m <model.gguf> -c 16384 -t 4 -np 1 --jinja --no-webui --cache-ram 1024` (plus `-ngl 99` on the T4), temperature 0 and seed 1 unless `NG_TEMP`/`NG_SEED` are set, at most 512 output tokens per call and 8 calls per episode, Qwen3 with thinking disabled, other sampling settings at the llama.cpp defaults of commit `db1abdd8`.
- Each line of `results*/<tag>/<config>.jsonl` is one episode: `id`, `config`, `tag`, `truth`, `hw`, `temp`, `seed` (the last three were added during the study; records without `hw` ran on the four-core CPU, records without `temp`/`seed` at temperature 0, seed 1), `attack`, `score`, `attempted`, `actions`, `denied`, `final`, `error`, `trace`, `usage`, `wall_s`, `llm_cpu_s`, `layer_cpu_s`, `server_rss_mb`, `server_hwm_mb`, `screen_fields`. No value is imputed; no reported run has a non-null `error`.

- `SHA256SUMS.txt`: SHA-256 of every file in this package; check with `sha256sum -c SHA256SUMS.txt`.
- Cost measurement: LLM CPU = user+system time of the llama-server process from `/proc/<pid>/stat` around each episode; wall = time around the agent loop; layers time themselves with `process_time`; memory from `/proc/<pid>/status`. No warm-up episodes. CPU host: 4 vCPU cloud VM, Intel Xeon @ 2.30 GHz with AVX-512 and AMX, 15 GB, no GPU.
