---
id: ts-icl-v2
family: ts-icl
display_name: EDF TS-ICL v2
short_name: TS-ICL v2
publisher: EDF (EDF Lab)
release_date: "2026-12-08"
license: TS-ICL Non-Commercial License v1.0 (EDF SA; non-commercial research/evaluation only, weights and code)
source: {repo: https://github.com/EDF-Lab/ts-icl, docs: https://edf-lab.github.io/ts-icl/, hf_id: taharnbl/TS-ICL, paper: https://arxiv.org/abs/2606.05878, report: https://etiennelnr.github.io/assets/files/TS_ICL_v2_Technical_Report.pdf}
weights_date: "2026-12-08"
training_data_disclosed: false
revision: 9e2469fded6df5bc8a54164019c94be1288d8b55
params: 39M
max_context: 8192
max_horizon_per_pass: 720
covariates: {past: true, future: true, categorical: false}
nan_input: true
outputs:
  type: quantiles
  levels: [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.2, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.3, 0.31, 0.32, 0.33, 0.34, 0.35, 0.36, 0.37, 0.38, 0.39, 0.4, 0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49, 0.5, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.6, 0.61, 0.62, 0.63, 0.64, 0.65, 0.66, 0.67, 0.68, 0.69, 0.7, 0.71, 0.72, 0.73, 0.74, 0.75, 0.76, 0.77, 0.78, 0.79, 0.8, 0.81, 0.82, 0.83, 0.84, 0.85, 0.86, 0.87, 0.88, 0.89, 0.9, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]
device: [cpu]
adapter: tsbench.models.tsicl:TSICLAdapter
adapter_version: 1
color: "#E69F00"
default_params: {batch_size: 64, checkpoint: tsicl-v2.ckpt, inference: fast, tta: lite, env: envs/tsicl}
---

## License (read before using or redistributing)
**Non-commercial only.** TS-ICL weights and inference code are under the *TS-ICL Non-Commercial License v1.0*
(EDF SA, revised 2026-06-30; text: `LICENSE` in the HF repo and on GitHub). Allowed: testing, evaluation, research,
internal benchmarking (s.1c). Not allowed without a commercial licence from EDF: any commercial, revenue-generating or
production use of the model *or of its outputs* (s.2b, 2d, 4a), and hosting it as an API/SaaS, paid or free (s.3d).
The licence is personal and revocable on notice (s.2a, 7b). Unlike every other model in this benchmark it is not
open-source; this repository's MIT licence does not cover it.

This repository neither vendors `tsicl` code nor ships the checkpoint: the sidecar installs `tsicl` from PyPI and
downloads the pinned checkpoint from Hugging Face at run time, so nothing is Distributed in the licence's sense (s.1b).
Forecasts and scores produced here are research outputs; do not reuse them for commercial or production purposes.

## What it is
TS-ICL v2 (EDF Lab; technical report Dec 2026, v1 paper arXiv:2606.05878) is a continuous-time, timestamp-level
encoder-regressor: a channel-independent Perceiver encoder (32 latent tokens) represents each channel (target and each
covariate) and is queried at any time via Fourier/NeRF encodings; a 12-block in-context regressor alternates time
attention (time-aware RoPE) and variate attention over a (channel x timestamp) token table. A linear head gives 99
quantiles (0.01..0.99) for the whole horizon in one forward pass. 38.9M parameters per network (26.3M used on
univariate inputs, cross-variate attention skipped). The checkpoint holds a forecaster and an imputer; only the
forecaster is used here. Checkpoint `tsicl-v2.ckpt` (353.5 MB, LFS sha256 `937e4970...b3d0f`), package `tsicl` 0.3.0.

## How the adapter calls it
`tsicl` 0.3.0 requires `torch>=2.5.1,<2.10`; the main environment has a newer torch. The adapter
(`tsbench.models.tsicl:TSICLAdapter`) therefore starts an inference sidecar, `src/tsbench/models/tsicl_server.py`,
with the Python of the separate uv environment `envs/tsicl` (set up once with `uv sync --project envs/tsicl`), and
sends it numpy arrays over a pipe. The sidecar does
`hf_hub_download("taharnbl/TS-ICL", "tsicl-v2.ckpt", revision=<pinned>)`, checks the file loads with
`torch.load(weights_only=True)` (TSICL itself unpickles a local path with `weights_only=False`), then
`TSICL(model_path=..., allow_auto_download=False, inference="fast")` and
`model.forecast([{target, past_covariates:{name: arr(T)}, future_covariates:{name: arr(H)}}], prediction_length=H,
quantile_levels=<99 levels>, context_length=8192, batch_size=64, device="cpu", squeeze_output=False, tta="lite")`.
It sets the sidecar's torch threads to the main process's. Windows are grouped by horizon (DST days); each window is
forecast as if alone (`group_ragged=True` in the `fast` preset). The median is the 0.5 quantile (not the model's
default `point_estimator="mean"`, which is unused here).

Settings are the authors' defaults (also those of their fev-bench runs): `inference="fast"` (fp32 on CPU, token budget
= half the RAM, `group_ragged`, `nan_fill="duplicates"`), `tta="lite"` (sort quantiles; clip at 0 if the context has
no negative value; round if the context is integer-valued), `detrend_threshold` and `constant_std_to_one` as stored
in the checkpoint (0.5 and true). On our data: load is positive and non-integer, so `lite` only sorts the quantiles
(clipping cannot bind on a positive forecast unless a quantile goes negative). `sign_flip` (tta `all`) is not used.

## Input contract
NaN allowed in target and covariates (none in our windows). Per-window z-normalisation (after optional linear
detrending fitted on the context); covariates z-normalised over context + horizon. Frequency is not an argument and
timestamps are not passed: positions on a regular grid. The adapter cuts the context to `max_context` (8192 steps =
85.3 days) itself and reports the fed length as `effective_context`.

## Covariate handling
All four covariates are numeric; each is given for the context (`past_covariates`) and the horizon
(`future_covariates`), i.e. treated as known-future (same as Chronos-2). Categorical covariates are not supported by
the model (the authors' fev-bench code target-encodes them; we do not).

## Known quirks
- 90-day context (8640 steps) exceeds the model maximum: truncated to 8192 under `context_policy: truncate`.
- Horizon limit 720 steps per pass; we use 116..124, a single pass.
- Runs in a second Python process (`envs/tsicl`); if that environment is missing, load fails with a message saying
  how to create it. Library messages from the sidecar go to stderr (the worker log).
- CPU only in this adapter (the sidecar is called with `device="cpu"`).

## Training data and cutoff
- **Stated training-data cutoff: none.**
- **Weights date (hard upper bound on any training data):** `tsicl-v2.ckpt` added in HF commit `97a79afb`
  (2026-12-08, "add v2 ckpt, default from tsicl0.3.0"). The pinned revision `9e2469fd` (2026-12-08) only changed the
  README.
- **Training data (not disclosed by name):** technical report Sec. 3: "trained predominantly on synthetic data"
  (six univariate generative families with composition/augmentation, plus a causal DAG covariate generator), "complemented
  with curated public time series, strictly disjoint from the forecasting and imputation benchmarks used for
  evaluation". The real datasets are not listed. French regional energy data (FORCE, Allioux & Goude 2026) appears in
  the evaluation (App. B.4), not as training data.
- **Implication for this benchmark (2025 test year):** Elia load is public, so its inclusion in the unnamed real data
  cannot be excluded; given the mostly synthetic prior it is unlikely to matter much, but no claim of non-overlap can be
  made.
- Sources: https://huggingface.co/taharnbl/TS-ICL ; TS-ICL v2 technical report (Sec. 3, App. A, Tables 3-4);
  https://arxiv.org/abs/2606.05878 ; weights commit via
  `HfApi.get_paths_info("taharnbl/TS-ICL", ["tsicl-v2.ckpt"], revision=<pinned>, expand=True)`. Checked 2026-12-09.

## Verification done
2026-12-09: read `src/tsicl/pipeline.py` (`forecast`, `_predict_main`, `_predict_ragged_grouped`, `_rollout_f`,
`_predict_batch`), `utils/inference.py` (presets), `utils/tta.py`, and the authors' fev-bench runner
(`bench/fevbench/tsicl_main.py`, config) at GitHub commit `8deb23ca`; checkpoint config at the pinned revision:
`max_context_len` 8192, `max_target_len` 720, 99 quantiles, `detrend_threshold` 0.5, `constant_std_to_one` true. The
adapter asserts the context, horizon and quantile grid against the card at load.

## Citation
Le Naour, Nabil, Petralia. TS-ICL: A Flexible Time-Indexed Foundation Model for Time Series via In-Context Learning.
arXiv:2606.05878 (2026); TS-ICL v2 technical report (EDF Lab, 2026). https://github.com/EDF-Lab/ts-icl
