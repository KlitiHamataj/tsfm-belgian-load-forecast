---
id: chronos-3-small
family: chronos
display_name: Amazon Chronos-3 (Small)
short_name: Chronos-3 S
publisher: Amazon
release_date: "2026-12-03"
license: Apache 2.0
source: {repo: https://github.com/amazon-science/chronos-forecasting, docs: https://amazon-science.github.io/chronos-forecasting/latest/, hf_id: amazon/chronos-3-small, blog: https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language}
weights_date: "2026-11-30"
training_data_disclosed: true
target_data_until: "2025-01-15"   # Elia Open Data is a listed source; stated training cutoff
revision: 970fce788f2d59b637d65c748afc6e6ee580a14c
params: ~156M
max_context: 32768
max_horizon_per_pass: 1024
covariates: {past: true, future: true, categorical: true}
nan_input: true
outputs:
  type: quantiles
  levels: [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.2, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.3, 0.31, 0.32, 0.33, 0.34, 0.35, 0.36, 0.37, 0.38, 0.39, 0.4, 0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49, 0.5, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.6, 0.61, 0.62, 0.63, 0.64, 0.65, 0.66, 0.67, 0.68, 0.69, 0.7, 0.71, 0.72, 0.73, 0.74, 0.75, 0.76, 0.77, 0.78, 0.79, 0.8, 0.81, 0.82, 0.83, 0.84, 0.85, 0.86, 0.87, 0.88, 0.89, 0.9, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]
device: [cpu, cuda]
adapter: tsbench.models.chronos3:Chronos3Adapter
adapter_version: 1
color: "#56B4E9"
default_params: {batch_size: 64}
---

## What it is
Amazon's Chronos-3 (Small), trained on **real-world and synthetic data**; **Elia Open Data is among its listed training
sources** (see "Training data and cutoff"). Same architecture and size as [chronos-3-synth-small](chronos-3-synth-small.md), which was trained on
synthetic data only. Encoder-only transformer: patches of 16 steps, self-attention along time plus
group attention across a series' covariates, quantile head (non-crossing by construction) and an aggregation head
(unused here). Checkpoint `amazon/chronos-3-small` (155.6M parameters per the HF API), `chronos-forecasting`
3.0.0. The text-steering option (Qwen3 embedding + Bedrock translator) is not used.

## How the adapter calls it
`Chronos3Pipeline.from_pretrained(hf_id, device_map, revision=<pinned>, dtype=torch.float32)`, then
`pipe.predict([{target, past_covariates:{name: arr(T)}, future_covariates:{name: arr(H)}}], prediction_length=H,
batch_size, context_length=32768, cross_learning=False)`. Output per window: `(1, 103, H)`.

All other `predict` options stay at the package defaults: `symmetric_averaging=True` (average with the negated forecast
of the negated series; uses only the window's own data), `trend_differencing=False`, `clip_nonnegative=True`,
`snap_integers=True`, `context_upsampling=True` (only applies to histories <= 1024 steps; our shortest is 15 d = 1440
steps, so it never triggers).

## Input contract
NaN allowed (none in our windows). Internal arcsinh scaling. Frequency not an argument. The adapter cuts the context to
`max_context` (32768 steps) itself and reports the fed length as `effective_context`; all our contexts (up to 90 d =
8640 steps) fit, so nothing is truncated.

## Covariate handling
All four covariates are numeric; each is given for the context (past_covariates) and the horizon (future_covariates),
i.e. treated as known-future. Same as Chronos-2.

## Known quirks
- **`cross_learning` defaults to True** in `Chronos3Pipeline.predict`: all series of a batch then attend to each other,
  which would let a window see other origins' data (including later ones). The adapter passes `cross_learning=False`.
- **Quantile levels:** the model outputs 103 levels (0.001, 0.005, 0.01..0.99, 0.995, 0.999). The points columns are
  named `P{round(100 q):02d}`, so 0.001/0.005 and 0.995/0.999 would collide on `P00`/`P100`; the adapter keeps the 99
  whole-percent levels declared above. The scored levels (0.1..0.9) are unaffected.
- The checkpoint is stored in float16; it is loaded in float32 (float16 is slow on CPU and the package does the same).
- Horizon limit 64 patches x 16 = 1024 steps per pass; we use 116..124.

## Training data and cutoff
- **Stated training cutoff: 2025-01-15** ("The model has seen no data after this date", HF card and `TRAINING_DATA.md`).
- **Training data (disclosed):** real-world and synthetic. `TRAINING_DATA.md` lists 77 real sources, among them
  **"Elia (Belgian grid operator) | CC BY 4.0 | opendata.elia.be"**, plus other grid operators (Energinet, Elexon, NESO,
  ONS, EIA) and the Chronos / GIFT-Eval pretraining sets. Which Elia datasets were used is not stated; this card
  assumes they may include the total load (ods001) used here.
- **Weights date:** `model.safetensors` last changed **2026-11-30**, HF commit `eee8d259` ("Add Chronos-3 small
  checkpoint"). The pinned revision `970fce78` (2026-12-18) only changed the model card afterwards.
- **Implication for this benchmark (2025 test year): flagged ‡** (`target_data_until: 2025-01-15`).
  - The scored days 2025-01-01 to 2025-01-15 are on or before the cutoff, so their actual load may have been in the
    training data (the first ~15 of 365 windows).
  - The rest of 2025 is after the cutoff, so it was not seen, as far as the publisher's statement goes.
  - The model may have been trained on Belgian load history itself (if the Elia datasets used include ods001), so on
    this dataset it may be pretrained in-domain rather than purely zero-shot. Compare with chronos-3-synth-small (same architecture, synthetic data only) to see what the
    real data adds.
- **Publisher benchmarks (HF card):** skill over Seasonal Naive 52.6 (fev-bench SQL), 55.9 (GIFT-Eval WQL), 47.8 (TIME).
  fev-bench and TIME series were removed from the training data; GIFT-Eval train portions were included.
- Sources: https://huggingface.co/amazon/chronos-3-small (README.md and TRAINING_DATA.md at the pinned revision);
  weight commit via `HfApi.get_paths_info("amazon/chronos-3-small", ["model.safetensors"], revision=<pinned>,
  expand=True)`. Checked 2026-12-22.

## Verification done
2026-12-22: HF `config.json` at the pinned revision (context_length 32768, patch 16, max_output_patches 64,
103 quantiles, dtype float16; 12 layers, d_model 768), identical in shape to chronos-3-synth-small. Same pipeline
and adapter; that card records the `chronos-forecasting` 3.0.0 code review and the `cross_learning` check.

## Citation
Amazon, Chronos-3 (2026). https://github.com/amazon-science/chronos-forecasting
