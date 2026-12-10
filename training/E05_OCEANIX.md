# E05 — CIA-Oceanix-style DriftNet architecture comparison

Source: https://github.com/CIA-Oceanix/DriftNet/blob/main/DriftNet%20notebook.ipynb
and https://github.com/CIA-Oceanix/DriftNet/blob/main/DriftNet.py
(Botvynko et al., ICASSP 2023, DOI 10.1109/ICASSP49357.2023.10094622).

## Scope

E04 is the existing simplified trajectory-decoding CNN–ConvLSTM and is **not modified**.
E05 is a **new adaptation**, not the unchanged upstream notebook, not checkpoint-compatible
with it or E03/E04, and not a reproduction of published paper performance.

The notebook uses a joint 2D spatial convolution, a ConvLSTM, spatial output maps,
spatial softmax and conversion of probability fields to positions. Its exposed cells
have inconsistent tensor sizes and hard-coded 9-day/48-pixel dimensions. E05 builds
an explicit, testable 9-day architecture for the existing 64-pixel cached inputs.

- Inputs: 6- or 9-day [u,v] fields + initial-position map + land mask +
  per-day observation/presence indicator.
- Missing days 7–9 for GLO36 are zero-padded and explicitly marked as absent.
- CNN over the full 9-day conditioning tensor, ConvLSTM over nine latent daily
  frames, and a CNN producing 36 six-hour spatial logits.
- Wet-mask spatial softmax yields a normalized 2D PDF for every step.
- Position is the PDF expectation on the existing local-kilometre grid.
- GLO36 uses the first 24 forecast steps; the three other systems use 36.
- For CPU cost, the default recurrent kernel is 3x3 with 12 hidden features,
  **not** the kernel/width used in the original notebook.
- Like E04, batches are homogeneous by system, sampling is balanced across
  systems and best checkpoint selection uses mean six-day validation MSE.
- E03 weights cannot initialize this different architecture. E05 trains from
  scratch; E03 checkpoint supplies normalization and zero-shot baseline only.
  Comparing E04 continuation to E05 from-scratch does **not** isolate architecture
  effects without a matched initialization/training-budget experiment.
- 2023 GLO36 versus 2024 other systems is a chronological evaluation limitation.

## Run on the HPC

```bash
git pull --ff-only origin feature/training-pipeline
conda activate driftnet
export CUDA_VISIBLE_DEVICES=""
python training/test_model_oceanix.py
python -u training/train_oceanix.py --smoke-test --config training/config_e05_oceanix_cpu.yaml
python -u training/train_oceanix.py --config training/config_e05_oceanix_cpu.yaml 2>&1 | tee training_e05_oceanix.log
```

The smoke test touches real cached training samples without creating the run
directory. The main run creates `training/runs/e05_oceanix_cpu`, containing
`history.csv`, `best.pt`, `last.pt`, `normalization.npz`,
`baseline_validation.json` (when E03 checkpoint exists), and final `metrics.json`.

```bash
tail -f training_e05_oceanix.log
python -u training/monitor_e04.py --run training/runs/e05_oceanix_cpu --interval 60
```

E05 results should be compared on the same held-out split and six-day RMSE,
with nine-day secondary evaluation restricted to GLO12, GLONET and GLOW.
