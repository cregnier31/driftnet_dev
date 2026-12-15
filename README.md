# DriftNet
A novel fully-convolutional architecture inspired from the Eulerian Fokker-Planck representation of Lagrangian dynamics at sea surface.


## Development project: multisystem Lagrangian drift prediction

This development branch extends the original research code with a CPU-configurable PyTorch training pipeline for GLO12, GLONET, GLOW and GLO36. The aim is to quantify the effects of architecture, latent channel capacity and Lagrangian-aware objectives on trajectory reconstruction, and eventually compare with independent numerical advection and observations. These implementations are inspired by the published method, not exact reproductions.

### Scientific references

- Botvynko et al. (2023), ICASSP, DOI [10.1109/ICASSP49357.2023.10094622](https://doi.org/10.1109/ICASSP49357.2023.10094622).
- Botvynko et al. (2024), *Deep Learning for Lagrangian Drift Simulation on Sea Surface*, Climate Informatics, [HAL-04569396](https://hal.science/hal-04569396v1). The benchmark motivates comparisons with numerical advection, CNN and LSTM, using final separation, Liu index and Lagrangian time scales. SSH conditioning is a future extension here.

### Model implementations

| Method | Source / class | Architecture |
| --- | --- | --- |
| Original research model | [DriftNet.py](DriftNet.py), DriftNetDATARMOR | Original research architecture |
| Sequential DriftNet (E03/E04 family) | [training/model.py](training/model.py), DriftNet | Shared daily CNN, ConvLSTM, four PDF logits per day |
| Oceanix E05 | [training/model_oceanix.py](training/model_oceanix.py), OceanixDriftNet | Joint CNN encoding, daily-indexed ConvLSTM, joint PDF decoder |
| CNN (B02) | [training/benchmark.py](training/benchmark.py), CNN | Joint spatial convolutions, no recurrence, spatial PDF output |
| LSTM (B03) | [training/benchmark.py](training/benchmark.py), LSTM | 4×4 spatial pooling, conventional LSTM, linear coordinate output |
| E06 | training/model.py, DriftNet(hidden=31) | Capacity-matched sequential model |
| RK4 (B01) | [training/evaluate_rk4.py](training/evaluate_rk4.py) | Adapter for independently generated numerical tracks, not an advection solver |

The PDF models normalize logits over wet cells and compute the expected position as the sum of grid coordinates weighted by spatial probability. This is Fokker–Planck-inspired, not an explicit PDE solver. Coordinate-only supervision does not establish probability calibration.

E05 accepts six or nine daily fields with two velocity components, initial position map, wet mask and presence flag. It pads to nine days, encodes 45 channels into 9F features, runs a ConvLSTM of width H, and decodes 9H channels into up to 36 six-hourly probability maps. Both encoder and decoder mix the full input window; earlier predictions can depend on later velocity fields. Operational forecasts must use fields available at initialization. The sequential model instead processes each day in order.

### Data and evaluation protocol

- [training/source.py](training/source.py): ocean field extraction and local spatial grid.
- [training/prepare.py](training/prepare.py): cached patches and targets.
- [training/train.py](training/train.py): Samples dataset and velocity normalization.
- [training/train_oceanix.py](training/train_oceanix.py): original E05 training.
- [training/config_e05_oceanix_cpu.yaml](training/config_e05_oceanix_cpu.yaml): cache paths and training settings.
- [training/benchmark.py](training/benchmark.py): balanced multisystem training and common six-day evaluation.

The benchmark truncates inputs to six days and targets to 24 six-hourly positions, reuses E03 normalization, checks forecast-cycle split consistency, balances training batches across systems and selects checkpoints by equal-system mean validation MSE. All methods must be compared on identical (system, path) test keys. Verify normalization provenance, reference independence, coordinate units, time alignment and overlapping trajectory splits before scientific claims.

### Experimental roadmap

| Experiment | Purpose | Configuration |
| --- | --- | --- |
| E03 / E04 | Existing reference experiments | Sequential DriftNet |
| E05 | Joint spatiotemporal encoding | F=8, H=12; 72,840 parameters |
| B02 / B03 | CNN / LSTM comparison | width 32 / 64 |
| E06 | Control for capacity | sequential hidden=31; 71,583 parameters |
| E07 | Encoder sensitivity | F=8,16,32,64; H=12 |
| E08 | Recurrent sensitivity | F=8; H=12,24,48,64 |
| E09 | Larger joint architecture | F=64, H=64 (proposed) |
| E10 | Loss ablation | fixed architecture; MSE, separation, Liu, combined |
| B01 | Physical reference | aligned independent RK4/Ocean Parcels tracks |
| Future | Additional physical conditioning | SSH; not implemented |

F and H are latent feature widths, not physical input channels. For kernel size 3, E05 parameter count is 3645F + 36(F+H)H + 4H + 2916H. The sequential model has 72h² + 77h + 4 parameters. Compare capacity, runtime and accuracy separately. Repeat promising configurations across seeds and select hyperparameters on validation data.

### Lagrangian-aware losses and metrics

Let d(t) be the Euclidean separation between predicted and reference positions in local kilometers, and l(t) the cumulative reference path length from the initial position. The benchmark implements:

| CLI loss | Objective |
| --- | --- |
| mse | mean(d²) / D0² |
| separation | mean(d) / D0 |
| liu | mean of per-track s = sum(d) / sum(l), over valid tracks |
| combined | MSE/D0² + w × (ADE/D0 + FDE/D0 + Liu error) |

D0 defaults to 25 km and w to 0.25. These are experimental defaults, not tuned values. FDE is final separation and ADE is mean separation. The unclipped Liu error is minimized; the reported clipped skill is max(0, 1-s), higher is better. Stationary tracks with denominator <= 1e-6 are excluded from Liu averages; a Liu-only batch with no valid tracks has zero loss. Confirm the paper's Liu convention before comparing published scores. Lagrangian time-scale error is not yet implemented.

Outputs include per-track FDE, ADE, MSE, Liu error and skill, stepwise separation, system-level RMSE and summary CSVs. Future analysis should include paired uncertainty intervals grouped by trajectory or cycle and inference timing.

### Running experiments

From the repository root, in the existing PyTorch environment (numpy, pandas, PyYAML and torch), with prepared caches and E03 normalization available:

```bash
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
python -u training/benchmark.py --method cnn --width 32 --output training/runs/b02_cnn
python -u training/benchmark.py --method lstm --width 64 --output training/runs/b03_lstm
python -u training/benchmark.py --method sequential --width 31 --output training/runs/e06_capacity_matched
python -u training/benchmark.py --method oceanix --width 8 --hidden 12 --checkpoint training/runs/e05_oceanix_cpu/best.pt --output training/runs/e05_common6d_eval
python -u training/benchmark.py --method oceanix --width 64 --hidden 48 --loss combined --weight 0.25 --scale 25 --output training/runs/oceanix_f64_h48_combined
```

Use a suitable HPC compute allocation. Each output directory must be new. See [training/BENCHMARK.md](training/BENCHMARK.md) for additional protocol details and RK4 CSV format. Use --seed for repeat runs, --config to select a configuration and --help for CLI options.

### Status and limitations

The benchmark scripts are published for review and have not been validated on the actual HPC caches. CNN/LSTM are proposed baselines, not exact published implementations. Ocean Parcels trajectory generation, alignment of independent physical references, Lagrangian time-scale metrics and SSH conditioning remain outstanding. If numerical RK4 trajectories are themselves the targets, the experiment measures numerical emulation rather than physical improvement over RK4. No new benchmark performance is claimed before common-test evaluation. Existing E05 runs and checkpoints are unchanged.


## E11 — 2025 publication-inspired reference

The supplied 2025 paper excerpt specifies a 3→64 convolution, LeakyReLU, ConvLSTM, 64→2 convolution and spatial Softmax. Its initial encoding is normalized negative Euclidean distance at the first time and ones thereafter. The published learning objective is 0.6 MSE + 0.4 Liu, Adam at 5e-4 for 750 epochs. Liu is therefore not a new contribution of this project.

[model_driftnet2025.py](training/model_driftnet2025.py) implements these channel counts with daily recurrence. The temporal interpretation is provisional: two maps per day are treated as midpoint/end, with intermediate PDFs interpolated to six-hour steps; the first interpolation uses the cached Gaussian. Kernel 3, wet masking, daily recurrence and interpolation are local design choices, not verified paper details. The cache uses local km coordinates centered on the exact release, so the benchmark now uses zero as the initial coordinate for Liu metrics rather than the Gaussian centroid. Re-evaluate earlier benchmark outputs before comparing.

[losses.py](training/losses.py) provides paper2025 (raw km² MSE) and paper2025_normalized (MSE divided by scale², default 25 km). Both use 0.6/0.4 weights and Euclidean separation as stated in the paper prose; coordinate scaling and the apparent squared-distance ambiguity in Eq. 10 require original-code verification.

```bash
python -u training/benchmark.py --config training/config_e11_driftnet2025.yaml --method paper2025 --width 64 --loss paper2025 --epochs 1 --output training/runs/e11_pilot
python -u training/benchmark.py --config training/config_e11_driftnet2025.yaml --method paper2025 --width 64 --loss paper2025 --output training/runs/e11_driftnet2025
python -u training/benchmark.py --config training/config_e11_driftnet2025.yaml --method paper2025 --width 64 --loss paper2025_normalized --output training/runs/e12_normalized
```

The benchmark still uses a six-day common window and validation MSE selection; it is not an exact reproduction of the published experiment. For controlled loss ablations use identical architecture, seed, learning rate and epoch budget. The 750-epoch configuration is not a recommendation to launch before pilot validation. No real-cache or runtime tests have yet been performed for E11.

## Original attribution and license

Please, cite the author : Botvynko et al., 2023
DOI:10.1109/ICASSP49357.2023.10094622

Copyright IMT Atlantique/OceaniX, contributor(s) : D.Botvynko , C. Granero-Belinchon, A.Benzinou, S. van Gennip, R. Fablet 

This software is governed by the CeCILL-C license under French law and abiding by the rules of distribution of free software. You can use, modify and/ or redistribute the software under the terms of the CeCILL-C license as circulated by CEA, CNRS and INRIA at the following URL "http://www.cecill.info". As a counterpart to the access to the source code and rights to copy, modify and redistribute granted by the license, users are provided only with a limited warranty and the software's author, the holder of the economic rights, and the successive licensors have only limited liability. In this respect, the user's attention is drawn to the risks associated with loading, using, modifying and/or developing or reproducing the software by the user in light of its specific status of free software, that may mean that it is complicated to manipulate, and that also therefore means that it is reserved for developers and experienced professionals having in-depth computer knowledge. Users are therefore encouraged to load and test the software's suitability as regards their requirements in conditions enabling the security of their systems and/or data to be ensured and, more generally, to use and operate it in the same conditions as regards security. The fact that you are presently reading this means that you have had knowledge of the CeCILL-C license and that you accept its terms.

### Full-publication audit update

Equation 5 includes a square root: E11 now uses negative Euclidean distance. Equation 10 also includes a square root, consistent with the existing Liu implementation. Use `--days 6` (default) or `--days 9` (requires all selected caches to support nine days). Use `--selection objective` for combined validation loss checkpoint selection; default remains MSE. Summary includes delta_R_u and delta_R_v using paired finite trajectories, uncentered energy-normalized autocorrelation at all available lags, then mean absolute difference of ensemble curves. This convention is provisional. The two-map interpolation and lightweight CNN/LSTM remain adaptations, not exact reproductions. Real-cache runtime validation is pending. Do not compare six-day and nine-day results directly.
