# Lagrangian benchmark

Run from the repository root using the existing E05 configuration and caches. Keep existing run directories intact. Use a compute allocation appropriate to your cluster.

```bash
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
python -u training/benchmark.py --method cnn --width 32 --output training/runs/b02_cnn
python -u training/benchmark.py --method lstm --width 64 --output training/runs/b03_lstm
python -u training/benchmark.py --method sequential --width 31 --output training/runs/e06_capacity_matched
python -u training/benchmark.py --method oceanix --width 8 --hidden 12 --checkpoint training/runs/e05_oceanix_cpu/best.pt --output training/runs/e05_common6d_eval
python -u training/benchmark.py --method oceanix --width 64 --hidden 48 --loss combined --output training/runs/oceanix_f64_h48_combined
```

For controlled channel sweeps vary width (8,16,32,64) at fixed hidden=12, then hidden (12,24,48,64) at fixed width=8. For loss ablations hold architecture fixed and vary --loss mse, separation, liu, combined. Combined uses MSE/scale² + weight*(ADE/scale + FDE/scale + unclipped Liu error); defaults scale=25 km and weight=0.25. Validation selection uses equal-system mean MSE. Stationary tracks are excluded from Liu averages. Report both normalized Liu error (lower better) and clipped skill (higher better). Confirm the paper's convention before comparison.

All methods use six input days and 24 target steps. Outputs include per-trajectory and system summary CSVs. Compare identical sample keys. Repeat promising configurations with independent seeds. E05 has 72,840 parameters; sequential width 31 has 71,583. The CNN/LSTM are proposed baselines, not exact paper reproductions.

RK4 adapter:
```bash
python training/evaluate_rk4.py --tracks training/rk4_test_tracks.csv --output training/runs/b01_rk4
```
CSV columns: system,path,step,x_km,y_km (steps 1–24). Tracks must be independently generated and aligned to the cache coordinates and initialization. This adapter does not run Ocean Parcels. Do not claim physical improvement over RK4 if RK4 itself supplies the target. Verify coordinate units, reference independence and forecast availability. Lagrangian time-scale metrics remain outstanding. Scripts have not been tested on the real HPC caches.

## E11 — 2025 publication-inspired reference

The supplied 2025 paper excerpt specifies a 3→64 convolution, LeakyReLU, ConvLSTM, 64→2 convolution and spatial Softmax. Its initial encoding is normalized negative Euclidean distance at the first time and ones thereafter. The published learning objective is 0.6 MSE + 0.4 Liu, Adam at 5e-4 for 750 epochs. Liu is therefore not a new contribution of this project.

[model_driftnet2025.py](model_driftnet2025.py) implements these channel counts with daily recurrence. The temporal interpretation is provisional: two maps per day are treated as midpoint/end, with intermediate PDFs interpolated to six-hour steps; the first interpolation uses the cached Gaussian. Kernel 3, wet masking, daily recurrence and interpolation are local design choices, not verified paper details. The cache uses local km coordinates centered on the exact release, so the benchmark now uses zero as the initial coordinate for Liu metrics rather than the Gaussian centroid. Re-evaluate earlier benchmark outputs before comparing.

[losses.py](losses.py) provides paper2025 (raw km² MSE) and paper2025_normalized (MSE divided by scale², default 25 km). Both use 0.6/0.4 weights and Euclidean separation as stated in the paper prose; coordinate scaling and the apparent squared-distance ambiguity in Eq. 10 require original-code verification.

```bash
python -u training/benchmark.py --config training/config_e11_driftnet2025.yaml --method paper2025 --width 64 --loss paper2025 --epochs 1 --output training/runs/e11_pilot
python -u training/benchmark.py --config training/config_e11_driftnet2025.yaml --method paper2025 --width 64 --loss paper2025 --output training/runs/e11_driftnet2025
python -u training/benchmark.py --config training/config_e11_driftnet2025.yaml --method paper2025 --width 64 --loss paper2025_normalized --output training/runs/e12_normalized
```

The benchmark still uses a six-day common window and validation MSE selection; it is not an exact reproduction of the published experiment. For controlled loss ablations use identical architecture, seed, learning rate and epoch budget. The 750-epoch configuration is not a recommendation to launch before pilot validation. No real-cache or runtime tests have yet been performed for E11.

### Full-publication audit update

Equation 5 includes a square root: E11 now uses negative Euclidean distance. Equation 10 also includes a square root, consistent with the existing Liu implementation. Use `--days 6` (default) or `--days 9` (requires all selected caches to support nine days). Use `--selection objective` for combined validation loss checkpoint selection; default remains MSE. Summary includes delta_R_u and delta_R_v using paired finite trajectories, uncentered energy-normalized autocorrelation at all available lags, then mean absolute difference of ensemble curves. This convention is provisional. The two-map interpolation and lightweight CNN/LSTM remain adaptations, not exact reproductions. Real-cache runtime validation is pending. Do not compare six-day and nine-day results directly.
