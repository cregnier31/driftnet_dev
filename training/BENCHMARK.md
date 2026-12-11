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
