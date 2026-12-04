# GLO12 training pilot

Run from repository root. This is a DriftNet-inspired baseline, not a paper reproduction.

```bash
pip install -r training/requirements.txt
python training/prepare.py --discover
```

Discovery lists candidate Zarr paths, not verified initialization dates. Inspect metadata and create training/cycles.csv with columns cycle (ISO timestamp),store (full S3 URI or local Zarr path). Use actual forecast initialization timestamps, not inferred valid dates. One store must contain both uo and vo. The live archive layout has not been tested.

Export existing Parcels outputs to training/trajectories.parquet with columns cycle,particle_id,time,lon,lat,scheme. Each row is a six-hourly position including t0; timestamps must be UTC-naive and particle_id must identify the original drifter consistently across cycles. Use the actual integration scheme; default is AdvectionRK4. Do not label K_smag trajectories as RK4. Native trajectory export requires adaptation to your file schema.

```bash
python training/prepare.py
python training/train.py
```

Default: North Atlantic, 15 m nearest depth within 5 m, nine daily input timestamps, 36 six-hour predictions, 128-pixel patch. Verify forecast time semantics (daily averages vs snapshots), depth and units against the Parcels configuration. The reader deliberately rejects missing depth or unknown units. No periodic boundary handling; no global or ensemble support yet.

Preparation caches local patches, rejects incomplete trajectories and domain exits, records rejection reasons, splits by chronological cycle with one buffer cycle between splits, and removes particle IDs spanning splits. This assumes weekly cycles; verify actual dates and nonoverlapping valid windows before training. Normalization uses wet training pixels only. Wet mask inferred from finite currents; verify land fill values. Test metrics use local planar distances, not geodesic distance or Liu score. No real-observation evaluation yet. Cache directory should be dedicated to one configuration.

Start with a small subset covering enough cycles for all splits, then expand. No live S3 or real trajectory test has been performed.
