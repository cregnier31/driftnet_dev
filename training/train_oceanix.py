"""E05: train a CIA-Oceanix-style PDF/ConvLSTM model on four cached systems.

This is a new architecture trained from scratch. E03 weights are used only for
an optional baseline comparison, never loaded into the Oceanix-style model.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, RandomSampler
import yaml
from model_oceanix import OceanixDriftNet
from model import DriftNet
from train import Samples


def main(cfg, smoke_test=False):
    t = cfg["training"]
    torch.manual_seed(t["seed"])
    np.random.seed(t["seed"])
    rng = np.random.default_rng(t["seed"])
    torch.set_num_threads(int(t.get("threads", 4)))
    base = Path(t["baseline_pretrained"])
    with np.load(base / "normalization.npz") as f:
        mean, std = f["mean"], f["std"]
    systems = list(cfg["caches"])
    frames = []
    for system, cache in cfg["caches"].items():
        df = pd.read_csv(Path(cache) / "index.csv")
        if set(df.split) != {"train", "val", "test"}:
            raise ValueError(f"Missing split in {system}")
        df["system"] = system
        frames.append(df)
    index = pd.concat(frames, ignore_index=True)
    if (index.groupby("cycle").split.nunique() > 1).any():
        raise ValueError("Inconsistent forecast-cycle partitions")
    datasets = {(s, split): Samples(index[(index.system == s) & (index.split == split)], mean, std)
                for s in systems for split in ("train", "val", "test")}
    model = OceanixDriftNet(
        features=int(t.get("features", 8)),
        recurrent_hidden=int(t.get("recurrent_hidden", 12)),
        recurrent_kernel=int(t.get("recurrent_kernel", 3)),
    ).cpu()

    if smoke_test:
        model.train()
        for s in systems:
            b = next(iter(DataLoader(datasets[s, "train"], batch_size=1)))
            pred, pdf = model(b["uv"], b["initial"], b["mask"], b["grid"], return_pdf=True)
            assert pred.shape == b["target"].shape
            assert torch.isfinite(pred).all() and torch.isfinite(pdf).all()
            assert torch.allclose(pdf.sum(dim=(2, 3)), torch.ones_like(pdf[:, :, 0, 0]), atol=1e-4)
            loss = (pred - b["target"]).square().sum(-1).mean()
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            model.zero_grad(set_to_none=True)
            print(f"PASS {s}: {b['uv'].shape[1]} input days, {pred.shape[1]} steps, PDF mass 1", flush=True)
        return

    out = Path(t["output"])
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    index.to_csv(out / "index.csv", index=False)
    np.savez(out / "normalization.npz", mean=mean, std=std)
    optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"], betas=(0.5, 0.999))

    @torch.no_grad()
    def evaluate(net, split):
        net.eval()
        results = {}
        for s in systems:
            squared, distances, n = None, None, 0
            for b in DataLoader(datasets[s, split], batch_size=t["batch_size"]):
                if isinstance(net, DriftNet):
                    net.steps = 4 * b["uv"].shape[1]
                pred = net(b["uv"], b["initial"], b["mask"], b["grid"])
                diff = pred - b["target"]
                sq = diff.square().sum(-1).sum(0).numpy()
                ds = diff.norm(dim=-1).sum(0).numpy()
                squared = sq if squared is None else squared + sq
                distances = ds if distances is None else distances + ds
                n += len(diff)
            squared, distances = squared / n, distances / n
            results[s] = {
                "n": n,
                "rmse_km": float(np.sqrt(squared.mean())),
                "rmse_6d_km": float(np.sqrt(squared[:24].mean())),
                "day6_km": float(distances[23]),
                "mean_separation_km": distances.tolist(),
            }
            if len(distances) == 36:
                results[s]["day9_km"] = float(distances[35])
        return results

    def score(metrics):
        return float(np.mean([m["rmse_6d_km"] ** 2 for m in metrics.values()]))

    def save(name, value):
        (out / name).write_text(json.dumps(value, indent=2))

    if (base / "best.pt").exists():
        baseline = DriftNet(hidden=int(t.get("baseline_hidden", 8)), steps=36)
        baseline.load_state_dict(torch.load(base / "best.pt", map_location="cpu", weights_only=True))
        save("baseline_validation.json", evaluate(baseline, "val"))
        save("baseline_test.json", evaluate(baseline, "test"))
        print("Saved E03 zero-shot validation baseline (not used as initialization)", flush=True)
        del baseline
    else:
        print("E03 checkpoint not found: no baseline_validation.json", flush=True)

    best = float("inf")
    history = []
    default_batches = int(np.ceil(sum(len(datasets[s, "train"]) for s in systems)
                                  / (len(systems) * t["batch_size"])))
    batches = int(t.get("batches_per_system") or default_batches)
    for epoch in range(1, int(t["epochs"]) + 1):
        model.train()
        loaders = {s: iter(DataLoader(datasets[s, "train"], batch_size=t["batch_size"],
                        sampler=RandomSampler(datasets[s, "train"], replacement=True,
                                              num_samples=batches * t["batch_size"]))) for s in systems}
        order = np.repeat(systems, batches)
        rng.shuffle(order)
        sum_loss = 0.0
        for s in order:
            b = next(loaders[s])
            pred = model(b["uv"], b["initial"], b["mask"], b["grid"])
            loss = (pred - b["target"]).square().sum(-1).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss for {s}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            sum_loss += float(loss.item())
        val = evaluate(model, "val")
        value = score(val)
        row = dict(epoch=epoch, train_mse_km2=sum_loss / len(order), val_mse_km2=value)
        row.update({f"val_{s}_rmse_6d_km": v["rmse_6d_km"] for s, v in val.items()})
        history.append(row)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        torch.save(model.state_dict(), out / "last.pt")
        if value < best:
            best = value
            torch.save(model.state_dict(), out / "best.pt")
        print(row, flush=True)

    model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True))
    save("metrics.json", evaluate(model, "test"))
    print(f"Done. Best six-day validation MSE: {best:.3f} km²", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="training/config_e05_oceanix_cpu.yaml")
    parser.add_argument("--smoke-test", action="store_true", help="Test real cached samples without creating a run")
    args = parser.parse_args()
    with open(args.config) as file:
        main(yaml.safe_load(file), smoke_test=args.smoke_test)
