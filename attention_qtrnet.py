import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation
import torch

from qtrnet.data import QTRDataset
from run import CONFIG, ROOT, load


def analyze(args):
    dataset = "NUAA-SIRST"
    split = ROOT / CONFIG["datasets"][dataset]["split"]
    test = QTRDataset(args.data_root, dataset, split, "test")
    assert len(test) == 86
    models = {
        "original": load(dataset, "original", args.qtr_checkpoint, args.device),
        "feature_query": load(dataset, "feature_query", args.feature_checkpoint, args.device),
    }
    weights = {}
    for variant, model in models.items():
        layer = model.conv1.lqsa.cross_attn_extract
        layer.register_forward_pre_hook(
            lambda m, a, k: (a, {**k, "need_weights": True, "average_attn_weights": False}),
            with_kwargs=True,
        )
        layer.register_forward_hook(lambda m, a, o, v=variant: weights.update({v: o[1][0].cpu()}))
    records, pictures = [], []
    with torch.inference_mode():
        for img, mask, ident in test:
            g = mask[0].numpy().astype(bool)
            if not g.any():
                raise ValueError(f"No foreground in {ident}")
            gray = img[0].numpy()
            ring = binary_dilation(g, iterations=12) & ~g
            clutter = float(gray[ring].std())
            contrast = float(abs(gray[g].mean() - gray[ring].mean()) / (clutter + 1e-6))
            row, maps = dict(id=ident, contrast=contrast, clutter=clutter), []
            for variant, model in models.items():
                model(img[None].to(args.device))
                attention = weights[variant].reshape(-1, *g.shape).numpy()
                mass = float(attention[:, g].sum(axis=1).mean())
                row[variant] = dict(target_mass=mass, background_mass=1-mass,
                                    enrichment=mass / float(g.mean()))
                maps.append(attention.mean(axis=0))
            records.append(row)
            pictures.append((gray, g, *maps))
    cut_c = float(np.median([r["contrast"] for r in records]))
    cut_b = float(np.median([r["clutter"] for r in records]))
    groups, examples = {}, []
    for weak in (True, False):
        for cluttered in (True, False):
            indices = [i for i, r in enumerate(records)
                       if (r["contrast"] <= cut_c) == weak and (r["clutter"] >= cut_b) == cluttered]
            if not indices:
                continue
            title = f"weak={weak}, cluttered={cluttered}"
            groups[title] = dict(n=len(indices))
            for variant in models:
                groups[title][variant] = {key: float(np.mean([records[i][variant][key] for i in indices]))
                                          for key in ("target_mass", "background_mass", "enrichment")}
            examples.append((indices[0], title))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "attention.json").write_text(json.dumps(dict(groups=groups, samples=records), indent=2))
    fig, axes = plt.subplots(len(examples), 4, figsize=(8, 2.3*len(examples)), squeeze=False)
    for axs, (i, group) in zip(axes, examples):
        values = pictures[i]
        vmax = max(v.max() for v in values[2:])
        for j, (ax, value, title) in enumerate(zip(axs, values, ("IR", "GT", "QTRNet", "Feature queries"))):
            if j < 2:
                ax.imshow(value, cmap="gray")
            else:
                ax.imshow(value, cmap="magma", vmin=0, vmax=vmax)
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
        axs[0].set_ylabel(f'{records[i]["id"]}\n{group}')
    fig.tight_layout()
    fig.savefig(args.output / "attention_comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare QTRNet query attention on NUAA-SIRST")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qtr-checkpoint", type=Path, required=True)
    parser.add_argument("--feature-checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    analyze(parser.parse_args())
