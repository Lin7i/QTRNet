import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from qtrnet import QTRNet
from qtrnet.data import QTRDataset
from qtrnet.metrics import SegmentationMetrics

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "configs.json").read_text())


def build(dataset, variant):
    cfg = CONFIG["datasets"][dataset]
    kwargs = {"num_queries": cfg["num_queries"], "cbam": cfg["cbam"]}
    kwargs.update(CONFIG["variants"][variant])
    return QTRNet(**kwargs, variant=variant)


def load(dataset, variant, checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (state["dataset"], state["variant"]) != (dataset, variant):
        raise ValueError("Checkpoint dataset or variant differs from the requested configuration.")
    model = build(dataset, variant)
    model.load_state_dict(state["state_dict"], strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def evaluate(model, dataset, device, detection=False):
    model.eval()
    metric = SegmentationMetrics(detection=detection)
    for image, mask, _ in dataset:
        prob = model(image[None].to(device))[-1].sigmoid()[0].cpu()
        metric.update((prob > CONFIG["threshold"])[0].numpy(), mask[0].numpy())
    return metric.result()


def train(args, dataset):
    seed = CONFIG["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    model = build(args.dataset, args.variant).to(args.device)
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.xavier_normal_(layer.weight)
    opt = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    fit = DataLoader(dataset("fit"), batch_size=CONFIG["batch_size"], shuffle=True, drop_last=True)
    if not len(fit):
        raise ValueError("The fit partition must contain at least one complete batch.")
    val = dataset("val")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    best = -1.0
    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        for image, mask, _ in fit:
            image, mask = image.to(args.device), mask.to(args.device)
            opt.zero_grad()
            losses = []
            for logits in model(image):
                prob = logits.sigmoid()
                intersection = (prob * mask).sum()
                union = prob.sum() + mask.sum() - intersection
                losses.append(1 - (intersection + 1) / (union + 1))
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
            opt.step()
        if epoch % CONFIG["validation_interval"] == 0:
            score = evaluate(model, val, args.device)["IoU"]
            with (out / "validation.jsonl").open("a") as log:
                log.write(json.dumps({"epoch": epoch, "IoU": score}) + "\n")
            if score > best:
                best = score
                tmp = out / "best.tmp"
                torch.save(dict(state_dict=model.state_dict(), epoch=epoch, validation_iou=score,
                                dataset=args.dataset, variant=args.variant), tmp)
                tmp.replace(out / "best.pt")
    model = load(args.dataset, args.variant, out / "best.pt", args.device)
    result = evaluate(model, dataset("test"), args.device, detection=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description="QTRNet training and evaluation")
    parser.add_argument("command", choices=["train", "evaluate"])
    parser.add_argument("--dataset", choices=CONFIG["datasets"], required=True)
    parser.add_argument("--variant", choices=CONFIG["variants"], default="original")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.dataset == "NUDT-SIRST" and args.variant != "original":
        parser.error("The included ablation configurations are for NUAA-SIRST and IRSTD-1k.")
    if args.command == "train" and (args.output is None or args.checkpoint is not None):
        parser.error("train requires a new --output directory and starts from initialization")
    if args.command == "evaluate" and args.checkpoint is None:
        parser.error("evaluate requires --checkpoint pointing to a trained best.pt")
    torch.set_num_threads(2)
    split = ROOT / CONFIG["datasets"][args.dataset]["split"]

    def dataset(role):
        return QTRDataset(args.data_root, args.dataset, split, role)

    if args.command == "train":
        metrics = train(args, dataset)
    else:
        model = load(args.dataset, args.variant, args.checkpoint, args.device)
        metrics = evaluate(model, dataset("test"), args.device, detection=True)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
