import argparse
import json
from statistics import median

import torch

from run import CONFIG, load


def main():
    parser = argparse.ArgumentParser(description="Measure QTRNet single-image GPU inference")
    parser.add_argument("--dataset", choices=CONFIG["datasets"], default="NUAA-SIRST")
    parser.add_argument("--variant", choices=CONFIG["variants"], default="original")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    model = load(args.dataset, args.variant, args.checkpoint, "cuda")
    image = torch.zeros(1, 3, 256, 256, device="cuda")
    samples = []
    with torch.inference_mode():
        for _ in range(8):
            model(image)[-1].sigmoid()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(30):
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            model(image)[-1].sigmoid()
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop))
        peak = torch.cuda.max_memory_allocated()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as prof:
            model(image)[-1].sigmoid()
    print(json.dumps(dict(device=torch.cuda.get_device_name(), dtype="float32", input=list(image.shape),
                          parameters=sum(p.numel() for p in model.parameters()),
                          flops_counted=sum(e.flops for e in prof.key_averages()),
                          peak_allocated_bytes=peak, warmup=8, latency_median_ms=median(samples),
                          latency_trials_ms=samples), indent=2))


if __name__ == "__main__":
    main()
