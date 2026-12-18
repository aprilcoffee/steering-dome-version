"""Seconds per 512 picture, plain against channels-last + torch.compile, for each line of out/mosaic/runs.txt."""
import gc
import statistics
import time

import torch

from mosaic import Model

for line in open("out/mosaic/runs.txt"):
    name, strength, steps = line.split()
    for fast in (False, True):
        try:
            m = Model(name, float(strength), int(steps), 0, fast=fast)
            x, times = torch.rand(12, 3, 512, 512, device="cuda"), []
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                for _ in range(5):
                    t = time.time()
                    m.read(x)
                    torch.cuda.synchronize()
                    times.append(time.time() - t)
            print(name, strength, steps, "fast" if fast else "plain", f"first {times[0]:.1f}s, then {statistics.median(times[2:]) / 12:.3f} s/picture,",
                  f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        except Exception as e:
            print(name, "fast" if fast else "plain", "FAILED", type(e).__name__, str(e)[:300], flush=True)
        m = None
        gc.collect()
        torch.cuda.empty_cache()
