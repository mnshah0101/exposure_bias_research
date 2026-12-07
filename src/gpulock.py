"""Cross-process lock serializing GPU memory *transitions* (vLLM startup profiling, model loading,
quantization) + wait-for-free-memory, so concurrent lanes never OOM or perturb another engine's
memory profiling."""
import fcntl
import time
from contextlib import contextmanager

import os
LOCK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".gpu_startup.lock")


def free_gb():
    import pynvml
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    m = pynvml.nvmlDeviceGetMemoryInfo(h)
    return m.free / 2**30, m.total / 2**30


@contextmanager
def gpu_startup_lock(need_gb=None, need_frac=None, timeout=6 * 3600):
    with open(LOCK, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            t0 = time.time()
            while True:
                free, total = free_gb()
                need = need_gb or (need_frac * total if need_frac else 0)
                if free >= need + 2 or time.time() - t0 > timeout:
                    break
                time.sleep(15)  # hold the lock while waiting: FIFO-ish fairness
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
