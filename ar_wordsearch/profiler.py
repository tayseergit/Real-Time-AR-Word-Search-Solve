import time
from collections import deque
from contextlib import contextmanager
from statistics import median


class Profiler:
    """Median FPS and per-stage time over the last `window` frames."""

    def __init__(self, window: int = 60):
        self.window = window
        self.stages = {}
        self.frames = deque(maxlen=window)
        self.last = None

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        yield
        times = self.stages.setdefault(name, deque(maxlen=self.window))
        times.append(time.perf_counter() - start)

    def tick(self):
        """Call once per frame."""
        now = time.perf_counter()
        if self.last is not None:
            self.frames.append(now - self.last)
        self.last = now

    def skip(self):
        """Ignore the current interval (after a pause)."""
        self.last = None

    def fps(self) -> float:
        return 1 / median(self.frames) if self.frames else 0.0

    def report(self) -> list[str]:
        lines = [f"FPS: {self.fps():.1f}"]
        for name, times in self.stages.items():
            lines.append(f"{name}: {median(times) * 1000:.1f} ms")
        return lines