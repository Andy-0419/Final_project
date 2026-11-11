"""Sample summed RSS of the process tree, including native allocations."""
import threading
import time
import psutil


class Measure:
    def rss(self):
        total = self.process.memory_info().rss
        for child in self.process.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
        return total

    def __enter__(self):
        self.process = psutil.Process()
        self.baseline = self.peak = self.rss()
        self.stop = threading.Event()
        self.started = time.perf_counter()
        def sample():
            while not self.stop.wait(.05):
                self.peak = max(self.peak, self.rss())
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.seconds = time.perf_counter() - self.started
        self.peak = max(self.peak, self.rss())
        self.stop.set()
        self.thread.join()
        self.peak_mb = self.peak / 1024**2
        self.increment_mb = (self.peak - self.baseline) / 1024**2
