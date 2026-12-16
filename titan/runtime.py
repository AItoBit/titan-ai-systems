"""A coalescing tensor arena and static-shape CUDA Graph replay."""


class Arena:
    def __init__(self, nbytes, device="cpu", alignment=256):
        import torch

        if alignment <= 0 or nbytes < 1 or nbytes % alignment:
            raise ValueError("size must be a positive alignment multiple")
        self.base = torch.empty(
            nbytes + alignment - 1, device=device, dtype=torch.uint8
        )
        offset = (-self.base.data_ptr()) % alignment
        self.storage = self.base[offset : offset + nbytes]
        self.free = [(0, nbytes)]
        self.live = {}
        self.serial = 0
        self.alignment = alignment

    def allocate(self, nbytes):
        if nbytes < 1:
            raise ValueError("empty allocation")
        size = ((nbytes + self.alignment - 1) // self.alignment) * self.alignment
        if not any(n >= size for _, n in self.free):
            raise MemoryError("arena exhausted")
        n, start = min((n, s) for s, n in self.free if n >= size)
        self.free.remove((start, n))
        if n > size:
            self.free.append((start + size, n - size))
        self.serial += 1
        self.live[self.serial] = (start, size)
        return self.serial, self.storage[start : start + nbytes]

    def release(self, handle):
        self.free.append(self.live.pop(handle))
        merged = []
        for start, n in sorted(self.free):
            if merged and sum(merged[-1]) == start:
                s, m = merged.pop()
                merged.append((s, m + n))
            else:
                merged.append((start, n))
        self.free = merged


class Replay:
    """Single-stream inference only. Callers receive a copy of the captured output."""

    def __init__(self, fn, x):
        import torch

        if not x.is_cuda:
            raise ValueError("CUDA input required")
        self.x = x.clone()
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(self.x)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.y = fn(self.x)

    def __call__(self, x):
        if (x.shape, x.dtype, x.device) != (self.x.shape, self.x.dtype, self.x.device):
            raise ValueError("graph signature changed")
        self.x.copy_(x)
        self.graph.replay()
        return self.y.clone()
