"""A fixed-size block pool. Only full pages may be shared or retained."""

from collections import OrderedDict, deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Sequence:
    blocks: list = field(default_factory=list)
    tokens: list = field(default_factory=list)


class KVPool:
    def __init__(self, layers, heads, width, pages=128, page_size=16, prefix_limit=8):
        if min(layers, heads, width, pages, page_size) < 1 or prefix_limit < 0:
            raise ValueError("invalid cache dimensions")
        self.page_size = page_size
        self.storage = np.empty((pages, layers, 2, page_size, heads, width), dtype="f")
        self.refs = [0] * pages
        self.free = deque(range(pages))
        self.prefixes = OrderedDict()
        self.prefix_limit = prefix_limit
        self.hits = 0

    def _release(self, blocks):
        for b in blocks:
            if self.refs[b] <= 0:
                raise RuntimeError("unbalanced page release")
            self.refs[b] -= 1
            if not self.refs[b]:
                self.free.append(b)

    def close(self, seq):
        self._release(seq.blocks)
        seq.blocks.clear()
        seq.tokens.clear()

    def clear_prefixes(self):
        while self.prefixes:
            self._release(self.prefixes.popitem(last=False)[1])

    def attach(self, tokens):
        # Always recompute at least the last prompt token to obtain its logits.
        for n in range(
            (len(tokens) - 1) // self.page_size * self.page_size, 0, -self.page_size
        ):
            key = tuple(tokens[:n])
            if key in self.prefixes:
                self.prefixes.move_to_end(key)
                blocks = self.prefixes[key]
                for b in blocks:
                    self.refs[b] += 1
                self.hits += n
                return Sequence(list(blocks), list(key))
        return Sequence()

    def reserve(self, seq):
        off = len(seq.tokens) % self.page_size
        if off == 0:
            while not self.free and self.prefixes:
                self._release(self.prefixes.popitem(last=False)[1])
            if not self.free:
                raise MemoryError("no KV pages available")
            b = self.free.popleft()
            self.refs[b] = 1
            seq.blocks.append(b)
        return self.storage[seq.blocks[-1], :, :, off]

    def commit(self, seq, token):
        seq.tokens.append(token)
        if self.prefix_limit and len(seq.tokens) % self.page_size == 0:
            key = tuple(seq.tokens)
            if key in self.prefixes:
                self.prefixes.move_to_end(key)
                return
            self.prefixes[key] = tuple(seq.blocks)
            for b in seq.blocks:
                self.refs[b] += 1
            if len(self.prefixes) > self.prefix_limit:
                self._release(self.prefixes.popitem(last=False)[1])

    def tiles(self, seq, layer, n):
        for b in seq.blocks:
            if n <= 0:
                break
            yield tuple(self.storage[b, layer, :, : min(self.page_size, n)])
            n -= self.page_size

    def snapshot(self, seq):
        n = len(seq.tokens)
        if not n:
            raise ValueError("empty sequence")
        return tuple(seq.tokens), np.concatenate(
            [self.storage[b] for b in seq.blocks], axis=2
        )[:, :, :n].copy()

    def restore(self, state):
        tokens, data = state
        if data.shape != (
            *self.storage.shape[1:3],
            len(tokens),
            *self.storage.shape[4:],
        ):
            raise ValueError("incompatible KV geometry")
        seq = Sequence()
        try:
            for i, token in enumerate(tokens):
                self.reserve(seq)[:] = data[:, :, i]
                self.commit(seq, token)
        except Exception:
            self.close(seq)
            raise
        return seq
