"""A reference Llama decoder with single-step continuous batching."""

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cache import KVPool
from .kernels import Packed, online_attention, pack, rmsnorm, rope


@dataclass(frozen=True)
class Config:
    vocab: int = 128
    width: int = 64
    heads: int = 4
    kv: int = 2
    layers: int = 2
    inner: int = 128
    eps: float = 1e-5
    theta: float = 10000.0

    def __post_init__(self):
        if (
            min(self.vocab, self.width, self.heads, self.kv, self.layers, self.inner)
            < 1
            or self.width % (2 * self.heads)
            or self.heads % self.kv
        ):
            raise ValueError("invalid grouped attention geometry")

    @property
    def d(self):
        return self.width // self.heads


def shapes(c):
    w = c.width
    yield "model.embed_tokens.weight", (c.vocab, w)
    yield "model.norm.weight", (w,)
    yield "lm_head.weight", (c.vocab, w)
    for i in range(c.layers):
        prefix = f"model.layers.{i}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            yield prefix + name + ".weight", (w,)
        for name in "qkvo":
            yield (
                prefix + f"self_attn.{name}_proj.weight",
                (c.d * c.kv if name in "kv" else w, w),
            )
        for name in ("gate", "up", "down"):
            yield (
                prefix + f"mlp.{name}_proj.weight",
                (w, c.inner) if name == "down" else (c.inner, w),
            )


def random_weights(c, seed=7):
    rng = np.random.default_rng(seed)
    return {
        name: np.ones(shape, "f")
        if len(shape) == 1
        else rng.normal(0, 0.12, shape).astype("f")
        for name, shape in shapes(c)
    }


def checkpoint(directory):
    """Load an unscaled, bias-free Llama directory. Token IDs are the public API."""
    import ml_dtypes  # noqa: F401  Register BF16 with NumPy.
    from safetensors import safe_open

    directory = Path(directory)
    j = json.loads((directory / "config.json").read_text())
    if (
        j.get("model_type") != "llama"
        or j.get("rope_scaling")
        or j.get("attention_bias")
        or j.get("mlp_bias")
        or j.get("hidden_act", "silu") != "silu"
        or j.get("rope_parameters", {})
    ):
        raise ValueError("requires standard Llama, SiLU and unscaled RoPE")
    c = Config(
        j["vocab_size"],
        j["hidden_size"],
        j["num_attention_heads"],
        j.get("num_key_value_heads") or j["num_attention_heads"],
        j["num_hidden_layers"],
        j["intermediate_size"],
        j["rms_norm_eps"],
        j.get("rope_theta", 10000.0),
    )
    if j.get("head_dim", c.d) != c.d:
        raise ValueError("custom head_dim unsupported")
    w = {}
    for path in sorted(directory.glob("model*.safetensors")):
        with safe_open(str(path), framework="numpy") as f:
            for key in f.keys():
                if key in w:
                    raise ValueError("duplicate tensor " + key)
                w[key] = f.get_tensor(key).astype("f", copy=False)
    if j.get("tie_word_embeddings") and "model.embed_tokens.weight" in w:
        w["lm_head.weight"] = w["model.embed_tokens.weight"]
    return c, w


class Engine:
    def __init__(self, c=Config(), weights=None, *, bits=None, residual=np.add, **pool):
        self.c = c
        self.w = {}
        self.residual = residual
        if weights is None:
            weights = random_weights(c)
        for key, shape in shapes(c):
            if key not in weights or weights[key].shape != shape:
                raise ValueError("missing or incompatible " + key)
            a = weights[key]
            self.w[key] = pack(a, bits) if bits is not None and "_proj." in key else a
        self.pool = KVPool(c.layers, c.kv, c.d, **pool)

    def step(self, seqs, tokens):
        """One token per request. Batch GEMMs across requests, stream KV individually."""
        c = self.c
        if (
            not len(seqs)
            or len(seqs) != len(tokens)
            or len({id(s) for s in seqs}) != len(seqs)
        ):
            raise ValueError("expected distinct requests with a token each")
        ids = np.asarray(tokens)
        if ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= c.vocab).any():
            raise ValueError("invalid token")
        pos = np.array([len(s.tokens) for s in seqs])
        x = self.w["model.embed_tokens.weight"][ids]
        slots = []
        try:
            for seq in seqs:
                slots.append(self.pool.reserve(seq))
            for layer in range(c.layers):
                prefix = f"model.layers.{layer}."

                def linear(x, key):
                    weight = self.w[prefix + key + "_proj.weight"]
                    if isinstance(weight, Packed):
                        weight = weight.unpack()
                    return x @ weight.T

                def norm(x, name):
                    return rmsnorm(
                        x, self.w[prefix + name + "_layernorm.weight"], c.eps
                    )

                a = norm(x, "input")
                q, k, v = [
                    linear(a, "self_attn." + n).reshape(len(ids), -1, c.d)
                    for n in "qkv"
                ]
                q, k = rope(q, pos, c.theta), rope(k, pos, c.theta)
                attended = []
                for b, s in enumerate(seqs):
                    slots[b][layer, 0] = k[b]
                    slots[b][layer, 1] = v[b]
                    attended.append(
                        online_attention(
                            q[b : b + 1], self.pool.tiles(s, layer, pos[b] + 1)
                        )
                    )
                att = linear(
                    np.concatenate(attended).reshape(len(ids), -1), "self_attn.o"
                )
                x = np.asarray(self.residual(x, att))
                a = norm(x, "post_attention")
                gate = linear(a, "mlp.gate")
                silu = gate / (1 + np.exp(-np.clip(gate, -80, 80)))
                x = np.asarray(
                    self.residual(x, linear(silu * linear(a, "mlp.up"), "mlp.down"))
                )
            result = (
                rmsnorm(x, self.w["model.norm.weight"], c.eps)
                @ self.w["lm_head.weight"].T
            )
        except Exception:
            for s in seqs[: len(slots)]:
                if len(s.tokens) % self.pool.page_size == 0:
                    self.pool._release([s.blocks.pop()])
            raise
        for seq, tok in zip(seqs, tokens):
            self.pool.commit(seq, int(tok))
        return result

    def prefill(self, prompt):
        if not len(prompt):
            raise ValueError("empty prompt")
        seq = self.pool.attach(prompt)
        try:
            for token in prompt[len(seq.tokens) :]:
                logits = self.step([seq], [token])[0]
            return seq, logits
        except Exception:
            self.pool.close(seq)
            raise

    def generate(self, prompt, count):
        seq, logits = self.prefill(prompt)
        try:
            out = []
            for i in range(count):
                out.append(int(logits.argmax()))
                if i + 1 < count:
                    logits = self.step([seq], [out[-1]])[0]
            return out
        finally:
            self.pool.close(seq)


class Scheduler:
    """One scheduling quantum consumes one token per slot, including prompt chunks."""

    def __init__(self, engine, capacity):
        if capacity < 1:
            raise ValueError("positive capacity required")
        self.engine = engine
        self.capacity = capacity
        self.queue = deque()
        self.active = {}

    def submit(self, name, prompt, count):
        if (
            count < 1
            or not len(prompt)
            or name in self.active
            or any(job[0] == name for job in self.queue)
        ):
            raise ValueError("invalid request")
        self.queue.append((name, list(prompt), count))

    def tick(self):
        while self.queue and len(self.active) < self.capacity:
            name, prompt, n = self.queue.popleft()
            seq = self.engine.pool.attach(prompt)
            self.active[name] = (seq, deque(prompt[len(seq.tokens) :]), n, [])
        if not self.active:
            return {}
        seqs, tokens = zip(*[(s, q[0]) for s, q, _, _ in self.active.values()])
        logits = self.engine.step(seqs, tokens)
        done = {}
        for name, row in zip(list(self.active), logits):
            seq, pending, n, out = self.active[name]
            pending.popleft()
            if not pending:
                out.append(int(row.argmax()))
                if len(out) == n:
                    done[name] = out
                    self.engine.pool.close(seq)
                    del self.active[name]
                else:
                    pending.append(out[-1])
        return done


def speculative(target, draft, prompt, count, k=4):
    """Greedy verification oracle. Draft blocks are checked sequentially."""
    if k < 1 or target.c.vocab != draft.c.vocab:
        raise ValueError("incompatible draft")
    seq, logits = target.prefill(prompt)
    result = []
    accepted = proposed = 0
    try:
        while len(result) < count:
            block = draft.generate(list(prompt) + result, min(k, count - len(result)))
            proposed += len(block)
            for candidate in block + [None]:
                token = int(logits.argmax())
                result.append(token)
                accepted += int(token == candidate)
                if len(result) == count:
                    break
                logits = target.step([seq], [token])[0]
                if token != candidate:
                    break
        return result, accepted, proposed
    finally:
        target.pool.close(seq)


def compiled_residual(program):
    from functools import lru_cache

    @lru_cache(maxsize=16)
    def compile_shape(length):
        return program.xla(length)[1]

    def run(x, y):
        return np.asarray(compile_shape(x.size)(x.ravel(), y.ravel())).reshape(x.shape)

    return run
