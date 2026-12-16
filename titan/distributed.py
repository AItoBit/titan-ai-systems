"""Distributed execution. Launch the integration check with torchrun."""

import json
import os
import time

import numpy as np

from .inference import Config, Engine, random_weights


def ring_sum(x):
    """Circulate each contribution once, accumulating received tensors locally."""
    import torch
    import torch.distributed as dist

    rank, size = dist.get_rank(), dist.get_world_size()
    total = x.clone()
    current = x.contiguous()
    for _ in range(size - 1):
        buf = torch.empty_like(current)
        reqs = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, current, (rank + 1) % size),
                dist.P2POp(dist.irecv, buf, (rank - 1) % size),
            ]
        )
        for req in reqs:
            req.wait()
        total.add_(buf)
        current = buf
    return total


def tensor_parallel_mlp(x, gate, up, down):
    """Column-sharded input projections and a row-sharded output projection."""
    import torch.nn.functional as F

    partial = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
    return ring_sum(partial)


def expert_parallel(x, ids, prob, local_weight):
    """All ranks see the routing decisions, each owns one linear expert."""
    import torch
    import torch.distributed as dist

    row, col = torch.where(ids == dist.get_rank())
    out = torch.zeros_like(x)
    out[row] = (x[row] @ local_weight) * prob[row, col, None]
    dist.all_reduce(out)
    return out


def main():
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    backend = os.getenv("TITAN_BACKEND", "gloo")
    device = "cpu"
    if backend == "nccl":
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        device = f"cuda:{local}"
    torch.set_num_threads(1)
    dist.init_process_group(backend)
    try:
        rank, size = dist.get_rank(), dist.get_world_size()
        if size != 2:
            raise ValueError("the integration scenario uses two ranks")
        cfg = Config()
        weights = random_weights(cfg)
        engine = Engine(cfg, weights, page_size=4)
        prompt = [4, 9, 3, 7, 2, 1, 7, 16, 6]
        # Fixed protocol: prompt and model ID are known by both endpoints.
        shape = (cfg.layers, 2, len(prompt), cfg.kv, cfg.d)
        if rank == 0:
            s, _ = engine.prefill(prompt)
            _, cache = engine.pool.snapshot(s)
            engine.pool.close(s)
            wire = torch.from_numpy(cache).to(device)
            dist.send(wire, dst=1)
        else:
            wire = torch.empty(shape, device=device)
            dist.recv(wire, src=0)
            s = engine.pool.restore((prompt, wire.cpu().numpy()))
            actual = engine.step([s], [5])
            engine.pool.close(s)
            ref, expected = engine.prefill(prompt + [5])
            np.testing.assert_allclose(actual[0], expected, atol=2e-6)
            engine.pool.close(ref)
        # Compare distributed projections and experts with unsharded results.
        torch.manual_seed(8)
        x = torch.randn(17, cfg.width, device=device)
        g, u, d = [
            torch.tensor(weights[f"model.layers.0.mlp.{n}_proj.weight"], device=device)
            for n in ("gate", "up", "down")
        ]
        ref = F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), d)
        args = [x, g.chunk(size)[rank], u.chunk(size)[rank], d.chunk(size, dim=1)[rank]]
        out = tensor_parallel_mlp(*args)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=2e-5)
        experts = torch.randn(size, cfg.width, cfg.width, device=device)
        probs = torch.randn(len(x), size, device=device).softmax(-1)
        vals, ids = probs.topk(2)
        mixed = expert_parallel(x, ids, vals, experts[rank])
        torch.testing.assert_close(
            mixed, sum((x @ w) * probs[:, i, None] for i, w in enumerate(experts))
        )
        dist.barrier()
        if backend == "nccl":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(50):
            tensor_parallel_mlp(*args)
        if backend == "nccl":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if rank == 0:
            print(
                json.dumps(
                    {
                        "backend": backend,
                        "ranks": size,
                        "kv_bytes": wire.numel() * wire.element_size(),
                        "mlp_max_abs_error": (out - ref).abs().max().item(),
                        "rank0_mean_mlp_us": elapsed * 1e6 / 50,
                        "checks": [
                            "prefill transfer",
                            "decode logits",
                            "tensor parallel MLP",
                            "expert parallel routing",
                        ],
                    },
                    indent=2,
                )
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
