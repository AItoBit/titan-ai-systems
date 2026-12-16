"""Local two-process prefill/decode split with an explicit array transfer."""

import multiprocessing as mp
import time

import numpy as np

from .inference import Config, Engine, random_weights


def _worker(conn, config, seed):
    try:
        engine = Engine(config, random_weights(config, seed), page_size=5)
        prompt, shape = conn.recv()
        data = np.empty(shape, dtype="f")
        conn.recv_bytes_into(memoryview(data).cast("B"))
        seq = engine.pool.restore((prompt, data))
        conn.send("ready")
        while True:
            token = conn.recv()
            if token is None:
                break
            conn.send(engine.step([seq], [token])[0])
        engine.pool.close(seq)
    finally:
        conn.close()


def split_decode(prompt, count, config=Config(), seed=7):
    if count < 1:
        raise ValueError("positive length required")
    ctx = mp.get_context("spawn")
    local, remote = ctx.Pipe()
    worker = ctx.Process(target=_worker, args=(remote, config, seed))
    prefill = Engine(config, random_weights(config, seed), page_size=4)
    seq, logits = prefill.prefill(prompt)
    tokens, cache = prefill.pool.snapshot(seq)
    prefill.pool.close(seq)
    worker.start()
    remote.close()
    try:
        cache = np.ascontiguousarray(cache)
        t = time.perf_counter()
        local.send((tokens, cache.shape))
        local.send_bytes(cache)
        if not local.poll(30) or local.recv() != "ready":
            raise TimeoutError("decode startup failed")
        startup = time.perf_counter() - t
        ids = [int(logits.argmax())]
        t = time.perf_counter()
        while len(ids) < count:
            local.send(ids[-1])
            if not local.poll(30):
                raise TimeoutError("decode stalled")
            ids.append(int(local.recv().argmax()))
        elapsed = time.perf_counter() - t
        local.send(None)
        return ids, dict(
            kv_bytes=cache.nbytes, startup_and_transfer_s=startup, decode_s=elapsed
        )
    finally:
        local.close()
        worker.join(timeout=3)
        if worker.is_alive():
            worker.terminate()
            worker.join()


if __name__ == "__main__":
    import json

    prompt = [1, 3, 7, 9, 13, 16, 5, 4, 7]
    tokens, stats = split_decode(prompt, 16)
    assert tokens == Engine().generate(prompt, 16)
    print(json.dumps(dict(tokens=tokens, **stats), indent=2))
