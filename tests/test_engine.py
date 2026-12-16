import numpy as np
import pytest

from titan.cache import Sequence
from titan.inference import Config, Engine, Scheduler, random_weights, speculative
from titan.kernels import flash_attention, moe, pack, rope, softmax


@pytest.mark.parametrize("n,tile", [(1, 16), (7, 3), (37, 16), (64, 8)])
@pytest.mark.parametrize("causal", [False, True])
def test_online_against_dense(n, tile, causal):
    rng = np.random.default_rng(n)
    q, k, v = [rng.standard_normal((n, h, 8), dtype="f") for h in (4, 2, 2)]
    scores = np.einsum("ihd,jhd->hij", q, k.repeat(2, axis=1)) / np.sqrt(8.0)
    if causal:
        scores[:, np.triu_indices(n, 1)[0], np.triu_indices(n, 1)[1]] = -np.inf
    expected = np.einsum("hij,jhd->ihd", softmax(scores), v.repeat(2, axis=1))
    np.testing.assert_allclose(
        flash_attention(q, k, v, tile, causal), expected, atol=1e-6
    )


def test_norm_preserved_and_softmax_stable():
    x = np.ones((4, 3, 12), dtype="f")
    np.testing.assert_allclose(
        np.linalg.norm(rope(x, np.arange(4)), axis=-1), np.sqrt(12), rtol=1e-6
    )
    np.testing.assert_allclose(softmax(np.array([1e6, 1e6])), [0.5, 0.5])


def test_prefix_is_shared_and_tail_is_private():
    engine = Engine(page_size=2, pages=5)
    a, la = engine.prefill([1, 2, 3, 4, 5])
    b, lb = engine.prefill([1, 2, 3, 4, 6])
    assert engine.pool.hits == 4 and a.blocks[:2] == b.blocks[:2]
    assert a.blocks[-1] != b.blocks[-1]
    assert la.argmax() != lb.argmax() or not np.allclose(la, lb)
    engine.pool.close(a)
    engine.pool.close(b)
    engine.pool.clear_prefixes()
    assert len(set(engine.pool.free)) == 5 and not any(engine.pool.refs)


def test_eviction_and_oom_rollback():
    e = Engine(page_size=1, pages=2)
    a, b, c = Sequence(), Sequence(), Sequence()
    e.step([a], [1])
    with pytest.raises(MemoryError):
        e.step([b, c], [2, 3])
    assert not b.blocks and not c.blocks and len(e.pool.free) == 1
    e.pool.close(a)
    assert e.generate([4], 2) == Engine().generate([4], 2)


def test_partial_page_ignores_poison():
    engine = Engine(page_size=4)
    engine.pool.storage.fill(np.nan)
    prompt = list(range(13))
    assert engine.generate(prompt, 8) == Engine(page_size=1).generate(prompt, 8)


def test_mixed_continuous_batches():
    engine = Engine(page_size=3)
    sched = Scheduler(engine, 2)
    requests = [([1], 2), ([2, 4, 5, 7, 8], 3), ([7, 9], 6), ([1, 2, 3, 4], 5)]
    for i, (prompt, count) in enumerate(requests):
        sched.submit(i, prompt, count)
    got = {}
    for _ in range(30):
        got.update(sched.tick())
    assert got == {i: Engine().generate(*req) for i, req in enumerate(requests)}
    assert not sched.active and not sched.queue


@pytest.mark.parametrize("seed", [7, 8])
def test_greedy_speculation(seed):
    t = Engine()
    draft = Engine(weights=random_weights(Config(), seed))
    got, accepted, proposed = speculative(t, draft, [2, 6, 1], 11, k=3)
    assert got == t.generate([2, 6, 1], 11)
    assert accepted <= proposed and (accepted == proposed) == (seed == 7)


def test_moe_topk():
    x = np.eye(3, dtype="f")
    got, ids = moe(x, x, [lambda a: a, lambda a: a * 2, lambda a: a * 3], k=1)
    np.testing.assert_array_equal(got, np.diag([1, 2, 3]))
    assert ids.ravel().tolist() == [0, 1, 2]


@pytest.mark.parametrize("bits", [4, 8])
def test_storage(bits):
    x = np.array([[0, 0, 0], [1, -0.5, 6], [-6, 6, 0]], "f")
    p = pack(x, bits)
    assert p.payload.nbytes == (x.size * bits + 7) // 8
    np.testing.assert_allclose(p.unpack(), x, atol=0.04)
    assert len(Engine(bits=bits).generate([3, 5], 2)) == 2


def test_fp8_against_pytorch():
    torch = pytest.importorskip("torch")
    x = np.random.default_rng(7).standard_normal((11, 91), dtype="f")
    p = pack(x, 8)
    ref = (
        torch.from_numpy(x / p.scale).to(torch.float8_e4m3fn).float().numpy() * p.scale
    )
    np.testing.assert_array_equal(p.unpack(), ref)
