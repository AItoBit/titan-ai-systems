"""Generate a small HF checkpoint locally. Compare independent decoder paths."""

import json
import tempfile

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from titan.inference import Engine, checkpoint


def main():
    torch.manual_seed(123)
    torch.set_num_threads(1)
    cfg = LlamaConfig(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        max_position_embeddings=128,
    )
    model = LlamaForCausalLM(cfg).eval()
    tokens = torch.randint(0, 97, (1, 33))
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        model.save_pretrained(tmp, safe_serialization=True)
        engine = Engine(*checkpoint(tmp), page_size=4)
        ref = model(tokens).logits[0].numpy()
        seq = engine.pool.attach([])
        got = np.stack([engine.step([seq], [t])[0] for t in tokens[0].tolist()])
        engine.pool.close(seq)
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=2e-6)
        print(
            json.dumps(
                {
                    "tokens": len(got),
                    "vocab": 97,
                    "seed": 123,
                    "max_abs_error": float(abs(got - ref).max()),
                    "argmax_agreement": float((got.argmax(1) == ref.argmax(1)).mean()),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
