"""Greedy parity on a pinned, publicly available SmolLM2 checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM

from titan.inference import Engine, checkpoint

MODEL = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=Path("build/smol"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    if args.download:
        from huggingface_hub import hf_hub_download

        for name in ("config.json", "model.safetensors", "tokenizer.json"):
            hf_hub_download(MODEL, name, revision=REV, local_dir=args.directory)
    torch.set_num_threads(1)
    tokenizer = Tokenizer.from_file(str(args.directory / "tokenizer.json"))
    ids = tokenizer.encode(args.prompt).ids
    e = Engine(*checkpoint(args.directory), page_size=4, pages=128)
    model = LlamaForCausalLM.from_pretrained(
        args.directory,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    seq, y = e.prefill(ids)
    errors = []
    out = []
    try:
        with torch.no_grad():
            for _ in range(args.count):
                ref = model(torch.tensor([ids + out])).logits[0, -1].numpy()
                errors.append(float(np.max(abs(y - ref))))
                np.testing.assert_allclose(y, ref, atol=5e-4, rtol=2e-4)
                token = int(y.argmax())
                if token != int(ref.argmax()):
                    raise AssertionError("greedy token mismatch")
                out.append(token)
                y = e.step([seq], [token])[0]
    finally:
        e.pool.close(seq)
    print(
        json.dumps(
            dict(
                model=MODEL,
                revision=REV,
                prompt=args.prompt,
                generated_ids=out,
                text=tokenizer.decode(out),
                max_abs_error=max(errors),
                greedy_matches=len(out),
                parameters=sum(p.numel() for p in model.parameters()),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
