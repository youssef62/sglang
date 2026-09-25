# SPDX-License-Identifier: Apache-2.0
"""Round-trip check for sharded_state checkpoints under pipeline parallelism.

Runs in phases, each starting at most one engine, so they can be launched as
separate processes:

  save       save a sharded checkpoint and check that the shard filenames cover
             every (pp_rank, tp_rank) pair exactly once
  weights    compare every saved tensor against the source checkpoint, on CPU.
             This is the authoritative check -- it is exact and deterministic.
  reference  load the source checkpoint normally and record greedy generations
  compare    reload with load_format=sharded_state and diff against `reference`

`reference`/`compare` are a smoke test, not an oracle: greedy decoding under pp
is not bit-reproducible run to run, so an occasional divergence after a shared
prefix is expected even when the weights are byte-identical. Re-run `compare`
before believing a mismatch, and trust `weights` over it.

Needs tp_size * pp_size GPUs, except `weights`, which needs none. Example:

python verify_sharded_state_pp.py --phase save --model-path /path/to/model \
    --pipeline-parallel-size 2 --output /path/to/save --record /path/to/ref.json
python verify_sharded_state_pp.py --phase weights --model-path /path/to/model \
    --pipeline-parallel-size 2 --output /path/to/save --record /path/to/ref.json
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch

from sglang import Engine

PROMPTS = [
    "The capital of Switzerland is",
    "Explain in one sentence what a pipeline stage is:",
    "def fibonacci(n):",
]
SAMPLING = {"temperature": 0.0, "max_new_tokens": 32}


def generate(**engine_kwargs):
    engine = Engine(**engine_kwargs)
    try:
        return [out["text"] for out in engine.generate(PROMPTS, SAMPLING)]
    finally:
        engine.shutdown()


def copy_metadata(source_model_path: str, output: str) -> None:
    for entry in os.listdir(source_model_path):
        if os.path.splitext(entry)[1] in (".bin", ".pt", ".safetensors"):
            continue
        src = os.path.join(source_model_path, entry)
        dst = os.path.join(output, entry)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy(src, dst)


def check_shard_layout(output: str, tp_size: int, pp_size: int) -> None:
    shards = sorted(f for f in os.listdir(output) if f.endswith(".safetensors"))
    leftover = [f for f in os.listdir(output) if f.startswith(".sharded-state-done")]
    assert not leftover, f"stale completion markers left behind: {leftover}"

    for pp_rank in range(pp_size):
        for tp_rank in range(tp_size):
            prefix = (
                f"model-rank-{tp_rank}-part-"
                if pp_size == 1
                else f"model-pp-{pp_rank}-rank-{tp_rank}-part-"
            )
            owned = [f for f in shards if f.startswith(prefix)]
            assert owned, f"no shard written for pp_rank={pp_rank} tp_rank={tp_rank}"
            for f in owned:
                shards.remove(f)
    assert not shards, f"unexpected extra shards: {shards}"
    print(f"shard layout OK for tp_size={tp_size} pp_size={pp_size}")


def check_weights_against_source(output: str, source_model_path: str) -> int:
    """Byte-compare every saved tensor with the source checkpoint (CPU only).

    qkv_proj is fused by the model, so it is checked against the concatenation of
    the source q/k/v projections; this assumes tp_size=1, where no tensor is split.
    """
    from safetensors.torch import safe_open

    index_path = os.path.join(source_model_path, "model.safetensors.index.json")
    weight_map = json.loads(Path(index_path).read_text())["weight_map"]
    handles = {}

    def src_tensor(name):
        fn = weight_map[name]
        if fn not in handles:
            path = os.path.join(source_model_path, fn)
            handles[fn] = safe_open(path, framework="pt")
        return handles[fn].get_tensor(name)

    def expected(name):
        if ".qkv_proj." not in name:
            return src_tensor(name) if name in weight_map else None
        suffix = name.rsplit(".", 1)[1]
        base = name.split(".qkv_proj.")[0]
        parts = [
            src_tensor(f"{base}.{p}_proj.{suffix}")
            for p in ("q", "k", "v")
            if f"{base}.{p}_proj.{suffix}" in weight_map
        ]
        return torch.cat(parts, dim=0) if parts else None

    checked = bad = 0
    per_stage = {}
    for fn in sorted(os.listdir(output)):
        if not (fn.startswith("model-") and fn.endswith(".safetensors")):
            continue
        stage = fn.split("-part-")[0]
        with safe_open(os.path.join(output, fn), framework="pt") as f:
            for key in f.keys():  # noqa: SIM118
                got = f.get_tensor(key)
                want = expected(key)
                if want is None:
                    bad += 1
                    print(f"  UNMAPPED {stage}: {key} {tuple(got.shape)}")
                    continue
                checked += 1
                per_stage.setdefault(stage, []).append(key)
                if got.shape != want.shape or not torch.equal(got, want.to(got.dtype)):
                    bad += 1
                    print(f"  MISMATCH {stage}: {key} {tuple(got.shape)}")

    for stage, keys in sorted(per_stage.items()):
        layers = sorted(
            {int(k.split("layers.")[1].split(".")[0]) for k in keys if "layers." in k}
        )
        span = f"{layers[0]}-{layers[-1]}" if layers else "none"
        others = sorted(k for k in keys if "layers." not in k)
        print(f"{stage}: {len(keys)} tensors, layers {span}, non-layer: {others}")

    print(f"checked={checked} bad={bad}")
    return 1 if bad else 0


def main(args):
    if not Path(args.model_path).is_dir():
        raise ValueError("model path must be a local directory")

    engine_args = {
        "tp_size": args.tensor_parallel_size,
        "pp_size": args.pipeline_parallel_size,
    }
    if args.attention_backend is not None:
        engine_args["attention_backend"] = args.attention_backend

    if args.phase == "weights":
        return check_weights_against_source(args.output, args.model_path)

    if args.phase == "reference":
        reference = generate(model_path=args.model_path, **engine_args)
        Path(args.record).write_text(json.dumps(reference))
        print(f"recorded {len(reference)} reference generations to {args.record}")
        return 0

    if args.phase == "save":
        Path(args.output).mkdir(parents=True, exist_ok=True)
        engine = Engine(model_path=args.model_path, **engine_args)
        try:
            engine.save_sharded_model(
                path=args.output, pattern=None, max_size=5 * 1024**3
            )
        finally:
            engine.shutdown()
        copy_metadata(args.model_path, args.output)
        check_shard_layout(
            args.output, args.tensor_parallel_size, args.pipeline_parallel_size
        )
        return 0

    reference = json.loads(Path(args.record).read_text())
    reloaded = generate(
        model_path=args.output, load_format="sharded_state", **engine_args
    )
    mismatches = [
        (prompt, a, b) for prompt, a, b in zip(PROMPTS, reference, reloaded) if a != b
    ]
    for prompt, a, b in mismatches:
        print(f"MISMATCH for {prompt!r}\n  reference: {a!r}\n  reloaded:  {b!r}")
    if mismatches:
        print(
            "note: greedy decoding under pp is not bit-reproducible run to run; "
            "re-run this phase, and trust `--phase weights` over this."
        )
        return 1
    print(f"OK: {len(PROMPTS)} prompts match after sharded_state round-trip")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase", required=True, choices=["save", "weights", "reference", "compare"]
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", "-o", required=True)
    parser.add_argument("--record", required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--pipeline-parallel-size", type=int, default=2)
    parser.add_argument("--attention-backend", default=None)
    sys.exit(main(parser.parse_args()))
