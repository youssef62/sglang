# Pipeline parallelism for `sharded_state` checkpoints

Notes for the `youssef/sharded-state-pp` branch: what was broken, what changed,
why the pieces sit where they do, and what was actually verified.

## The problem

`load_format=sharded_state` gives a fast load path: each worker writes and reads
only its own post-processed shard instead of the whole checkpoint. It was TP-only.

Both sides keyed filenames on `get_parallel().tp_rank` alone. That rank is the rank
*within a TP group*, so it restarts at 0 on every pipeline stage. On Apertus-8B at
`tp=1, pp=2` both processes have `tp_rank == 0`:

- stage 0 holds `embed_tokens` + layers 0–15 → writes `model-rank-0-part-0.safetensors`
- stage 1 holds layers 16–31 + `norm` + `lm_head` → writes `model-rank-0-part-0.safetensors`

Same directory, same name, no coordination. One clobbers the other and which one
wins is a race, so the checkpoint ends up holding roughly half the model. The load
side had the mirror bug: both stages glob `model-rank-0-part-*`, so even a correctly
written PP checkpoint could not be found.

A second, independent problem: `Engine.save_sharded_model` returned before the save
had finished. `collective_rpc` sends one request and blocks for one reply, and only
pp0/tp0 owns the rpc socket. The PP event loop runs the handler *before* relaying the
request to the next stage, so stage 0 wrote its shards, replied, and the caller
resumed while stage 1 had not yet received the request. In the save example the next
statement copies metadata and exits — killing stage 1 mid-write. Failures on stages
≥1 were also silently dropped, since only rank zero's `RpcReqOutput` is ever sent.

## What changed

### Naming — `python/sglang/srt/model_loader/loader.py`

`{rank}` still means the TP rank. A `{pp_rank}` field is added, and one helper picks
and validates the pattern for both `save_model` and `load_model` so the two cannot
drift:

```
pp_size == 1   model-rank-{rank}-part-{part}.safetensors                (unchanged)
pp_size > 1    model-pp-{pp_rank}-rank-{rank}-part-{part}.safetensors
```

Leaving the `pp_size == 1` names untouched is the backwards-compatibility guarantee:
every checkpoint written before this branch still loads, byte for byte.

A caller-supplied pattern is passed through as-is, except that under `pp_size > 1` a
pattern without `{pp_rank}` is rejected with an explicit error rather than silently
producing the collision. Note that the stock code could not have accepted such a
pattern anyway — `format()` was only given `rank` and `part`, so `{pp_rank}` raised
`KeyError`.

Pattern resolution moved from `__init__` to load time, because choosing the default
requires the parallel state, which only exists once the model runner is up.

Nothing else in the loader needed to change. `PPMissingLayer` is a parameterless
`nn.Identity`, so `model.state_dict()` on each rank already contains exactly that
stage's tensors; save and load stay symmetric per rank and the existing "Missing
keys" check keeps working.

### Completion — `loader.py`, `weight_exporter.py`, `engine.py`

Each rank touches `.sharded-state-done-pp{p}-tp{t}` in the output directory once its
shards are written. The **caller** — `Engine.save_sharded_model`, in the parent
process — waits for all `pp_size * tp_size` markers, then removes them. Only active
when `pp_size > 1`; under TP the barrier at the end of the rpc handler already
guarantees completion.

**The wait cannot live inside the handler.** This was verified the hard way: an
earlier revision had pp0/tp0 poll there and it deadlocked on the real model. pp0
wrote `model-pp-0-rank-0-part-{0,1}.safetensors` plus its marker, then blocked
forever — because pp0 is the rank that still has to relay the request to pp1. It is
the same circular wait that rules out a world-group barrier: any rank blocking in the
handler hits it. Waiting in the caller's process sidesteps the relay entirely.

The marker approach has a second benefit: a stage that died never writes its marker,
so it surfaces as a timeout naming the missing ranks, instead of the silence you'd
otherwise get from a reply path that only carries rank zero's status.

### Also fixed

`--max-file-size` in `examples/runtime/engine/save_sharded_state.py` was declared
`type=str` with an `int` default, so any value passed on the command line arrived as
a string and broke the `total_size + param_size > max_size` comparison.

## Verification

`test/registered/unit/model_loader/test_sharded_state_loader.py` — 10 CPU tests
covering pattern resolution (both defaults, custom pass-through, rejection under pp)
and the filenames `save_model` actually produces, including that TP-only output is
unchanged and that `max_size` still splits parts under pp.

`examples/runtime/engine/verify_sharded_state_pp.py` — phased end-to-end check, one
engine per phase so each can be a separate process. On Apertus-8B, 2×GH200:

| check | result |
|---|---|
| `tp=1, pp=2` save | correct per-stage files, no leftover markers, wait held until pp1 finished |
| saved vs source weights | **388/388 tensors byte-identical**, split 0–15 / 16–31 |
| `pp=1` round-trip | legacy filenames, generations match exactly |

The weight comparison is the authoritative oracle. It is exact, deterministic, and
CPU-only (`--phase weights`).

## Things to know

**Generation comparison is not a reliable oracle here.** The text diff failed once
and looked like a real weight bug — two reference runs matched, so the divergence
seemed deterministic. It was not: two consecutive *identical* sharded reloads gave
match, then mismatch. Greedy decoding under pp is not bit-reproducible run to run, so
an occasional divergence after a shared prefix is expected even when the weights are
provably identical. Re-run before believing a mismatch, and trust `--phase weights`.

**A pp=2 save costs ~1 GiB more than the source.** Measured: 16.00 GiB saved vs 15.00
GiB source, and the difference is exactly one embedding-sized matrix
(`vocab 131072 × hidden 4096` in bf16 = 1.00 GiB). `ApertusForCausalLM` builds
`lm_head` on *every* pp rank, and `load_weights` does not pp-filter non-layer
weights, so stage 0 stores a fully populated `lm_head` it never uses. Inherited from
the model class, not from the sharding, but it scales as `(pp_size - 1) × lm_head`.

**A checkpoint is only loadable under the layout it was saved with.** A mismatch
fails with the existing "Could not find checkpoint files" error rather than a silent
partial load. No layout manifest is written; the filenames are the contract.

**`RemoteModelLoader.save_model` still has the identical bug** — it builds
`rank_{rank}` keys from `tp_rank` alone. Left alone deliberately: out of scope, and
not testable here without a KV connector.

## If you'd rather shim this than patch sglang

Both sides funnel through `ShardedStateLoader`, and both are interceptable from
outside, so the naming can live entirely in your project:

- **Load** is a supported extension point: `get_model_loader` instantiates
  `load_format` when it is a type, and `_verify_load_format` returns early for
  anything non-`str`. So `Engine(..., load_format=MyLoader)` works.
- **Save** goes through `WeightExporter.save_sharded_model`, which resolves
  `ShardedStateLoader.save_model` on the class at call time — so assigning to that
  attribute takes effect. This is an implementation detail, not an API.

Pass the pattern explicitly via `model_loader_extra_config={"pattern": ...}` and the
stock `__init__` accepts it unchanged, so you don't need the lazy-resolution change.

The sync does not need sglang at all: fold the marker write into your patched
`save_model`, and put the wait in your application right after
`engine.save_sharded_model(...)` returns. That works for precisely the reason the
in-handler version didn't — it runs outside the scheduler loop.

What you give up: no validation of a pp-less pattern, a monkeypatch that upstream can
refactor out from under you, and `Engine.save_sharded_model` still returning early for
anyone who calls it without your wrapper.
