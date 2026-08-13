# Pipeline parallelism for `sharded_state` checkpoints

Working notes for the `youssef/sharded-state-pp` branch. Written so someone picking
this up does not have to re-derive anything: exact code, exact line anchors, exact
commands, and the traps that cost time.

Branch: `youssef/sharded-state-pp`, based on `8267d76c2` (same commit as `main`).

```
4f7739f12 Add notes on the sharded_state pipeline-parallel work
297bcaa9d Support pipeline parallelism in ShardedStateLoader
```

---

## 1. The two bugs

### 1a. Shard filenames collided across pipeline stages

`load_format=sharded_state` lets each worker write and read only its own
post-processed shard instead of the whole checkpoint. It was TP-only.

Both save and load keyed filenames on `get_parallel().tp_rank` alone. That is the rank
*within a TP group*, so it restarts at 0 on every pipeline stage. On Apertus-8B at
`tp=1, pp=2` both processes have `tp_rank == 0`:

- stage 0 holds `embed_tokens` + layers 0–15 → wrote `model-rank-0-part-0.safetensors`
- stage 1 holds layers 16–31 + `norm` + `lm_head` → wrote `model-rank-0-part-0.safetensors`

Same directory, same name, no coordination between the processes. One clobbers the
other, nondeterministically, and the result holds roughly half the model. The load
side had the mirror bug — both stages glob `model-rank-0-part-*` — so even a correctly
written PP checkpoint could not have been found.

### 1b. `save_sharded_model` returned before the save finished

`Engine.save_sharded_model` → `collective_rpc` sends **one** `RpcReqInput` and blocks
for **one** reply. Only pp0/tp0 owns the rpc socket (`is_rank_zero` in
`scheduler.py`; socket creation in `scheduler_components/ipc_channels.py`). The PP
event loop in `scheduler_pp_mixin.py` does:

```python
recv_reqs = self.request_receiver.recv_requests()
self.process_input_requests(recv_reqs)          # runs the handler HERE
if not self.pp_group.is_last_rank:
    self._pp_commit_comm_work(self.send_req_work)
    self.send_req_work = self._pp_send_pyobj_to_next_stage(recv_reqs, async_send=True)
                                                # relays to the next stage AFTER
```

So stage 0 wrote its shards, replied, and the caller resumed while stage 1 had not yet
*received* the request. In `save_sharded_state.py` the next statement copies metadata
and the process exits — killing stage 1 mid-write. Also, only rank zero's
`RpcReqOutput` is ever sent, so a failure on any later stage was silently discarded.

TP does not have this problem: rank 0 broadcasts to its TP peers *before* executing,
and the handler ends with `barrier(group=self.tp_group.cpu_group)`, so the reply
cannot leave until every TP rank in the stage is done.

---

## 2. Code changes, file by file

### `python/sglang/srt/model_loader/loader.py`

**Module-level, immediately before `class ShardedStateLoader` (~L1504–1547).** New
constants and two public helpers. They live here, not in `weight_exporter.py`, because
they are part of the sharded-state on-disk contract and both the writer and the waiter
import them.

```python
SHARDED_STATE_DONE_MARKER_PREFIX = ".sharded-state-done"
SHARDED_STATE_DONE_TIMEOUT_S = 30 * 60
SHARDED_STATE_DONE_POLL_INTERVAL_S = 0.5


def sharded_state_done_marker(path: str, pp_rank: int, tp_rank: int) -> str:      # L1509
    """Path of the file a rank touches once its shards are fully written."""
    return os.path.join(
        path, f"{SHARDED_STATE_DONE_MARKER_PREFIX}-pp{pp_rank}-tp{tp_rank}"
    )


def wait_for_sharded_state_writes(path: str, pp_size: int, tp_size: int) -> None:  # L1516
    pending = {
        sharded_state_done_marker(path, pp_rank, tp_rank)
        for pp_rank in range(pp_size)
        for tp_rank in range(tp_size)
    }
    deadline = time.monotonic() + SHARDED_STATE_DONE_TIMEOUT_S
    while True:
        pending = {marker for marker in pending if not os.path.exists(marker)}
        if not pending:
            break
        if time.monotonic() > deadline:
            raise TimeoutError(...)   # names the ranks that never reported
        time.sleep(SHARDED_STATE_DONE_POLL_INTERVAL_S)

    for pp_rank in range(pp_size):
        for tp_rank in range(tp_size):
            os.unlink(sharded_state_done_marker(path, pp_rank, tp_rank))
```

`time` was already imported at `loader.py:24`; no new imports were needed.

**`ShardedStateLoader.DEFAULT_PP_PATTERN` (L1560).** Added next to the existing
`DEFAULT_PATTERN`, which is unchanged:

```python
DEFAULT_PATTERN    = "model-rank-{rank}-part-{part}.safetensors"
DEFAULT_PP_PATTERN = "model-pp-{pp_rank}-rank-{rank}-part-{part}.safetensors"
```

**`__init__` (~L1567).** Was `extra_config.pop("pattern", self.DEFAULT_PATTERN)`, now
`extra_config.pop("pattern", None)`. Resolution has to be deferred because choosing
the default requires the parallel state, which does not exist yet at construction.
Storing `None` is also what lets `_resolve_pattern` tell "caller supplied nothing"
apart from "caller supplied the TP-only default".

**`_resolve_pattern` (L1579–1599).** The single place both sides agree on naming:

```python
@staticmethod
def _resolve_pattern(pattern: Optional[str]) -> str:
    pp_size = get_parallel().pp_size
    if pattern is None:
        return (
            ShardedStateLoader.DEFAULT_PATTERN
            if pp_size == 1
            else ShardedStateLoader.DEFAULT_PP_PATTERN
        )
    if pp_size > 1 and "{pp_rank}" not in pattern:
        raise ValueError(
            f"Sharded state pattern {pattern!r} must contain '{{pp_rank}}' when "
            f"pp_size > 1, otherwise pipeline stages overwrite each other's shards."
        )
    return pattern
```

**`load_model` (L1683–1689).** Was `rank = get_parallel().tp_rank` then
`self.pattern.format(rank=rank, part="*")`:

```python
parallel = get_parallel()
pattern = os.path.join(
    local_model_path,
    self._resolve_pattern(self.pattern).format(
        rank=parallel.tp_rank, pp_rank=parallel.pp_rank, part="*"
    ),
)
```

**`save_model` (L1736–1738 and the two `.format(...)` call sites).** Was
`if pattern is None: pattern = ShardedStateLoader.DEFAULT_PATTERN`:

```python
pattern = ShardedStateLoader._resolve_pattern(pattern)
parallel = get_parallel()
rank, pp_rank = parallel.tp_rank, parallel.pp_rank
...
filename = pattern.format(rank=rank, pp_rank=pp_rank, part=part_idx)   # both sites
```

`str.format` ignores keyword arguments the template does not use, so one call handles
both patterns — passing `pp_rank` to the TP-only default is harmless.

**Class docstring (L1551–1556)** updated to say TP *and* PP, and that a checkpoint is
only loadable under the layout it was saved with.

### `python/sglang/srt/model_executor/model_runner_components/weight_exporter.py`

Added `from sglang.srt.runtime_context import get_parallel` at module level. In
`save_sharded_model`, after the existing `ShardedStateLoader.save_model(...)` call:

```python
parallel = get_parallel()
if parallel.pp_size > 1:
    # No rank may block here: pp0/tp0 is the one that still has to relay
    # this request to the next stage. The caller waits on these markers
    # instead -- see `wait_for_sharded_state_writes`.
    marker = sharded_state_done_marker(path, parallel.pp_rank, self.tp_rank)
    with open(marker, "w"):
        pass
```

`sharded_state_done_marker` is added to the function-local import of
`ShardedStateLoader`. `self.tp_rank` / `self.tp_size` come from `ps.tp_rank` /
`ps.tp_size` (`model_runner.py:549-554`), i.e. the same per-stage TP values the loader
reads — they agree by construction.

### `python/sglang/srt/entrypoints/engine.py`

```python
def save_sharded_model(self, **kwargs):
    from sglang.srt.model_loader.loader import wait_for_sharded_state_writes

    self.collective_rpc("save_sharded_model", **kwargs)
    if self.server_args.pp_size > 1:
        # The rpc reply comes from pp0/tp0, which relays the request to the
        # next stage only after its own handler returns -- so it is back here
        # before the later stages have written anything.
        wait_for_sharded_state_writes(
            kwargs["path"], self.server_args.pp_size, self.server_args.tp_size
        )
```

The import is function-local to keep `loader` off the engine module's import path.

### `examples/runtime/engine/save_sharded_state.py`

- Docstring gained a PP usage example.
- `--max-file-size` was `type=str` with an `int` default, so any value passed on the
  command line arrived as a string and broke `total_size + param_size > max_size`.
  Now `type=int`.
- The `Engine(...)` snippets used `tensor_parallel_size=`, which is the **CLI alias**,
  not the Python kwarg. `ServerArgs` fields are `tp_size` / `pp_size`
  (`server_args.py:1001,1017`); `--tensor-parallel-size` / `--pipeline-parallel-size`
  are aliases. Passing `tensor_parallel_size=` to `Engine()` raises `TypeError`.

### `docs/docs/advanced_features/model_loading.mdx`

Two table rows: the `sharded_state` format description, and the `pattern` extra-config
row documenting `{pp_rank}`, both defaults, and the rejection rule.

---

## 3. Why the wait is in the caller and not the handler

**This is the part not to "simplify".** The first implementation had pp0/tp0 poll for
the markers inside `save_sharded_model` on the scheduler side. It deadlocked on the
real model, reproducibly:

- pp0 wrote `model-pp-0-rank-0-part-0.safetensors`, `...-part-1.safetensors`, and
  `.sharded-state-done-pp0-tp0`
- pp0 then blocked polling for `.sharded-state-done-pp1-tp0`
- pp1 never wrote it, because pp1 had never received the request — pp0 relays it only
  *after* `process_input_requests` returns, and pp0 was stuck inside it

Circular wait. It is the same reason a `world_group` barrier in `handle_rpc_request`
deadlocks: the rank sitting in the collective is the rank that still has to forward the
request onward. **Any** rank blocking inside the handler hits this.

Waiting in `Engine.save_sharded_model` runs in the parent process, entirely outside the
scheduler loop, so there is nothing to deadlock against.

Marker files rather than a collective also give a real diagnostic: a stage that died
never writes its marker, so it surfaces as a `TimeoutError` naming the missing ranks —
instead of the silence you would otherwise get, since the reply path only carries rank
zero's status.

---

## 4. How to run everything (CSCS / Clariden)

There is **no Python environment on the login node**. Everything runs in a container
via `srun --environment=<toml>`.

`/tmp` is **not** mounted inside the container. Scripts must live under `/iopsstor` or
`/capstor`.

EDF used for all runs below (write it somewhere under `/iopsstor` if `/tmp` is your
scratch):

```toml
image = "lmsysorg/sglang:dev"

mounts = ["/capstor:/capstor", "/iopsstor:/iopsstor"]

workdir = "/iopsstor/scratch/cscs/yboughizane/sglang"

[env]
HOME = "/root"
PYTHONPATH = "/iopsstor/scratch/cscs/yboughizane/sglang/python"
PYTHONNOUSERSITE = "1"
HF_HUB_OFFLINE = "1"
TRANSFORMERS_OFFLINE = "1"
TOKENIZERS_PARALLELISM = "false"
```

`PYTHONPATH` is what makes the container run *this working tree* instead of the
sglang installed in the image.

### CPU unit tests (1 GPU allocation, no GPU actually used)

```bash
srun --partition=debug --account=a-infra02 --nodes=1 --ntasks=1 --gpus-per-node=1 \
  --time=00:12:00 --environment=/path/to/sglang-dev.toml \
  bash -c 'ulimit -c 0; python -m pytest test/registered/unit/model_loader/test_sharded_state_loader.py -q'
```

Expected: `10 passed`.

### End-to-end on Apertus-8B (2 GPUs)

`MODEL=/capstor/store/cscs/swissai/infra01/hf_models/models/swiss-ai/Apertus-8B-Instruct-2509`

Each phase starts at most one engine and must be its **own** `srun` (see traps below):

```bash
python examples/runtime/engine/verify_sharded_state_pp.py --phase save \
    --model-path "$MODEL" --output "$OUT" --record "$REC" \
    --pipeline-parallel-size 2 --attention-backend flashinfer

python examples/runtime/engine/verify_sharded_state_pp.py --phase weights \
    --model-path "$MODEL" --output "$OUT" --record "$REC" --pipeline-parallel-size 2

python examples/runtime/engine/verify_sharded_state_pp.py --phase reference ...
python examples/runtime/engine/verify_sharded_state_pp.py --phase compare ...
```

`--phase weights` needs **no GPU** and is the authoritative check.

Success markers to grep for, per phase — do **not** gate on the exit code:

| phase | success line |
|---|---|
| `save` | `^shard layout OK` |
| `weights` | `checked=388 bad=0` |
| `reference` | `^recorded ` |
| `compare` | `^OK: ` |

---

## 5. Environment traps (each of these cost a run)

**Exit codes are unusable.** The container's overlay mount is torn down while Python
is still in its `atexit` handlers, so a fully successful phase exits **135** with
`OSError: [Errno 107] Transport endpoint is not connected: '.../tabulate/__init__.py'`.
Gate on the phase's own success line instead.

**Do not run two engines in one process.** After the first `engine.shutdown()`, the
container mount dies and the *second* `Engine(...)` fails with
`Transport endpoint is not connected: 'nvidia-smi'`. This is why the verify script is
phase-per-process rather than one script doing save-then-reload.

**`ulimit -c 0` in every `srun`.** Otherwise each crash drops a ~3 GB `core_nid*` file
into the repo root. Several were cleaned up during this work.

**Image choice.** `lmsysorg/sglang:nightly-dev-20260729-16a52bff` is too old for this
tree — it ships `sglang-kernel 0.4.5` and the tree requires `>= 0.4.6.post1`. Use
`lmsysorg/sglang:dev`.

**Attention backend.** FA3 is not available in the image on GH200
(`ImportError: Can not import FA3 in sgl_kernel`). Pass
`--attention-backend flashinfer`, as the existing sbatch scripts in
`servekit-multinode-pp/tests/e2e/scripts/` do.

**A plain load of the saved directory does not work.** `copy_metadata` copies
`model.safetensors.index.json`, which then references HF shard files that are not
there. Fine for `load_format=sharded_state`, which ignores it, but a normal load
fails with "references 4 shard file(s) missing". Do not use that as a control.

---

## 6. What was verified

| check | result |
|---|---|
| CPU unit tests | 10 passed |
| `tp=1, pp=2` save | correct per-stage files, no leftover markers, wait held until pp1 finished |
| saved vs source weights | **388/388 byte-identical**, `checked=388 bad=0` |
| stage split | pp0 = layers 0–15 + `embed_tokens` + `lm_head`; pp1 = layers 16–31 + `norm` + `lm_head` |
| `pp=1` round-trip | legacy `model-rank-0-part-*.safetensors`, generations match exactly |

`test/registered/unit/model_loader/test_sharded_state_loader.py` covers pattern
resolution (both defaults, custom pass-through, rejection under pp), the filenames
`save_model` actually produces (TP-only unchanged; pp stages distinct; `max_size` still
splits parts), and the marker wait (cleanup on success, timeout naming missing ranks).
It mocks `sglang.srt.model_loader.loader.get_parallel`, so it needs no distributed
setup.

---

## 7. Known limitations and gotchas

**Generation text is not a valid oracle under PP.** This cost the most time. The
`compare` phase failed once; two `reference` runs matched each other, which made the
divergence look deterministic and therefore like a real weight bug. It was not — two
consecutive **identical** `sharded_state` reloads gave match, then mismatch, on the
same prompt. Greedy decoding under pp is not bit-reproducible run to run, so a
divergence after a shared prefix is expected even when the weights are provably
identical. Re-run before believing a mismatch and trust `--phase weights`.

**A `pp=2` save is ~1 GiB larger than the source.** Measured 16.00 GiB vs 15.00 GiB,
and the difference is exactly one embedding-sized matrix (`vocab 131072 × hidden 4096`
in bf16 = 1,073,741,824 B). `ApertusForCausalLM` builds `lm_head` on *every* pp rank
(`apertus.py:440`) and `load_weights` does not pp-filter non-layer weights, so stage 0
stores a fully populated `lm_head` it never uses. Inherited from the model class, not
the sharding. Scales as `(pp_size - 1) × lm_head`.

**Checkpoints are layout-locked.** Loading under a different `tp`/`pp` than it was
saved with fails with the pre-existing "Could not find checkpoint files" error. No
layout manifest is written — the filenames are the contract. This was a deliberate
choice; a manifest was considered and dropped.

**`RemoteModelLoader.save_model` (`loader.py:3421`) has the identical bug.** It builds
`r_key = f"{model_name}/keys/rank_{rank}/{key}"` from `tp_rank` alone. Left untouched:
out of the requested scope and not testable here without a KV connector.

**`SGLANG_PP_LAYER_PARTITION`** changes the layer split (`distributed/utils.py`). A
checkpoint saved under one value and loaded under another will fail on missing keys
rather than corrupt silently, but the error will not explain why.

**Not tested:** `tp>1` combined with `pp>1` (only `tp=1, pp=2` and `tp=1, pp=1` were
run), multi-node, and quantized models. The naming logic is dimension-independent, but
`--phase weights` assumes `tp_size=1` when it reconstructs fused `qkv_proj` from the
source q/k/v, so it needs extending before it can check a TP shard.

---

## 8. Shimming this from a project instead of patching sglang

Both sides funnel through `ShardedStateLoader`, and both are interceptable from
outside, so the naming can live entirely in your project:

- **Load** is a supported extension point: `get_model_loader` does
  `if isinstance(load_config.load_format, type): return load_config.load_format(load_config)`
  (`loader.py:4249-4250`), and `LoadConfig._verify_load_format` returns early for
  anything non-`str` (`load_config.py:136-137`). So `Engine(..., load_format=MyLoader)`
  works.
- **Save** goes through `WeightExporter.save_sharded_model`, which resolves
  `ShardedStateLoader.save_model` on the class at call time, so assigning to that
  attribute takes effect. This is an implementation detail, not an API.

Pass the pattern explicitly via
`model_loader_extra_config={"pattern": "...{pp_rank}..."}` and the stock `__init__`
accepts it unchanged, so the lazy-resolution change is not needed. Note the stock code
would `KeyError` on such a pattern, since `format()` is only given `rank` and `part`.

The sync needs no sglang change at all: fold the marker write into your patched
`save_model`, and put the wait in your application right after
`engine.save_sharded_model(...)` returns — which works for exactly the reason the
in-handler version did not.

What you give up: no validation of a pp-less pattern, a monkeypatch upstream can
refactor out from under you, and `Engine.save_sharded_model` still returning early for
anyone calling it without your wrapper.

---

## 9. Per-node config does *not* solve this

Worth recording, since it looks plausible. Setting a different
`--model-loader-extra-config` per node only distinguishes stages when
`pp_size <= nnodes`: `_calculate_rank_ranges` (`engine.py:1802-1806`) gives each node
`pp_size_per_node = max(pp_size // nnodes, 1)` stages, so single-node PP (`nnodes=1,
pp=2`) and `nnodes=2, pp=4` both put multiple stages behind one config.

And it cannot work for saving at all: the save pattern is an rpc parameter, not
`model_loader_extra_config`, and `send_to_rpc` binds only on `node_rank == 0`
(`engine.py:290-295`) — one request exists for the whole cluster, with one uniform
`pattern`. It would also weld checkpoint filenames to the launch topology.
