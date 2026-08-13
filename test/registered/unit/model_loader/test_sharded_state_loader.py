"""Unit tests for ShardedStateLoader's shard-naming under TP and PP.

`{rank}` is the tensor-parallel rank, which restarts at 0 on every pipeline
stage, so it alone does not identify a shard once pp_size > 1. These tests pin
the resulting filenames on both sides of that split, including the backwards
compatibility guarantee that pp_size == 1 output is unchanged.
"""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.model_loader.loader import (
    ShardedStateLoader,
    sharded_state_done_marker,
    wait_for_sharded_state_writes,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def mock_parallel(tp_rank: int = 0, pp_rank: int = 0, pp_size: int = 1):
    return mock.patch(
        "sglang.srt.model_loader.loader.get_parallel",
        return_value=SimpleNamespace(tp_rank=tp_rank, pp_rank=pp_rank, pp_size=pp_size),
    )


class TestResolvePattern(unittest.TestCase):
    def test_default_without_pp_is_unchanged(self):
        with mock_parallel(pp_size=1):
            pattern = ShardedStateLoader._resolve_pattern(None)
        self.assertEqual(pattern, ShardedStateLoader.DEFAULT_PATTERN)
        # Byte-for-byte the pre-PP filename: old checkpoints must keep loading.
        self.assertEqual(
            pattern.format(rank=0, pp_rank=0, part=0),
            "model-rank-0-part-0.safetensors",
        )

    def test_default_with_pp_includes_pp_rank(self):
        with mock_parallel(pp_size=2):
            pattern = ShardedStateLoader._resolve_pattern(None)
        self.assertEqual(pattern, ShardedStateLoader.DEFAULT_PP_PATTERN)
        self.assertEqual(
            pattern.format(rank=1, pp_rank=1, part=0),
            "model-pp-1-rank-1-part-0.safetensors",
        )

    def test_custom_pattern_passes_through_without_pp(self):
        custom = "shard-{rank}-{part}.safetensors"
        with mock_parallel(pp_size=1):
            self.assertEqual(ShardedStateLoader._resolve_pattern(custom), custom)

    def test_custom_pattern_with_pp_rank_passes_through(self):
        custom = "shard-{pp_rank}-{rank}-{part}.safetensors"
        with mock_parallel(pp_size=2):
            self.assertEqual(ShardedStateLoader._resolve_pattern(custom), custom)

    def test_custom_pattern_without_pp_rank_is_rejected_under_pp(self):
        with mock_parallel(pp_size=2):
            with self.assertRaisesRegex(ValueError, "pp_rank"):
                ShardedStateLoader._resolve_pattern("shard-{rank}-{part}.safetensors")


class TestSaveModelNaming(unittest.TestCase):
    @staticmethod
    def _model():
        model = torch.nn.Module()
        model.register_parameter("w", torch.nn.Parameter(torch.zeros(4, 4)))
        return model

    def _save(self, tmp, *, tp_rank, pp_rank, pp_size, pattern=None, max_size=None):
        with mock_parallel(tp_rank=tp_rank, pp_rank=pp_rank, pp_size=pp_size):
            ShardedStateLoader.save_model(
                self._model(), tmp, pattern=pattern, max_size=max_size
            )

    def test_tp_only_filenames_are_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._save(tmp, tp_rank=0, pp_rank=0, pp_size=1)
            self._save(tmp, tp_rank=1, pp_rank=0, pp_size=1)
            self.assertEqual(
                sorted(os.listdir(tmp)),
                ["model-rank-0-part-0.safetensors", "model-rank-1-part-0.safetensors"],
            )

    def test_pp_stages_do_not_collide(self):
        with tempfile.TemporaryDirectory() as tmp:
            for pp_rank in range(2):
                for tp_rank in range(2):
                    self._save(tmp, tp_rank=tp_rank, pp_rank=pp_rank, pp_size=2)
            self.assertEqual(
                sorted(os.listdir(tmp)),
                [
                    "model-pp-0-rank-0-part-0.safetensors",
                    "model-pp-0-rank-1-part-0.safetensors",
                    "model-pp-1-rank-0-part-0.safetensors",
                    "model-pp-1-rank-1-part-0.safetensors",
                ],
            )

    def test_max_size_still_splits_parts_under_pp(self):
        model = torch.nn.Module()
        for i in range(3):
            model.register_parameter(f"w{i}", torch.nn.Parameter(torch.zeros(64, 64)))
        with tempfile.TemporaryDirectory() as tmp:
            with mock_parallel(tp_rank=0, pp_rank=1, pp_size=2):
                ShardedStateLoader.save_model(model, tmp, max_size=64 * 64 * 4)
            self.assertEqual(
                sorted(os.listdir(tmp)),
                [
                    "model-pp-1-rank-0-part-0.safetensors",
                    "model-pp-1-rank-0-part-1.safetensors",
                    "model-pp-1-rank-0-part-2.safetensors",
                ],
            )


class TestShardDoneMarkers(unittest.TestCase):
    """The rpc reply is sent by pp0/tp0 before later stages have even received the
    request, so the caller waits on per-rank markers instead of a collective."""

    def _touch(self, tmp, pp_rank, tp_rank):
        with open(sharded_state_done_marker(tmp, pp_rank, tp_rank), "w"):
            pass

    def test_returns_and_cleans_up_once_all_ranks_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            for pp_rank in range(2):
                for tp_rank in range(2):
                    self._touch(tmp, pp_rank, tp_rank)
            wait_for_sharded_state_writes(tmp, pp_size=2, tp_size=2)
            self.assertEqual(os.listdir(tmp), [])

    def test_times_out_and_names_the_missing_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._touch(tmp, 0, 0)
            with mock.patch(
                "sglang.srt.model_loader.loader.SHARDED_STATE_DONE_TIMEOUT_S",
                -1,
            ):
                with self.assertRaisesRegex(TimeoutError, "pp1-tp0"):
                    wait_for_sharded_state_writes(tmp, pp_size=2, tp_size=1)


if __name__ == "__main__":
    unittest.main()
