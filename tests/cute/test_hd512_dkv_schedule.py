"""CPU coverage of the SM100 hd512 dKV iteration space."""

import importlib.util
import itertools
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def schedule_module():
    # Keep these tests runnable without the CUDA imports in flash_attn.cute.__init__.
    source = Path(__file__).resolve().parents[2] / "flash_attn/cute/hd512_dkv_schedule.py"
    spec = importlib.util.spec_from_file_location("hd512_dkv_schedule", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sm100_hd512_dkv_schedule(schedule_module, monkeypatch):
    DkvSchedule = schedule_module.DkvSchedule
    order_env = "FLASH_ATTENTION_SM100_HD512_DKV_ORDER"
    grid_env = "FLASH_ATTENTION_SM100_HD512_DKV_GRID"
    monkeypatch.delenv(order_env, raising=False)
    monkeypatch.delenv(grid_env, raising=False)
    baseline = DkvSchedule.from_env()
    assert not baseline.interleaved
    for order in ("head_asc", "head_desc", "tile_asc", "tile_desc"):
        monkeypatch.setenv(order_env, order)
        schedule = DkvSchedule.from_env()
        if order == "head_asc":
            assert schedule == baseline
        # A nonzero start and KV head catch reversal and group-offset errors.
        for ratio, count in itertools.product((1, 3, 8), (0, 1, 5)):
            heads = range(2 * ratio, 3 * ratio)
            tiles = range(7, 7 + count)
            if order.endswith("_desc"):
                tiles = reversed(tiles)
            if order.startswith("head_"):
                expected = list(itertools.product(heads, tiles))
            else:
                expected = [(h, m) for m in tiles for h in heads]
            actual = [schedule.query_tile(2, ratio, 7, count, t) for t in range(ratio * count)]
            assert actual == expected

    monkeypatch.setenv(grid_env, "interleaved")
    assert DkvSchedule.from_env().interleaved
    for name in (order_env, grid_env):
        monkeypatch.setenv(name, "typo")
        with pytest.raises(ValueError, match=name):
            DkvSchedule.from_env()
        monkeypatch.delenv(name)


def test_sm100_hd512_interleaved_grid(schedule_module):
    # Physical grid.x walks tiles first. Both CTAs of a pair use the same tile.
    for tiles, heads in ((1, 4), (7, 1), (3, 8), (17, 3)):
        owners = [
            schedule_module.interleaved_owner(tile, head, tiles, heads)
            for head in range(heads)
            for tile in range(tiles)
        ]
        assert owners == list(itertools.product(range(tiles), range(heads)))
