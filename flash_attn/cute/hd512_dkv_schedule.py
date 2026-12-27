"""Experimental SM100 hd512 dKV schedules, specialized at JIT time.

FLASH_ATTENTION_SM100_HD512_DKV_ORDER selects the outer loop (head or tile)
and the direction of Q tiles (asc or desc). The default head_asc preserves
the original reduction order. Other traversals can change FP32 rounding.
FLASH_ATTENTION_SM100_HD512_DKV_GRID selects per_head (default) or interleaved
logical KV ownership. The physical cluster grid and the dQ schedule stay fixed.

The coordinate arithmetic runs on either Python integers or CuTe DSL values.
Only the schedule flags are static. Sequence bounds and grid sizes can change
between calls that share a compiled kernel.
"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class DkvSchedule:
    tile_outer: bool = False
    descending: bool = False
    interleaved: bool = False

    @classmethod
    def from_env(cls):
        """Read both experiment knobs per call, before the backward cache lookup."""
        order = os.getenv("FLASH_ATTENTION_SM100_HD512_DKV_ORDER", "head_asc")
        grid = os.getenv("FLASH_ATTENTION_SM100_HD512_DKV_GRID", "per_head")
        if order not in ("head_asc", "head_desc", "tile_asc", "tile_desc"):
            raise ValueError(
                "FLASH_ATTENTION_SM100_HD512_DKV_ORDER must be head_asc, head_desc, "
                f"tile_asc or tile_desc, got {order!r}"
            )
        if grid not in ("per_head", "interleaved"):
            raise ValueError(
                f"FLASH_ATTENTION_SM100_HD512_DKV_GRID must be per_head or interleaved, got {grid!r}"
            )
        return cls(
            tile_outer=order.startswith("tile_"),
            descending=order.endswith("_desc"),
            interleaved=grid == "interleaved",
        )

    def query_tile(self, head, ratio, first, count, step):
        """Map one step of a nonempty KV tile to its Q head and absolute Q block."""
        if self.tile_outer:
            m, h = step // ratio, step % ratio
        else:
            h, m = step // count, step % count
        if self.descending:
            m = count - 1 - m
        return head * ratio + h, first + m


def interleaved_owner(tile, head, tiles, heads):
    """Reinterpret the physical cluster index with KV heads varying fastest."""
    linear = head * tiles + tile
    return linear // heads, linear % heads
