"""SM100 hd512 split backward, 128 stationary rows per two-CTA cluster.

dQ keeps Q and dO, streaming K and V. dKV keeps K and V, streaming Q and
dO across all query heads of one KV head. Both use 384 threads: warps 0..7
compute P/dS and drain outputs (232 regs), warp 8 loads TMA panels, warp 9 on
rank 0 issues paired cta_group::2 UMMAs, and warps 10..11 donate registers
(40 regs across control warpgroup 8..11; 2 * 232 + 40 = 504). Recomputing S
and dP costs 14D per attended pair and gives every output a single writer,
even for GQA, with zero global dQaccum buffer or atomic reductions.

All MMAs use Layout B. Each CTA supplies 64 rows of A and N/2 columns of B.
- dQ keeps P in registers and only stages dS (16 KiB) in SMEM, investing the
  extra 16 KiB into a 10-slot (80 KiB, h_panel=64) operand ring so K(t+2)
  prefetches past V^T(t) while S(t+1) and dP(t+1) run one full step ahead in
  two TMEM score banks ([256, 512)).
- dKV stages both P and dS (2 x 16 KiB) in SMEM with a 4-stage (64 KiB,
  h_panel=128, N=256) ring, parking each consumer warpgroup's N/4 TMEM columns
  of dK's first stripe ([256, 384)) as soon as stripe 0 commits s_mbars + 1.
"""

from dataclasses import replace
from typing import Callable, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as bw
import cutlass.pipeline as pipeline
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, tcgen05
from quack import layout_utils

from flash_attn.cute import copy_utils, pipeline as fa_pipeline, utils
from flash_attn.cute.blackwell_helpers import gemm_ptx_w_idx
from flash_attn.cute.compat import SmemAllocator, TmemAllocator
from flash_attn.cute.cute_dsl_utils import assume_tensor_aligned
from flash_attn.cute.flash_fwd_decode_sm100 import mask_mod_keep
from flash_attn.cute.hd512_dkv_schedule import DkvSchedule, interleaved_owner
from flash_attn.cute.seqlen_info import SeqlenInfoQK
from flash_attn.cute.softmax import apply_score_mod_bwd_inner, apply_score_mod_inner
from flash_attn.cute.tensormap_utils import acquire_tensormap, bound_rows, cta_tensormap_slot
from flash_attn.cute.utils import AuxData


class FlashAttentionBackwardHd512Sm100:
    DQ_RING_SLOTS = 10
    DQ_PARTS = 8
    DQ_STRIPES = 4
    DKV_RING_SLOTS = 4
    DKV_PARTS = 4
    DKV_STRIPES = 2
    LOAD_WARP = 8
    MMA_WARP = 9
    CONSUMER_REGS = 232
    CONTROL_REGS = 40

    def __init__(
        self,
        tile_n,
        ratio,
        causal,
        score_mod,
        score_mod_bwd,
        mask_mod,
        prefix_idx,
        dkv_schedule: DkvSchedule = DkvSchedule(),
    ):
        assert 2 * self.CONSUMER_REGS + self.CONTROL_REGS <= 504
        self.n = tile_n
        self.ratio = ratio
        self.dkv_schedule = dkv_schedule
        self.causal = causal
        self.score_mod = score_mod
        self.score_mod_bwd = score_mod_bwd
        self.mask_mod = mask_mod
        self.prefix_idx = prefix_idx
        self.mask_vec = getattr(mask_mod, "__vec_size__", 1)
        self.score_vec = getattr(score_mod, "__vec_size__", 1)
        self.k_panel = self.n // 2  # 64 (or 32) streamed rows per grad panel
        self.group = tcgen05.CtaGroup.TWO

    def _schedule_params(self, dq: bool):
        if const_expr(dq):
            parts, ring_slots, stripes = self.DQ_PARTS, self.DQ_RING_SLOTS, self.DQ_STRIPES
        else:
            parts, ring_slots, stripes = self.DKV_PARTS, self.DKV_RING_SLOTS, self.DKV_STRIPES
        h_panel = 512 // parts
        grad_n = 512 // stripes
        return parts, ring_slots, stripes, h_panel, grad_n

    @cute.jit
    def __call__(
        self,
        Q: cute.Tensor,
        K: cute.Tensor,
        V: cute.Tensor,
        dO: cute.Tensor,
        LSE: cute.Tensor,
        D: cute.Tensor,
        dQ: cute.Tensor,
        dK: cute.Tensor,
        dV: cute.Tensor,
        scale: Float32,
        cu_q: Optional[cute.Tensor],
        cu_k: Optional[cute.Tensor],
        used_q: Optional[cute.Tensor],
        used_k: Optional[cute.Tensor],
        left: Int32 | int | None,
        right: Int32 | int | None,
        aux: AuxData,
        workspace: Optional[cute.Tensor],
        stream: cuda.CUstream,
    ):
        self.dtype = Q.element_type
        q_order = [1, 3, 2, 0] if const_expr(cu_q is None) else [0, 2, 1]
        k_order = [1, 3, 2, 0] if const_expr(cu_k is None) else [0, 2, 1]
        Q, dO, dQ = [
            layout_utils.select(assume_tensor_aligned(t), mode=q_order) for t in (Q, dO, dQ)
        ]
        K, V, dK, dV = [
            layout_utils.select(assume_tensor_aligned(t), mode=k_order) for t in (K, V, dK, dV)
        ]
        major = cute.nvgpu.OperandMajorMode
        op = cpasync.CopyBulkTensorTileG2SOp(self.group)
        for direction in cutlass.range_constexpr(2):
            dq = const_expr(direction == 0)
            parts, ring_slots, _, h_panel, grad_n = self._schedule_params(dq)
            score_shape = (128, self.n, h_panel)
            grad_shape = (128, grad_n, self.k_panel)
            score = bw.make_trivial_tiled_mma(
                self.dtype, self.dtype, major.K, major.K, Float32, self.group, score_shape[:2]
            )
            grad = bw.make_trivial_tiled_mma(
                self.dtype, self.dtype, major.K, major.MN, Float32, self.group, grad_shape[:2]
            )
            a_staged = bw.make_smem_layout_a(score, score_shape, self.dtype, parts)
            b_staged = bw.make_smem_layout_b(score, score_shape, self.dtype, ring_slots)
            bt_staged = bw.make_smem_layout_b(grad, grad_shape, self.dtype, ring_slots)
            p_staged = bw.make_smem_layout_a(grad, grad_shape, self.dtype, 2)
            a_stage1 = cute.select(a_staged, mode=[0, 1, 2])
            b_stage1 = cute.select(b_staged, mode=[0, 1, 2])
            bt_stage1 = cute.select(bt_staged, mode=[0, 1, 2])
            p_stage1 = cute.select(p_staged, mode=[0, 1, 2])
            assert cute.cosize(b_stage1) == cute.cosize(bt_stage1) == (self.n * h_panel) // 2
            assert (
                cute.cosize(b_staged)
                == cute.cosize(bt_staged)
                == ring_slots * ((self.n * h_panel) // 2)
            )
            assert cute.cosize(a_staged) == 64 * 512
            assert cute.cosize(p_staged) == 64 * self.n
            assert cute.cosize(p_stage1) == 64 * self.k_panel
            cluster = cute.tiled_divide(cute.make_layout((2, 1, 1)), (score.thr_id.shape,))
            A, B = (Q, dO) if const_expr(dq) else (K, V)
            X, Y = (K, V) if const_expr(dq) else (Q, dO)
            outputs = (dQ,) if const_expr(dq) else (dK, dV)
            trans = [1, 0, 2, 3] if const_expr(cute.rank(X) == 4) else [1, 0, 2]
            # Gradient GEMMs reduce over *all* streamed rows through a transposed view.
            Xt = layout_utils.select(X, mode=trans)
            sources = (A, B, X, Y, Xt)
            if const_expr(not dq):
                sources = sources + (layout_utils.select(Y, mode=trans),)
            pairs = []
            for i in cutlass.range_constexpr(len(sources)):
                if const_expr(i < 2):
                    pair = cute.nvgpu.make_tiled_tma_atom_A(
                        op, sources[i], a_stage1, score_shape, score, cluster.shape
                    )
                elif const_expr(i < 4):
                    pair = cute.nvgpu.make_tiled_tma_atom_B(
                        op, sources[i], b_stage1, score_shape, score, cluster.shape
                    )
                else:
                    pair = cute.nvgpu.make_tiled_tma_atom_B(
                        op, sources[i], bt_stage1, grad_shape, grad, cluster.shape
                    )
                pairs.append(pair)
            atoms = tuple(pair[0] for pair in pairs)
            maps = tuple(pair[1] for pair in pairs)
            cu = cu_q if const_expr(dq) else cu_k
            # A packed sequence b starts at floor(cu[b]/128) + b. The
            # occasional extra cluster is skipped before issuing any loads.
            tiles = (
                cute.ceil_div(A.shape[0], 128) * A.shape[3]
                if const_expr(cu is None)
                else cute.ceil_div(A.shape[0], 128) + cu.shape[0] - 2
            )
            storage_cls = self._storage_cls(dq)
            assert storage_cls.size_in_bytes() <= 231424
            self.kernel(
                dq,
                score,
                grad,
                cluster,
                storage_cls,
                atoms,
                maps,
                (a_staged, b_staged, bt_staged, p_staged),
                sources if const_expr(workspace is not None) else None,
                outputs,
                LSE,
                D,
                scale,
                Q.shape[0],
                K.shape[0],
                cu_q,
                cu_k,
                used_q,
                used_k,
                left,
                right,
                aux,
                workspace,
            ).launch(
                grid=[2 * tiles, A.shape[2], 1],
                block=[384, 1, 1],
                cluster=(2, 1, 1),
                smem=storage_cls.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
            )

    def _storage_cls(self, dq: bool):
        _, ring_slots, _, h_panel, _ = self._schedule_params(dq)
        data = cute.struct.Align[cute.struct.MemRange[self.dtype, 64 * 512], 1024]
        slot = cute.struct.Align[
            cute.struct.MemRange[self.dtype, ring_slots * ((self.n * h_panel) // 2)], 1024
        ]
        prob = cute.struct.Align[cute.struct.MemRange[self.dtype, self.n * 64], 1024]
        stats_size = 0 if dq else 2 * self.n
        p_size = 0 if dq else self.n * 64
        ring_mbars = 2 * ring_slots

        @cute.struct
        class Storage:
            ring_mbar: cute.struct.MemRange[Int64, ring_mbars]
            owner_mbar: cute.struct.MemRange[Int64, 2]
            s_mbar: cute.struct.MemRange[Int64, 2]
            dp_mbar: cute.struct.MemRange[Int64, 2]
            g_mbar: Int64
            ds_mbar: cute.struct.MemRange[Int64, 2]
            p_mbar: cute.struct.MemRange[Int64, 2]
            park_mbar: cute.struct.MemRange[Int64, 2]
            free: Int64
            addr: Int32
            stats: cute.struct.Align[cute.struct.MemRange[Float32, stats_size], 16]
            a: data
            b: data
            x: slot
            ds: prob
            p: cute.struct.MemRange[self.dtype, p_size]

        return Storage

    @cute.jit
    def _tile(self, tile, length, cu):
        if const_expr(cu is None):
            count = cute.ceil_div(length, 128)
            batch = tile // count
            block = tile % count
        else:
            batch = Int32(0)
            hi = cute.size(cu) - 1
            while batch + 1 < hi:
                mid = (batch + hi) // 2
                if cu[mid] // 128 + mid <= tile:
                    batch = mid
                else:
                    hi = mid
            block = tile - batch - cu[batch] // 128
        return batch, block

    @cute.jit
    def _bounds(self, dq: cutlass.Constexpr, start, seq, batch, left, right, aux):
        # Compute a conservative interval of streamed rows for the whole
        # cluster. A generic mask can expose arbitrary off-diagonal tiles.
        lo = Int32(0)
        hi = seq.seqlen_k if const_expr(dq) else seq.seqlen_q
        delta = seq.seqlen_k - seq.seqlen_q
        if const_expr(self.prefix_idx is not None):
            # The annotation promises k <= q or k < prefix. Keep a full
            # traversal for rectangular inputs with ambiguous alignment.
            if seq.seqlen_q == seq.seqlen_k:
                prefix = cutlass.min(aux.tensors[self.prefix_idx][batch], hi)
                if const_expr(dq):
                    hi = cutlass.min(hi, cutlass.max(start + 128, prefix))
                elif start >= prefix:
                    lo = start
        elif const_expr(self.mask_mod is None):
            if const_expr(dq):
                if const_expr(left is not None):
                    lo = cutlass.max(0, start + delta - left)
                if const_expr(self.causal):
                    hi = cutlass.min(hi, start + 128 + delta)
                elif const_expr(right is not None):
                    hi = cutlass.min(hi, start + 128 + delta + right)
            else:
                if const_expr(self.causal):
                    lo = cutlass.max(0, start - delta)
                elif const_expr(right is not None):
                    lo = cutlass.max(0, start - delta - right)
                if const_expr(left is not None):
                    hi = cutlass.min(hi, start + 128 - delta + left)
        first = lo // self.n
        return first, cutlass.max(0, cute.ceil_div(cutlass.max(0, hi), self.n) - first)

    @cute.jit
    def _work_info(
        self,
        dq: cutlass.Constexpr,
        len_q,
        len_k,
        cu_q,
        cu_k,
        used_q,
        used_k,
        left,
        right,
        aux,
    ):
        x, head, _ = cute.arch.block_idx()
        tile = x // 2
        if const_expr(not dq and self.dkv_schedule.interleaved):
            # Permute whole CTA pairs. Keep grid.y bounded by Hkv even with >65535
            # tiles and leave physical descriptor slots untouched. Widen before
            # flattening, since the total grid can exceed either dimension.
            gx, gy, _ = cute.arch.grid_dim()
            tile64, head64 = interleaved_owner(Int64(tile), Int64(head), Int64(gx // 2), Int64(gy))
            tile, head = Int32(tile64), Int32(head64)
        cu = cu_q if const_expr(dq) else cu_k
        length = len_q if const_expr(dq) else len_k
        batch, block = self._tile(tile, length, cu)
        seq = SeqlenInfoQK.create(batch, len_q, len_k, cu_q, cu_k, used_q, used_k, tile_m=self.n)
        size = seq.seqlen_q if const_expr(dq) else seq.seqlen_k
        other_size = seq.seqlen_k if const_expr(dq) else seq.seqlen_q
        offset = seq.offset_q if const_expr(dq) else seq.offset_k
        other_offset = seq.offset_k if const_expr(dq) else seq.offset_q
        first, count = self._bounds(dq, block * 128, seq, batch, left, right, aux)
        steps = count if const_expr(dq) else count * self.ratio
        if block * 128 >= size:
            steps = Int32(0)
        return (
            Int32(head),
            Int32(batch),
            Int32(block),
            Int32(size),
            Int32(other_size),
            Int32(offset),
            Int32(other_offset),
            Int32(first),
            Int32(count),
            Int32(steps),
        )

    @cute.jit
    def _descriptors(self, sources, atoms, workspace, owner_end, stream_end):
        desc = []
        for i in cutlass.range_constexpr(len(atoms)):
            if const_expr(workspace is not None):
                manager, ptr, generic = cta_tensormap_slot(workspace[None, i, None])
                bounded = bound_rows(
                    sources[i],
                    owner_end if const_expr(i < 2) else stream_end,
                    mode=1 if const_expr(i >= 4) else 0,
                )
                manager.init_tensormap_from_atom(atoms[i], ptr, self.LOAD_WARP)
                manager.fence_tensormap_initialization()
                manager.update_tensormap((bounded,), (atoms[i],), (ptr,), self.LOAD_WARP, (None,))
                acquire_tensormap(manager, ptr)
                desc.append(generic)
            else:
                desc.append(None)
        return tuple(desc)

    @cute.jit
    def _load_panel(
        self,
        dq: cutlass.Constexpr,
        kind: cutlass.Constexpr[str],
        atom,
        src,
        desc,
        smem,
        thr_mma,
        head,
        batch,
        offset,
        block,
        slot: cutlass.Constexpr[int],
        barrier,
    ):
        _, _, _, h_panel, grad_n = self._schedule_params(dq)
        is_grad = const_expr(kind == "grad")
        if const_expr(cute.rank(src) == 4):
            matrix = src[None, None, head, batch]
        else:
            origin = (0, offset) if const_expr(is_grad) else (offset, 0)
            matrix = cute.domain_offset(origin, src[None, None, head])
        if const_expr(kind == "owner"):
            tile = thr_mma.partition_A(cute.local_tile(matrix, (128, h_panel), (block, slot)))
        elif const_expr(kind == "score"):
            tile = thr_mma.partition_B(cute.local_tile(matrix, (self.n, h_panel), (block, slot)))
        else:
            j, h = const_expr(slot // 2), const_expr(slot % 2)
            tile = thr_mma.partition_B(
                cute.local_tile(matrix, (grad_n, self.k_panel), (j, block * 2 + h))
            )
        copy, _, _ = copy_utils.tma_get_copy_fn(
            atom,
            0,
            cute.make_layout(1),
            tile,
            smem,
            single_stage=True,
            **({"tma_desc_ptr": desc} if const_expr(desc is not None) else {}),
        )
        # cute.copy elects its own issuer for each TMA instruction. All lanes
        # must enter the copy to participate in its full-mask elect.sync.
        copy(tma_bar_ptr=barrier)

    @cute.jit
    def _load_product(
        self,
        dq: cutlass.Constexpr,
        kind: cutlass.Constexpr[str],
        atom,
        src,
        desc,
        dst_staged,
        thr_mma,
        head,
        batch,
        offset,
        block,
        pipeline_ring,
        ring_state,
    ):
        parts = self.DQ_PARTS if const_expr(dq) else self.DKV_PARTS
        for s in cutlass.range_constexpr(parts):
            pipeline_ring.producer_acquire(ring_state)
            bar = pipeline_ring.producer_get_barrier(ring_state)
            self._load_panel(
                dq,
                kind,
                atom,
                src,
                desc,
                dst_staged[None, None, None, ring_state.index],
                thr_mma,
                head,
                batch,
                offset,
                block,
                s,
                bar,
            )
            ring_state.advance()
        return ring_state

    @cute.jit
    def _issue(self, mma, acc, a, b, zero):
        gemm_ptx_w_idx(
            mma,
            acc,
            mma.make_fragment_A(a),
            mma.make_fragment_B(b),
            sA=a,
            sB=b,
            zero_init=zero,
            cta_group=2,
        )

    @cute.jit
    def _mma_score(
        self,
        dq: cutlass.Constexpr,
        score,
        acc,
        a_staged,
        sx_staged,
        result_mbar,
        pipeline_ring,
        ring_state,
    ):
        parts = self.DQ_PARTS if const_expr(dq) else self.DKV_PARTS
        for s in cutlass.range_constexpr(parts):
            pipeline_ring.consumer_wait(ring_state)
            self._issue(
                score,
                acc,
                a_staged[None, None, None, s],
                sx_staged[None, None, None, ring_state.index],
                s == 0,
            )
            pipeline_ring.consumer_release(ring_state)
            ring_state.advance()
        with cute.arch.elect_one():
            tcgen05.commit(result_mbar, 3, self.group)
        return ring_state

    @cute.jit
    def _mma_grad(
        self,
        dq: cutlass.Constexpr,
        grad,
        ptr,
        w_staged,
        bt_staged,
        first_step,
        result_mbar,
        pipeline_ring,
        ring_state,
        first_stripe_mbar=None,
    ):
        parts = self.DQ_PARTS if const_expr(dq) else self.DKV_PARTS
        stripe_cols = 64 if const_expr(dq) else 128
        for s in cutlass.range_constexpr(parts):
            j, h = const_expr(s // 2), const_expr(s % 2)
            zero = first_step if const_expr(h == 0) else False
            pipeline_ring.consumer_wait(ring_state)
            self._issue(
                grad,
                self._bank(ptr + j * stripe_cols, stripe_cols),
                w_staged[None, None, None, h],
                bt_staged[None, None, None, ring_state.index],
                zero,
            )
            pipeline_ring.consumer_release(ring_state)
            ring_state.advance()
            if const_expr(first_stripe_mbar is not None and s == 1):
                with cute.arch.elect_one():
                    tcgen05.commit(first_stripe_mbar, 3, self.group)
        if const_expr(result_mbar is not None):
            with cute.arch.elect_one():
                tcgen05.commit(result_mbar, 3, self.group)
        return ring_state

    @staticmethod
    def _bank(ptr, width):
        # Physical TMEM view. A warp accesses the same 32 lanes in either WG.
        return cute.make_tensor(ptr, cute.make_layout((128, width), stride=(65536, 1)))

    @cute.jit
    def _make_frag(self, bank):
        width = cute.size(bank, mode=[1])
        atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(width)), Float32)
        copy = tcgen05.make_tmem_copy(atom, bank).get_slice(cute.arch.thread_idx()[0] % 128)
        coords = copy.partition_D(cute.make_identity_tensor(bank.shape))
        assert cute.size(coords) == width
        return cute.make_rmem_tensor(coords.shape, Float32)

    @cute.jit
    def _read_into(self, bank, dst):
        width = cute.size(bank, mode=[1])
        atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(width)), Float32)
        copy = tcgen05.make_tmem_copy(atom, bank).get_slice(cute.arch.thread_idx()[0] % 128)
        cute.copy(copy, copy.partition_S(bank), dst)
        cute.arch.fence_view_async_tmem_load()

    @cute.jit
    def _read(self, bank):
        result = self._make_frag(bank)
        self._read_into(bank, result)
        return result

    @cute.jit
    def _restore(self, bank, values):
        width = cute.size(bank, mode=[1])
        atom = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(width)), Float32)
        copy = tcgen05.make_tmem_copy(atom, bank).get_slice(cute.arch.thread_idx()[0] % 128)
        cute.copy(copy, values, copy.partition_D(bank))
        cute.arch.fence_view_async_tmem_store()

    @cute.jit
    def _wait_umma(self, mbar_ptr, phase):
        cute.arch.mbarrier_wait(mbar_ptr, phase)
        cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;", read_only_args=[])

    @cute.jit
    def _wait_consumers(self, pipe, phase):
        pipe.consumer_wait_w_index_phase(Int32(0), phase)
        cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;", read_only_args=[])

    @cute.jit
    def _publish_consumers(self, pipe, consumer_barrier, has_smem_writes: cutlass.Constexpr[bool]):
        if const_expr(has_smem_writes):
            cute.arch.fence_view_async_shared()
        cute.arch.inline_ptx("tcgen05.fence::before_thread_sync;", read_only_args=[])
        consumer_barrier.arrive_and_wait()
        if cute.arch.warp_idx() == 0:
            with cute.arch.elect_one():
                pipe.producer_commit_w_index(Int32(0))

    @cute.jit
    def _is_interior_tile(self, dq: cutlass.Constexpr, owner_base, streamed_base, seq, left, right):
        q0, k0 = (owner_base, streamed_base) if const_expr(dq) else (streamed_base, owner_base)
        q1 = q0 + (127 if const_expr(dq) else self.n - 1)
        k1 = k0 + (self.n - 1 if const_expr(dq) else 127)
        delta = seq.seqlen_k - seq.seqlen_q
        ok = (q1 < seq.seqlen_q) & (k1 < seq.seqlen_k)
        if const_expr(self.causal):
            ok = ok & (k1 <= q0 + delta)
        if const_expr(left is not None):
            ok = ok & (k0 >= q1 + delta - left)
        if const_expr(right is not None):
            ok = ok & (k1 <= q0 + delta + right)
        return ok

    @cute.jit
    def _pointwise_prob(
        self,
        dq: cutlass.Constexpr,
        s,
        raw,
        row,
        col,
        owner,
        owner_base,
        streamed,
        batch,
        head,
        seq,
        lse,
        scale,
        left,
        right,
        aux,
    ):
        width = self.n // 4
        idx = cute.domain_offset(
            (owner + row, streamed + col), cute.make_identity_tensor((1, width))
        )
        if const_expr(self.score_mod is not None):
            raw.store(s.load())
            apply_score_mod_inner(
                s,
                idx,
                self.score_mod,
                batch,
                head,
                scale,
                self.score_vec,
                Float32,
                aux,
                seq,
                constant_q_idx=None,
                transpose_indices=not dq,
            )
        factor = utils.LOG2_E if const_expr(self.score_mod is not None) else scale * utils.LOG2_E
        l_reg = cute.make_rmem_tensor(width, Float32) if const_expr(not dq) else None
        if const_expr(not dq):
            cute.autovec_copy(cute.local_tile(lse, (width,), (col // width,)), l_reg)
        if const_expr(self.mask_mod is None):
            if self._is_interior_tile(dq, owner_base, streamed, seq, left, right):
                for j in cutlass.range_constexpr(width):
                    l_val = lse if const_expr(dq) else l_reg[j]
                    s[j] = cute.math.exp2(s[j] * factor - l_val, fastmath=True)
            else:
                for j in cutlass.range_constexpr(width):
                    a, b = idx[j]
                    q, k = (a, b) if const_expr(dq) else (b, a)
                    keep = (q < seq.seqlen_q) & (k < seq.seqlen_k)
                    center = q + (seq.seqlen_k - seq.seqlen_q)
                    if const_expr(self.causal):
                        keep = keep & (k <= center)
                    if const_expr(left is not None):
                        keep = keep & (k >= center - left)
                    if const_expr(right is not None):
                        keep = keep & (k <= center + right)
                    l_val = lse if const_expr(dq) else l_reg[j]
                    s[j] = (
                        cute.math.exp2(s[j] * factor - l_val, fastmath=True) if keep else Float32(0)
                    )
        else:
            for j in cutlass.range_constexpr(width):
                a, b = idx[j]
                q, k = (a, b) if const_expr(dq) else (b, a)
                keep = (q < seq.seqlen_q) & (k < seq.seqlen_k)
                keep = keep & mask_mod_keep(
                    self.mask_mod,
                    self.mask_vec,
                    utils.scalar_to_ssa(batch, Int32),
                    utils.scalar_to_ssa(head, Int32),
                    utils.scalar_to_ssa(cutlass.min(q, seq.seqlen_q - 1), Int32),
                    cutlass.min(k, seq.seqlen_k - 1),
                    seq.seqlen_k,
                    seq,
                    aux,
                )
                l_val = lse if const_expr(dq) else l_reg[j]
                s[j] = cute.math.exp2(s[j] * factor - l_val, fastmath=True) if keep else Float32(0)

    @cute.jit
    def _pack(self, values):
        out = cute.make_rmem_tensor(self.n // 4, self.dtype)
        out.store(
            cute.make_tensor(values.iterator, cute.make_layout(self.n // 4)).load().to(self.dtype)
        )
        return out

    @cute.jit
    def _store_panel(self, panel, row, local_col, values):
        width = self.n // 4
        cute.autovec_copy(
            values, cute.local_tile(panel[row, None], (width,), (local_col // width,))
        )

    @cute.jit
    def _pointwise_ds(
        self,
        dq: cutlass.Constexpr,
        prob,
        raw,
        dp,
        row,
        col,
        owner,
        streamed,
        batch,
        head,
        seq,
        dpsum,
        scale,
        aux,
    ):
        width = self.n // 4
        for j in cutlass.range_constexpr(width):
            d_val = dpsum if const_expr(dq) else dpsum[col + j]
            dp[j] = prob[j] * (dp[j] - d_val)
        if const_expr(self.score_mod is not None):
            idx = cute.domain_offset(
                (owner + row, streamed + col), cute.make_identity_tensor((1, width))
            )
            divs = (
                (
                    cute.fast_divmod_create_divisor_v2(seq.seqlen_q),
                    cute.fast_divmod_create_divisor_v2(seq.seqlen_k),
                )
                if const_expr(aux.tensors is not None)
                else None
            )
            apply_score_mod_bwd_inner(
                dp,
                raw,
                idx,
                self.score_mod_bwd,
                batch,
                head,
                scale,
                self.score_vec,
                Float32,
                aux,
                divs,
                seq,
                constant_q_idx=None,
                transpose_indices=not dq,
            )
            for j in cutlass.range_constexpr(width):
                dp[j] = dp[j] if prob[j] != 0.0 else Float32(0)

    @cute.jit
    def _store(self, dq: cutlass.Constexpr, ptr, out, batch, head, row, offset, scale, empty, size):
        tid = cute.arch.thread_idx()[0]
        if const_expr(cute.rank(out) == 4):
            dst = out[row, None, head, batch]
        else:
            dst = out[offset + row, None, head]
        for j in cutlass.range_constexpr(2):
            for part in cutlass.range_constexpr(2):
                base = (tid // 128) * 64 + part * 32
                bank = self._bank(ptr + j * 128 + base, 32)
                vals = self._read(bank)
                if empty:
                    vals.fill(0.0)
                converted = cute.make_rmem_tensor(32, self.dtype)
                converted.store(
                    (cute.make_tensor(vals.iterator, cute.make_layout(32)).load() * scale).to(
                        self.dtype
                    )
                )
                if const_expr(dq):
                    stripe = 2 * j + tid // 128
                    start = stripe * 128 + ((tid % 128) // 64) * 64 + part * 32
                else:
                    start = j * 256 + ((tid % 128) // 64) * 128 + base
                tile = cute.local_tile(dst, (32,), (start // 32,))
                if row < size:
                    cute.autovec_copy(converted, tile)

    @cute.kernel
    def kernel(
        self,
        dq: cutlass.Constexpr,
        score: cute.TiledMma,
        grad: cute.TiledMma,
        cluster: cute.Layout,
        Storage: cutlass.Constexpr[Callable],
        atoms,
        maps,
        layouts,
        sources,
        outputs,
        lse,
        dpsum,
        scale: Float32,
        len_q: Int32,
        len_k: Int32,
        cu_q,
        cu_k,
        used_q,
        used_k,
        left,
        right,
        aux: AuxData,
        workspace,
    ):
        storage = SmemAllocator().allocate(Storage)
        tid = cute.arch.thread_idx()[0]
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        parts, ring_slots, _, h_panel, _ = self._schedule_params(dq)
        elem_bytes = self.dtype.width // 8
        tx_slot = self.n * h_panel * elem_bytes

        one_warp = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        two_ctas = pipeline.CooperativeGroup(pipeline.Agent.Thread, 2)
        pipeline_ring = replace(
            pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.ring_mbar.data_ptr(),
                num_stages=ring_slots,
                producer_group=one_warp,
                consumer_group=one_warp,
                tx_count=tx_slot,
                cta_layout_vmnk=cluster,
                defer_sync=True,
            ),
            producer_mask=Int32(3),
            consumer_mask=Int32(3),
        )
        pipeline_ds = replace(
            fa_pipeline.PipelineAsyncUmma.create(
                barrier_storage=storage.ds_mbar.data_ptr(),
                num_stages=1,
                producer_group=two_ctas,
                consumer_group=one_warp,
                cta_layout_vmnk=cluster,
                defer_sync=True,
            ),
            producer_mask=Int32(0),
            consumer_mask=Int32(3),
        )
        pipeline_p = None
        pipeline_park = None
        if const_expr(not dq):
            pipeline_p = replace(
                fa_pipeline.PipelineAsyncUmma.create(
                    barrier_storage=storage.p_mbar.data_ptr(),
                    num_stages=1,
                    producer_group=two_ctas,
                    consumer_group=one_warp,
                    cta_layout_vmnk=cluster,
                    defer_sync=True,
                ),
                producer_mask=Int32(0),
                consumer_mask=Int32(3),
            )
            pipeline_park = replace(
                fa_pipeline.PipelineAsyncUmma.create(
                    barrier_storage=storage.park_mbar.data_ptr(),
                    num_stages=1,
                    producer_group=two_ctas,
                    consumer_group=one_warp,
                    cta_layout_vmnk=cluster,
                    defer_sync=True,
                ),
                producer_mask=Int32(0),
                consumer_mask=Int32(3),
            )

        owner_mbars = storage.owner_mbar.data_ptr()
        s_mbars = storage.s_mbar.data_ptr()
        dp_mbars = storage.dp_mbar.data_ptr()
        g_mbar = storage.g_mbar.ptr
        if tid == 0:
            for i in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(owner_mbars + i, 1)
                cute.arch.mbarrier_init(s_mbars + i, 1)
                cute.arch.mbarrier_init(dp_mbars + i, 1)
            cute.arch.mbarrier_init(g_mbar, 1)

        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=1,
            num_threads=cute.arch.WARP_SIZE * 9,
        )
        consumer_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=cute.arch.WARP_SIZE * 8,
        )
        allocator = TmemAllocator(
            storage.addr.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.MMA_WARP,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.free.ptr,
        )
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster, is_relaxed=True)

        a_staged, b_staged, bt_staged, p_staged = layouts
        sa = storage.a.get_tensor(a_staged.outer, swizzle=a_staged.inner)
        sb = storage.b.get_tensor(a_staged.outer, swizzle=a_staged.inner)
        sx = storage.x.get_tensor(b_staged.outer, swizzle=b_staged.inner)
        bt = storage.x.get_tensor(bt_staged.outer, swizzle=bt_staged.inner)
        sds = storage.ds.get_tensor(p_staged.outer, swizzle=p_staged.inner)
        sp = (
            storage.p.get_tensor(p_staged.outer, swizzle=p_staged.inner)
            if const_expr(not dq)
            else None
        )

        pipeline.pipeline_init_wait(cluster_shape_mn=cluster)

        # Control warpgroup (warps 8..11) donates registers immediately (2 * 232 + 40 = 504).
        if warp >= 8:
            cute.arch.setmaxregister_decrease(self.CONTROL_REGS)
            if warp == self.LOAD_WARP:
                (
                    head,
                    batch,
                    block,
                    size,
                    other_size,
                    offset,
                    other_offset,
                    first,
                    count,
                    steps,
                ) = self._work_info(dq, len_q, len_k, cu_q, cu_k, used_q, used_k, left, right, aux)
                if steps > 0:
                    desc = self._descriptors(
                        sources, atoms, workspace, offset + size, other_offset + other_size
                    )
                    thr_score = score.get_slice(rank)
                    thr_grad = grad.get_slice(rank)
                    if rank == 0:
                        with cute.arch.elect_one():
                            for i in cutlass.range_constexpr(2):
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    owner_mbars + i, 2 * 64 * 512 * elem_bytes
                                )
                    ring_prod = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, ring_slots
                    )
                    if const_expr(dq):
                        h_kv = head // self.ratio
                        for i in cutlass.range_constexpr(2):
                            for s in cutlass.range_constexpr(parts):
                                self._load_panel(
                                    True,
                                    "owner",
                                    atoms[i],
                                    maps[i],
                                    desc[i],
                                    (sa, sb)[i][None, None, None, s],
                                    thr_score,
                                    head,
                                    batch,
                                    offset,
                                    block,
                                    s,
                                    owner_mbars + i,
                                )
                            ring_prod = self._load_product(
                                True,
                                "score",
                                atoms[2 + i],
                                maps[2 + i],
                                desc[2 + i],
                                sx,
                                thr_score,
                                h_kv,
                                batch,
                                other_offset,
                                first,
                                pipeline_ring,
                                ring_prod,
                            )
                        for t in cutlass.range(steps, unroll=1):
                            sb_idx = first + t
                            if t + 1 < steps:
                                for i in cutlass.range_constexpr(2):
                                    ring_prod = self._load_product(
                                        True,
                                        "score",
                                        atoms[2 + i],
                                        maps[2 + i],
                                        desc[2 + i],
                                        sx,
                                        thr_score,
                                        h_kv,
                                        batch,
                                        other_offset,
                                        sb_idx + 1,
                                        pipeline_ring,
                                        ring_prod,
                                    )
                            ring_prod = self._load_product(
                                True,
                                "grad",
                                atoms[4],
                                maps[4],
                                desc[4],
                                bt,
                                thr_grad,
                                h_kv,
                                batch,
                                other_offset,
                                sb_idx,
                                pipeline_ring,
                                ring_prod,
                            )
                    else:
                        for i in cutlass.range_constexpr(2):
                            for s in cutlass.range_constexpr(parts):
                                self._load_panel(
                                    False,
                                    "owner",
                                    atoms[i],
                                    maps[i],
                                    desc[i],
                                    (sa, sb)[i][None, None, None, s],
                                    thr_score,
                                    head,
                                    batch,
                                    offset,
                                    block,
                                    s,
                                    owner_mbars + i,
                                )
                        for t in cutlass.range(steps, unroll=1):
                            hq, sb_idx = self.dkv_schedule.query_tile(
                                head, self.ratio, first, count, t
                            )
                            for i in cutlass.range_constexpr(2):
                                ring_prod = self._load_product(
                                    False,
                                    "score",
                                    atoms[2 + i],
                                    maps[2 + i],
                                    desc[2 + i],
                                    sx,
                                    thr_score,
                                    hq,
                                    batch,
                                    other_offset,
                                    sb_idx,
                                    pipeline_ring,
                                    ring_prod,
                                )
                            for g in (5, 4):
                                ring_prod = self._load_product(
                                    False,
                                    "grad",
                                    atoms[g],
                                    maps[g],
                                    desc[g],
                                    bt,
                                    thr_grad,
                                    hq,
                                    batch,
                                    other_offset,
                                    sb_idx,
                                    pipeline_ring,
                                    ring_prod,
                                )
                    pipeline_ring.producer_tail(ring_prod)
            elif warp == self.MMA_WARP:
                _, _, _, _, _, _, _, _, _, steps = self._work_info(
                    dq, len_q, len_k, cu_q, cu_k, used_q, used_k, left, right, aux
                )
                allocator.allocate(512)
                allocator.wait_for_alloc()
                ptr = allocator.retrieve_ptr(Float32)
                if rank == 0 and steps > 0:
                    ring_cons = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, ring_slots
                    )
                    w_half = self.n // 2
                    if const_expr(dq):
                        for i in cutlass.range_constexpr(2):
                            self._wait_umma(owner_mbars + i, Int32(0))
                            ring_cons = self._mma_score(
                                True,
                                score,
                                self._bank(ptr + 256 + i * w_half, w_half),
                                (sa, sb)[i],
                                sx,
                                (s_mbars, dp_mbars)[i] + 0,
                                pipeline_ring,
                                ring_cons,
                            )
                        for t in cutlass.range(steps, unroll=1):
                            if t + 1 < steps:
                                odd = (t + 1) & 1
                                for i in cutlass.range_constexpr(2):
                                    ring_cons = self._mma_score(
                                        True,
                                        score,
                                        self._bank(ptr + 256 + odd * self.n + i * w_half, w_half),
                                        (sa, sb)[i],
                                        sx,
                                        (s_mbars, dp_mbars)[i] + odd,
                                        pipeline_ring,
                                        ring_cons,
                                    )
                            self._wait_consumers(pipeline_ds, t & 1)
                            ring_cons = self._mma_grad(
                                True,
                                grad,
                                ptr,
                                sds,
                                bt,
                                t == 0,
                                g_mbar,
                                pipeline_ring,
                                ring_cons,
                            )
                    else:
                        for i in cutlass.range_constexpr(2):
                            self._wait_umma(owner_mbars + i, Int32(0))
                        tmp = ptr + 256
                        s_kv_bank = self._bank(tmp, w_half)
                        dp_kv_bank = self._bank(tmp + w_half, w_half)
                        for t in cutlass.range(steps, unroll=1):
                            phase = t & 1
                            self._wait_consumers(pipeline_park, phase)
                            ring_cons = self._mma_score(
                                False,
                                score,
                                s_kv_bank,
                                sa,
                                sx,
                                s_mbars + 0,
                                pipeline_ring,
                                ring_cons,
                            )
                            ring_cons = self._mma_score(
                                False,
                                score,
                                dp_kv_bank,
                                sb,
                                sx,
                                dp_mbars + 0,
                                pipeline_ring,
                                ring_cons,
                            )
                            self._wait_consumers(pipeline_p, phase)
                            ring_cons = self._mma_grad(
                                False,
                                grad,
                                ptr,
                                sp,
                                bt,
                                t == 0,
                                None,
                                pipeline_ring,
                                ring_cons,
                            )
                            self._wait_consumers(pipeline_ds, phase)
                            ring_cons = self._mma_grad(
                                False,
                                grad,
                                ptr + 256,
                                sds,
                                bt,
                                t == 0,
                                g_mbar,
                                pipeline_ring,
                                ring_cons,
                                s_mbars + 1,
                            )
                allocator.relinquish_alloc_permit()
                tmem_alloc_barrier.arrive_and_wait()
                allocator.free(ptr)
        else:
            cute.arch.setmaxregister_increase(self.CONSUMER_REGS)
            head, batch, block, _, _, _, _, first, count, steps = self._work_info(
                dq, len_q, len_k, cu_q, cu_k, used_q, used_k, left, right, aux
            )
            seq = SeqlenInfoQK.create(
                batch, len_q, len_k, cu_q, cu_k, used_q, used_k, tile_m=self.n
            )
            size = seq.seqlen_q if const_expr(dq) else seq.seqlen_k
            offset = seq.offset_q if const_expr(dq) else seq.offset_k
            allocator.wait_for_alloc()
            ptr = allocator.retrieve_ptr(Float32)

            wg = tid // 128
            w_half = self.n // 2
            w_quarter = self.n // 4
            owner_base = block * 128
            owner = owner_base + rank * 64
            row = tid % 64
            panel_h = (tid % 128) // 64
            local_col = wg * w_quarter
            col = panel_h * w_half + local_col

            logical_panel = cute.make_ordered_layout((64, self.k_panel), order=(0, 1))
            ds_panel = cute.composition(sds[None, None, None, panel_h], logical_panel)
            p_panel = (
                cute.composition(sp[None, None, None, panel_h], logical_panel)
                if const_expr(not dq)
                else None
            )

            if const_expr(dq):
                l, d = Float32(0), Float32(0)
                qr = owner + row
                if qr < size:
                    if const_expr(seq.has_cu_seqlens_q):
                        l = lse[head, seq.padded_offset_q + qr]
                        d = dpsum[head, seq.padded_offset_q + qr]
                    else:
                        l = lse[batch, head, qr]
                        d = dpsum[batch, head, qr]
            else:
                stats = storage.stats.get_tensor(cute.make_layout((self.n, 2)))
                l, d = stats[None, 0], stats[None, 1]

            if steps > 0:
                if const_expr(dq):
                    for t in cutlass.range(steps, unroll=1):
                        sb_idx = first + t
                        streamed = sb_idx * self.n
                        self._wait_umma(s_mbars + (t & 1), (t >> 1) & 1)
                        s_sub = self._bank(ptr + 256 + (t & 1) * self.n + wg * w_quarter, w_quarter)
                        prob = self._read(s_sub)
                        raw = (
                            cute.make_rmem_tensor_like(prob)
                            if const_expr(self.score_mod is not None)
                            else None
                        )
                        self._pointwise_prob(
                            True,
                            prob,
                            raw,
                            row,
                            col,
                            owner,
                            owner_base,
                            streamed,
                            batch,
                            head,
                            seq,
                            l,
                            scale,
                            left,
                            right,
                            aux,
                        )
                        self._wait_umma(dp_mbars + (t & 1), (t >> 1) & 1)
                        dp_sub = self._bank(
                            ptr + 256 + (t & 1) * self.n + w_half + wg * w_quarter, w_quarter
                        )
                        dp = self._read(dp_sub)
                        self._pointwise_ds(
                            True,
                            prob,
                            raw,
                            dp,
                            row,
                            col,
                            owner,
                            streamed,
                            batch,
                            head,
                            seq,
                            d,
                            scale,
                            aux,
                        )
                        packed_ds = self._pack(dp)
                        if t > 0:
                            self._wait_umma(g_mbar, (t - 1) & 1)
                        self._store_panel(ds_panel, row, local_col, packed_ds)
                        self._publish_consumers(pipeline_ds, consumer_barrier, True)
                    self._wait_umma(g_mbar, (steps - 1) & 1)
                else:
                    tmp = ptr + 256
                    lo_bank = self._bank(tmp + wg * w_quarter, w_quarter)
                    hi_bank = self._bank(tmp + w_half + wg * w_quarter, w_quarter)
                    for t in cutlass.range(steps, unroll=1):
                        # Barrier phases follow t even when the Q blocks run backwards.
                        hq, sb_idx = self.dkv_schedule.query_tile(head, self.ratio, first, count, t)
                        streamed = sb_idx * self.n
                        if tid < self.n:
                            q_safe = cutlass.min(streamed + tid, seq.seqlen_q - 1)
                            if const_expr(seq.has_cu_seqlens_q):
                                l[tid] = lse[hq, seq.padded_offset_q + q_safe]
                                d[tid] = dpsum[hq, seq.padded_offset_q + q_safe]
                            else:
                                l[tid] = lse[batch, hq, q_safe]
                                d[tid] = dpsum[batch, hq, q_safe]
                        if t > 0:
                            self._wait_umma(s_mbars + 1, (t - 1) & 1)
                        lo = self._make_frag(lo_bank)
                        hi = self._make_frag(hi_bank)
                        if t > 0:
                            self._read_into(lo_bank, lo)
                            self._read_into(hi_bank, hi)
                        self._publish_consumers(pipeline_park, consumer_barrier, False)
                        if t > 0:
                            self._wait_umma(g_mbar, (t - 1) & 1)

                        self._wait_umma(s_mbars + 0, t & 1)
                        prob = self._read(lo_bank)
                        if t > 0:
                            self._restore(lo_bank, lo)
                        raw = (
                            cute.make_rmem_tensor_like(prob)
                            if const_expr(self.score_mod is not None)
                            else None
                        )
                        self._pointwise_prob(
                            False,
                            prob,
                            raw,
                            row,
                            col,
                            owner,
                            owner_base,
                            streamed,
                            batch,
                            hq,
                            seq,
                            l,
                            scale,
                            left,
                            right,
                            aux,
                        )
                        self._store_panel(p_panel, row, local_col, self._pack(prob))
                        self._publish_consumers(pipeline_p, consumer_barrier, True)

                        self._wait_umma(dp_mbars + 0, t & 1)
                        dp = self._read(hi_bank)
                        if t > 0:
                            self._restore(hi_bank, hi)
                        self._pointwise_ds(
                            False,
                            prob,
                            raw,
                            dp,
                            row,
                            col,
                            owner,
                            streamed,
                            batch,
                            hq,
                            seq,
                            d,
                            scale,
                            aux,
                        )
                        self._store_panel(ds_panel, row, local_col, self._pack(dp))
                        self._publish_consumers(pipeline_ds, consumer_barrier, True)
                    self._wait_umma(s_mbars + 1, (steps - 1) & 1)
                    self._wait_umma(g_mbar, (steps - 1) & 1)

            self._store(
                dq,
                ptr if const_expr(dq) else ptr + 256,
                outputs[0],
                batch,
                head,
                owner + row,
                offset,
                scale,
                steps == 0,
                size,
            )
            if const_expr(not dq):
                self._store(
                    False,
                    ptr,
                    outputs[1],
                    batch,
                    head,
                    owner + row,
                    offset,
                    Float32(1),
                    steps == 0,
                    size,
                )
            tmem_alloc_barrier.arrive()
