"""SM100 hd512 split backward, 128 stationary rows per two-CTA cluster.

dQ keeps Q and dO, streaming K and V. dKV keeps K and V, streaming Q and
dO across all query heads of one KV head. Both use the same mainloop with
S and dP transposed for dKV. Recomputing both costs 14D per attended pair
and gives every output a single writer, even for GQA.

All MMAs use Layout B. Each CTA supplies 64 rows of A and N/2 columns of B,
then owns all N columns of 64 rows of C. Each logical gradient takes two
N256 instructions per K step, or 256 TMEM columns. dKV therefore borrows
the last tile_n columns of dK for S and dP, parking them in two warpgroups.
No inter-CTA exchange of scores or global gradient reduction is needed.
"""

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as bw
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, tcgen05
from quack import layout_utils

from flash_attn.cute import copy_utils, utils
from flash_attn.cute.blackwell_helpers import gemm_ptx_w_idx
from flash_attn.cute.compat import SmemAllocator, TmemAllocator
from flash_attn.cute.cute_dsl_utils import assume_tensor_aligned
from flash_attn.cute.flash_fwd_decode_sm100 import mask_mod_keep
from flash_attn.cute.seqlen_info import SeqlenInfoQK
from flash_attn.cute.softmax import apply_score_mod_bwd_inner, apply_score_mod_inner
from flash_attn.cute.tensormap_utils import acquire_tensormap, bound_rows, cta_tensormap_slot
from flash_attn.cute.utils import AuxData


class FlashAttentionBackwardHd512Sm100:
    def __init__(self, tile_n, ratio, causal, score_mod, score_mod_bwd, mask_mod, prefix_idx):
        self.n = tile_n
        self.ratio = ratio
        self.causal = causal
        self.score_mod = score_mod
        self.score_mod_bwd = score_mod_bwd
        self.mask_mod = mask_mod
        self.prefix_idx = prefix_idx
        self.mask_vec = getattr(mask_mod, "__vec_size__", 1)
        self.score_vec = getattr(score_mod, "__vec_size__", 1)
        self.score_shape = (128, self.n, 512)
        self.grad_shape = (128, 256, self.n)
        self.group = tcgen05.CtaGroup.TWO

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
        score = bw.make_trivial_tiled_mma(
            self.dtype, self.dtype, major.K, major.K, Float32, self.group, self.score_shape[:2]
        )
        grad = bw.make_trivial_tiled_mma(
            self.dtype, self.dtype, major.K, major.MN, Float32, self.group, self.grad_shape[:2]
        )
        self.a_layout = cute.select(
            bw.make_smem_layout_a(score, self.score_shape, self.dtype, 1), mode=[0, 1, 2]
        )
        self.b_layout = cute.select(
            bw.make_smem_layout_b(score, self.score_shape, self.dtype, 1), mode=[0, 1, 2]
        )
        self.p_layout = cute.select(
            bw.make_smem_layout_a(grad, self.grad_shape, self.dtype, 1), mode=[0, 1, 2]
        )
        self.bt_layout = cute.select(
            bw.make_smem_layout_b(grad, self.grad_shape, self.dtype, 1), mode=[0, 1, 2]
        )
        assert cute.cosize(self.b_layout) == 2 * cute.cosize(self.bt_layout) == self.n * 256
        assert cute.cosize(self.a_layout) == 64 * 512
        assert cute.cosize(self.p_layout) == 64 * self.n
        cluster = cute.tiled_divide(cute.make_layout((2, 1, 1)), (score.thr_id.shape,))
        op = cpasync.CopyBulkTensorTileG2SOp(self.group)
        for direction in cutlass.range_constexpr(2):
            dq = const_expr(direction == 0)
            A, B = (Q, dO) if const_expr(dq) else (K, V)
            X, Y = (K, V) if const_expr(dq) else (Q, dO)
            outputs = (dQ,) if const_expr(dq) else (dK, dV)
            trans = [1, 0, 2, 3] if const_expr(cute.rank(X) == 4) else [1, 0, 2]
            # Gradient GEMMs reduce over *all* streamed rows. Each CTA reloads
            # its half of each N256 feature stripe through a transposed view.
            Xt = layout_utils.select(X, mode=trans)
            sources = (A, B, X, Y, Xt)
            if const_expr(not dq):
                sources = sources + (layout_utils.select(Y, mode=trans),)
            pairs = []
            for i in cutlass.range_constexpr(len(sources)):
                if const_expr(i < 2):
                    pair = cute.nvgpu.make_tiled_tma_atom_A(
                        op, sources[i], self.a_layout, self.score_shape, score, cluster.shape
                    )
                elif const_expr(i < 4):
                    pair = cute.nvgpu.make_tiled_tma_atom_B(
                        op, sources[i], self.b_layout, self.score_shape, score, cluster.shape
                    )
                else:
                    pair = cute.nvgpu.make_tiled_tma_atom_B(
                        op, sources[i], self.bt_layout, self.grad_shape, grad, cluster.shape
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
            self.kernel(
                dq,
                score,
                grad,
                atoms,
                maps,
                (self.a_layout, self.b_layout, self.bt_layout, self.p_layout),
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
                block=[256, 1, 1],
                cluster=(2, 1, 1),
                stream=stream,
                min_blocks_per_mp=1,
            )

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
                prefix = aux.tensors[self.prefix_idx][batch]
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
    def _descriptors(self, sources, atoms, workspace, owner_end, stream_end):
        desc = []
        for i in cutlass.range_constexpr(len(atoms)):
            if const_expr(workspace is not None):
                manager, ptr, generic = cta_tensormap_slot(workspace[None, i, None])
                if cute.arch.warp_idx() == 0:
                    bounded = bound_rows(
                        sources[i],
                        owner_end if const_expr(i < 2) else stream_end,
                        mode=1 if const_expr(i >= 4) else 0,
                    )
                    manager.init_tensormap_from_atom(atoms[i], ptr, 0)
                    manager.fence_tensormap_initialization()
                    manager.update_tensormap((bounded,), (atoms[i],), (ptr,), 0, (None,))
                    acquire_tensormap(manager, ptr)
                desc.append(generic)
            else:
                desc.append(None)
        return tuple(desc)

    @cute.jit
    def _load(
        self,
        atom,
        src,
        desc,
        smem,
        mma,
        head,
        batch,
        offset,
        block,
        barrier,
        owner: cutlass.Constexpr,
        stripe: cutlass.Constexpr = None,
    ):
        if const_expr(cute.rank(src) == 4):
            matrix = src[None, None, head, batch]
        else:
            origin = (offset, 0) if const_expr(stripe is None) else (0, offset)
            matrix = cute.domain_offset(origin, src[None, None, head])
        if const_expr(owner):
            tile = mma.partition_A(cute.local_tile(matrix, (128, 512), (block, 0)))
        elif const_expr(stripe is None):
            tile = mma.partition_B(cute.local_tile(matrix, (self.n, 512), (block, 0)))
        else:
            tile = mma.partition_B(cute.local_tile(matrix, (256, self.n), (stripe, block)))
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
    def _sync(self):
        cute.arch.inline_ptx("tcgen05.fence::before_thread_sync;", read_only_args=[])
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;", read_only_args=[])

    @cute.jit
    def _stream(
        self,
        is_grad: cutlass.Constexpr,
        mma,
        b,
        atom,
        src,
        desc,
        batch,
        head,
        offset,
        block,
        load_bar,
        rank,
    ):
        # Both CTA-group TMA transactions complete against rank zero's mbarrier.
        # The multicast commit releases both readers of the aliased B slot.
        if cute.arch.warp_idx() == 0:
            if rank == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(load_bar, self.n * 512 * 2)
            thr = mma.get_slice(rank)
            if const_expr(is_grad):
                for j in cutlass.range_constexpr(2):
                    self._load(
                        atom, src, desc, b[j], thr, head, batch, offset, block, load_bar, False, j
                    )
            else:
                self._load(atom, src, desc, b, thr, head, batch, offset, block, load_bar, False)

    @cute.jit
    def _product(
        self, is_grad: cutlass.Constexpr, mma, a, b, acc, zero, load_bar, mma_bar, phase, rank
    ):
        if cute.arch.warp_idx() == 0 and rank == 0:
            cute.arch.mbarrier_wait(load_bar, phase ^ 1)
            cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;", read_only_args=[])
            if const_expr(is_grad):
                for j in cutlass.range_constexpr(2):
                    self._issue(mma, acc[j], a, b[j], zero)
            else:
                self._issue(mma, acc, a, b, True)
            with cute.arch.elect_one():
                tcgen05.commit(mma_bar, 3, self.group)
        cute.arch.mbarrier_wait(mma_bar, phase)
        cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;", read_only_args=[])
        # A warp cannot rearm the single-stage barrier before every local
        # waiter has left the previous phase.
        cute.arch.sync_threads()

    @staticmethod
    def _bank(ptr, width):
        # Physical TMEM view. A warp accesses the same 32 lanes in either WG.
        return cute.make_tensor(ptr, cute.make_layout((128, width), stride=(65536, 1)))

    @cute.jit
    def _read(self, bank):
        width = cute.size(bank, mode=[1])
        atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(width)), Float32)
        copy = tcgen05.make_tmem_copy(atom, bank).get_slice(cute.arch.thread_idx()[0] % 128)
        src = copy.partition_S(bank)
        coords = copy.partition_D(cute.make_identity_tensor(bank.shape))
        assert cute.size(coords) == width
        result = cute.make_rmem_tensor(coords.shape, Float32)
        cute.copy(copy, src, result)
        cute.arch.fence_view_async_tmem_load()
        return result

    @cute.jit
    def _restore(self, bank, values):
        atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(self.n // 2)), Float32
        )
        copy = tcgen05.make_tmem_copy(atom, bank).get_slice(cute.arch.thread_idx()[0] % 128)
        cute.copy(copy, values, copy.partition_D(bank))
        cute.arch.fence_view_async_tmem_store()

    @cute.jit
    def _pointwise(
        self,
        dq: cutlass.Constexpr,
        s,
        dp,
        p,
        ds,
        row,
        col,
        owner,
        streamed,
        batch,
        head,
        seq,
        lse,
        dpsum,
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
            raw = cute.make_rmem_tensor_like(s)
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
        for j in cutlass.range_constexpr(width):
            a, b = idx[j]
            q, k = (a, b) if const_expr(dq) else (b, a)
            keep = (q < seq.seqlen_q) & (k < seq.seqlen_k)
            if const_expr(self.mask_mod is not None):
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
            else:
                center = q + (seq.seqlen_k - seq.seqlen_q)
                if const_expr(self.causal):
                    keep = keep & (k <= center)
                if const_expr(left is not None):
                    keep = keep & (k >= center - left)
                if const_expr(right is not None):
                    keep = keep & (k <= center + right)
            if const_expr(dq):
                l, d = lse, dpsum
            else:
                l, d = lse[col + j], dpsum[col + j]
            prob = cute.math.exp2(s[j] * factor - l, fastmath=True) if keep else Float32(0)
            if const_expr(not dq):
                p[row, col + j] = prob.to(self.dtype)
            dp[j] = prob * (dp[j] - d)
            if const_expr(self.score_mod is not None):
                s[j] = prob
        if const_expr(self.score_mod is not None):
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
            # A singular callback derivative can turn a masked zero into NaN.
            # Re-mask *after* the chain rule, before dS enters either MMA.
            if const_expr(self.score_mod is not None):
                dp[j] = dp[j] if s[j] != 0.0 else Float32(0)
            ds[row, col + j] = dp[j].to(self.dtype)

    @cute.jit
    def _store(self, ptr, out, batch, head, row, offset, scale, empty, size):
        # Each WG drains 64 of the 128 physical columns per instruction.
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
        data = cute.struct.Align[cute.struct.MemRange[self.dtype, 64 * 512], 1024]
        slot = cute.struct.Align[cute.struct.MemRange[self.dtype, self.n * 256], 1024]
        prob = cute.struct.Align[cute.struct.MemRange[self.dtype, self.n * 64], 1024]
        p_size = 0 if const_expr(dq) else self.n * 64

        @cute.struct
        class Storage:
            load: Int64
            mma: Int64
            free: Int64
            addr: Int32
            stats: cute.struct.MemRange[Float32, 2 * self.n]
            a: data
            b: data
            x: slot
            ds: prob
            p: cute.struct.MemRange[self.dtype, p_size]

        storage = SmemAllocator().allocate(Storage)
        tid = cute.arch.thread_idx()[0]
        wg = tid // 128
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        x, head, _ = cute.arch.block_idx()
        cu = cu_q if const_expr(dq) else cu_k
        length = len_q if const_expr(dq) else len_k
        batch, block = self._tile(x // 2, length, cu)
        seq = SeqlenInfoQK.create(batch, len_q, len_k, cu_q, cu_k, used_q, used_k, tile_m=self.n)
        size = seq.seqlen_q if const_expr(dq) else seq.seqlen_k
        other_size = seq.seqlen_k if const_expr(dq) else seq.seqlen_q
        offset = seq.offset_q if const_expr(dq) else seq.offset_k
        other_offset = seq.offset_k if const_expr(dq) else seq.offset_q
        desc = self._descriptors(
            sources, atoms, workspace, offset + size, other_offset + other_size
        )
        load_bar, mma_bar = storage.load.ptr, storage.mma.ptr
        if tid == 0:
            cute.arch.mbarrier_init(load_bar, 1)
            cute.arch.mbarrier_init(mma_bar, 1)
        allocator = TmemAllocator(
            storage.addr.ptr,
            barrier_for_retrieve=cutlass.pipeline.NamedBarrier(barrier_id=1, num_threads=256),
            allocator_warp_id=0,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.free.ptr,
        )
        cute.arch.mbarrier_init_fence()
        self._sync()
        allocator.allocate(512)
        allocator.wait_for_alloc()
        ptr = allocator.retrieve_ptr(Float32)
        allocator.relinquish_alloc_permit()

        a_layout, b_layout, bt_layout, p_layout = layouts
        sa = storage.a.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sb = storage.b.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sx = storage.x.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        bt = tuple(
            cute.make_tensor(
                cute.recast_ptr(sx.iterator + j * cute.cosize(bt_layout), bt_layout.inner),
                bt_layout.outer,
            )
            for j in range(2)
        )
        sds = storage.ds.get_tensor(p_layout.outer, swizzle=p_layout.inner)
        logical = cute.make_ordered_layout((64, self.n), order=(0, 1))
        ds = cute.composition(sds, logical)
        if const_expr(not dq):
            sp = storage.p.get_tensor(p_layout.outer, swizzle=p_layout.inner)
            p = cute.composition(sp, logical)
        else:
            p = None

        owner = block * 128 + rank * 64
        row, col = tid % 64, ((tid % 128) // 64) * (self.n // 2) + wg * (self.n // 4)
        first, count = self._bounds(dq, block * 128, seq, batch, left, right, aux)
        steps = count if const_expr(dq) else count * self.ratio
        if block * 128 >= size:
            steps = Int32(0)
        # The two row statistics are stationary scalars in dQ. In dKV
        # every key row uses the same streamed statistics. Load each once
        # per CTA, then broadcast from shared memory after the first sync.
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
            if cute.arch.warp_idx() == 0:
                if rank == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(load_bar, 2 * 128 * 512 * 2)
                for i in cutlass.range_constexpr(2):
                    self._load(
                        atoms[i],
                        maps[i],
                        desc[i],
                        (sa, sb)[i],
                        score.get_slice(rank),
                        head,
                        batch,
                        offset,
                        block,
                        load_bar,
                        True,
                    )
                if rank == 0:
                    cute.arch.mbarrier_wait(load_bar, 0)
            self._sync()
            tmp = ptr + (256 if const_expr(dq) else 512 - self.n)
            s_bank = self._bank(tmp, self.n // 2)
            dp_bank = self._bank(tmp + self.n // 2, self.n // 2)
            parked = self._bank(tmp + wg * (self.n // 2), self.n // 2)
            # dV occupies [0,256), dK [256,512). The last 64/128 physical
            # columns are restored before the second dK N256 instruction.
            for step in cutlass.range(steps, unroll=1):
                h = head // self.ratio if const_expr(dq) else head * self.ratio + step // count
                hq = head if const_expr(dq) else h
                stream_block = first + (step if const_expr(dq) else step % count)
                phase = step % 2 if const_expr(dq) else Int32(0)
                if const_expr(not dq):
                    if tid < self.n:
                        # Preprocess fills the tail of every live query tile.
                        q_stream = stream_block * self.n + tid
                        if const_expr(seq.has_cu_seqlens_q):
                            l[tid] = lse[hq, seq.padded_offset_q + q_stream]
                            d[tid] = dpsum[hq, seq.padded_offset_q + q_stream]
                        else:
                            l[tid] = lse[batch, hq, q_stream]
                            d[tid] = dpsum[batch, hq, q_stream]
                    tail = self._read(parked)
                    self._sync()
                for i in cutlass.range_constexpr(2):
                    self._stream(
                        False,
                        score,
                        sx,
                        atoms[2 + i],
                        maps[2 + i],
                        desc[2 + i],
                        batch,
                        h,
                        other_offset,
                        stream_block,
                        load_bar,
                        rank,
                    )
                    self._product(
                        False,
                        score,
                        (sa, sb)[i],
                        sx,
                        (s_bank, dp_bank)[i],
                        True,
                        load_bar,
                        mma_bar,
                        phase ^ i,
                        rank,
                    )

                # The dP commit released the B slot. Overlap the first gradient
                # operand load with the TMEM reads and the P/dS computation.
                first_grad = const_expr(4 if dq else 5)
                self._stream(
                    True,
                    grad,
                    bt,
                    atoms[first_grad],
                    maps[first_grad],
                    desc[first_grad],
                    batch,
                    h,
                    other_offset,
                    stream_block,
                    load_bar,
                    rank,
                )
                s = self._read(self._bank(tmp + wg * (self.n // 4), self.n // 4))
                dp = self._read(self._bank(tmp + self.n // 2 + wg * (self.n // 4), self.n // 4))
                if const_expr(not dq):
                    self._sync()
                    self._restore(parked, tail)
                self._pointwise(
                    dq,
                    s,
                    dp,
                    p,
                    ds,
                    row,
                    col,
                    owner,
                    stream_block * self.n,
                    batch,
                    hq,
                    seq,
                    l,
                    d,
                    scale,
                    left,
                    right,
                    aux,
                )
                cute.arch.fence_view_async_shared()
                self._sync()
                if const_expr(not dq):
                    dv_acc = tuple(self._bank(ptr + j * 128, 128) for j in range(2))
                    self._product(
                        True, grad, sp, bt, dv_acc, step == 0, load_bar, mma_bar, phase, rank
                    )
                    self._stream(
                        True,
                        grad,
                        bt,
                        atoms[4],
                        maps[4],
                        desc[4],
                        batch,
                        h,
                        other_offset,
                        stream_block,
                        load_bar,
                        rank,
                    )
                dk_ptr = ptr if const_expr(dq) else ptr + 256
                acc = tuple(self._bank(dk_ptr + j * 128, 128) for j in range(2))
                self._product(
                    True,
                    grad,
                    sds,
                    bt,
                    acc,
                    step == 0,
                    load_bar,
                    mma_bar,
                    phase if const_expr(dq) else phase ^ 1,
                    rank,
                )

        self._store(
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
                ptr, outputs[1], batch, head, owner + row, offset, Float32(1), steps == 0, size
            )
        self._sync()
        allocator.free(ptr)
