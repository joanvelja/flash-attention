"""Hopper D512. Compare both PV halves and the shared normalization to FP32."""

import itertools
import math
import os

import cutlass
import cutlass.cute as cute
import pytest
import torch

from flash_attn.cute import flash_attn_func, flash_attn_varlen_func, interface, utils
from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
from flash_attn.cute.config import BwdConfig, FwdHeuristicInputs, select_fwd_config
from flash_attn.cute.interface import _flash_attn_bwd
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="Hopper only",
)
FAKE = os.getenv("FLASH_ATTENTION_FAKE_TENSOR", "0") == "1"


@cute.jit
def mm_prefix(b, h, q, k, seqlen_info, aux_tensors):
    # The last Q tile includes padding even on interior K blocks.
    end = utils.scalar_to_ssa(aux_tensors[0][q[0]], cutlass.Int32)
    return (k <= q) | (k < end)


@cute.jit
def _score(score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
    return score * 0.625


def _kwargs(mode, length):
    if mode == "local":
        return dict(window_size=(29, 7))
    if mode == "causal":
        return dict(causal=True)
    if mode == "prefix":
        end = torch.full((length,), 49, device="cuda", dtype=torch.int32)
        return dict(mask_mod=mm_prefix, causal=True, aux_tensors=[end])
    if mode == "softcap":
        return dict(softcap=1.5)
    if mode == "score":
        return dict(score_mod=_score)
    return {}


def _reference(q, k, v, mode, sink=None):
    m, n = len(q), len(k)
    g = q.shape[1] // k.shape[1]
    k, v = (x.float().repeat_interleave(g, 1).transpose(0, 1) for x in (k, v))
    s = q.float().transpose(0, 1) @ k.transpose(-2, -1) / math.sqrt(512)
    i = torch.arange(m, device=q.device)[:, None]
    j = torch.arange(n, device=q.device)
    if mode == "causal":
        s = s.masked_fill(j > i + n - m, -torch.inf)
    if mode == "local":
        s = s.masked_fill((j < i + n - m - 29) | (j > i + n - m + 7), -torch.inf)
    if mode == "prefix":
        s = s.masked_fill((j > i) & (j >= 49), -torch.inf)
    if mode == "score":
        s = s * 0.625
    if mode == "softcap":
        s = 1.5 * torch.tanh(s / 1.5)
    if sink is not None:
        s = torch.cat([s, sink.float()[:, None, None].expand(-1, m, 1)], -1)
    lse = s.logsumexp(-1)
    p = (s[..., :n] - lse.masked_fill(lse.isneginf(), 0)[..., None]).exp()
    return (p @ v).transpose(0, 1), lse


def _check(out, lse, ref):
    atol = 0.008 if out.dtype == torch.bfloat16 else 0.001
    for x, y in zip(out.float().chunk(2, -1), ref[0].chunk(2, -1)):
        torch.testing.assert_close(x, y, rtol=atol, atol=atol)
    torch.testing.assert_close(lse, ref[1], rtol=2e-5, atol=3e-5)


def _inputs(dtype, g, m=65, n=129, batch=1, kv_heads=2):
    torch.manual_seed(512)
    q = torch.randn(batch, m, kv_heads * g, 512, device="cuda", dtype=dtype)
    k = torch.randn(batch, n, kv_heads, 512, device="cuda", dtype=dtype)
    return q, k, torch.randn_like(k)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("pack", [False, True])
@pytest.mark.parametrize(
    "g,mode",
    [
        (1, "plain"),
        (2, "causal"),
        (3, "prefix"),
        (4, "score"),
        (7, "local"),
        (8, "softcap"),
        (16, "causal"),
    ],
)
@maybe_fake_tensor_mode(FAKE)
def test_forward(dtype, pack, g, mode):
    q, k, v = _inputs(dtype, g)
    out, lse = flash_attn_func(q, k, v, pack_gqa=pack, return_lse=True, **_kwargs(mode, 65))
    if is_fake_mode():
        return
    _check(out[0], lse[0], _reference(q[0], k[0], v[0], mode))


@pytest.mark.parametrize("n", [16, 32, 48])
@maybe_fake_tensor_mode(FAKE)
def test_smaller_k_tiles(n):
    q, k, v = _inputs(torch.float16, 1)
    config = select_fwd_config(
        FwdHeuristicInputs(
            device_arch=90,
            num_sms=132,
            dtype=str(q.dtype),
            head_dim=512,
            head_dim_v=512,
            num_heads=2,
            num_heads_kv=2,
            batch_size=1,
            total_q=65,
            total_k=129,
            max_seqlen_q=65,
            max_seqlen_k=129,
            requested_tile_n=n,
        )
    )
    out, lse = flash_attn_func(q, k, v, config=config, return_lse=True)
    if is_fake_mode():
        return
    _check(out[0], lse[0], _reference(q[0], k[0], v[0], "plain"))


@pytest.mark.parametrize("layout", ["packed", "used", "both"])
@pytest.mark.parametrize("with_sink", [False, True])
@maybe_fake_tensor_mode(FAKE)
def test_empty_and_partial_tiles(layout, with_sink):
    q, k, v = _inputs(torch.bfloat16, 3, 129, 97, 3, 1)
    lengths = [(129, 0), (129, 33), (65, 75)]
    for b, (m, n) in enumerate(lengths):
        q[b, m:] = k[b, n:] = v[b, n:] = torch.nan
    sink = torch.tensor([100.0, 0.0, -2.0], device="cuda") if with_sink else None

    def meta(xs):
        return torch.tensor(xs, device="cuda", dtype=torch.int32)

    kw = {}
    if layout != "packed":
        kw.update(seqused_q=meta([129, 129, 65]), seqused_k=meta([0, 33, 75]))
    if layout != "used":
        if layout == "packed":
            q = torch.cat([q[b, :m] for b, (m, n) in enumerate(lengths)])
            k, v = (torch.cat([x[b, :n] for b, (m, n) in enumerate(lengths)]) for x in (k, v))
            oq, ok = [0, 129, 258, 323], [0, 0, 33, 108]
        else:
            q, k, v = (x.flatten(0, 1) for x in (q, k, v))
            oq, ok = [0, 129, 258, 387], [0, 97, 194, 291]
        kw.update(cu_seqlens_q=meta(oq), cu_seqlens_k=meta(ok))
    out, lse = flash_attn_varlen_func(
        q,
        k,
        v,
        max_seqlen_q=129,
        max_seqlen_k=97,
        causal=True,
        pack_gqa=True,
        learnable_sink=sink,
        return_lse=True,
        **kw,
    )
    if is_fake_mode():
        return
    for b, (m, n) in enumerate(lengths):
        if layout == "used":
            x, y, z = q[b, :m], k[b, :n], v[b, :n]
            o, l = out[b, :m], lse[b, :, :m]
        else:
            qs, ks = slice(oq[b], oq[b] + m), slice(ok[b], ok[b] + n)
            x, y, z = q[qs], k[ks], v[ks]
            o, l = out[qs], lse[:, qs]
        _check(o, l, _reference(x, y, z, "causal", sink))
        if n == 0:
            assert (o == 0).all()


@maybe_fake_tensor_mode(FAKE)
def test_sparse_empty_and_full():
    q, k, v = _inputs(torch.float16, 1, 128, 128, kv_heads=1)
    cnt = torch.tensor([[[0, 2]]], device="cuda", dtype=torch.int32)
    idx = torch.tensor([[[[0, 0], [0, 1]]]], device="cuda", dtype=torch.int32)
    sparse = BlockSparseTensorsTorch(
        mask_block_cnt=torch.zeros_like(cnt),
        mask_block_idx=torch.zeros_like(idx),
        full_block_cnt=cnt,
        full_block_idx=idx,
        block_size=(64, 64),
    )
    out, lse = flash_attn_func(
        q, k, v, block_sparse_tensors=sparse, return_lse=True, score_mod=_score
    )
    if is_fake_mode():
        return
    assert (out[0, :64] == 0).all() and lse[0, :, :64].isneginf().all()
    _check(out[0, 64:], lse[0, :, 64:], _reference(q[0, 64:], k[0], v[0], "score"))


def _make_annotated_prefix_mask():
    @cute.jit
    def prefix_mask(b, h, q_idx, k_idx, seqlen_info, aux_tensors):
        p = utils.scalar_to_ssa(aux_tensors[0][utils.ssa_to_scalar(b)], cutlass.Int32)
        return (k_idx <= q_idx) | (k_idx < p)

    prefix_mask.__prefix_len_aux_idx__ = 0
    return prefix_mask


@pytest.mark.parametrize("head_dim", [128, 512])
@pytest.mark.parametrize("varlen", [False, True])
@maybe_fake_tensor_mode(FAKE)
def test_annotated_prefix_pruning(head_dim, varlen):
    mask = _make_annotated_prefix_mask()
    torch.manual_seed(0)
    q, k, v = [
        torch.randn(2, 195, h, head_dim, device="cuda", dtype=torch.bfloat16)
        for h in (4, 1, 1)
    ]
    prefixes = [49, 131]
    aux = [torch.tensor(prefixes, device="cuda", dtype=torch.int32)]
    scale = 1.0 / math.sqrt(head_dim)
    if not varlen:
        q_in, k_in, v_in = (t.detach().clone().requires_grad_() for t in (q, k, v))
        out, lse = flash_attn_func(
            q_in,
            k_in,
            v_in,
            mask_mod=mask,
            aux_tensors=aux,
            pack_gqa=True,
            deterministic=True,
            return_lse=True,
        )
        do = torch.randn_like(out)
        grads = torch.autograd.grad(out, (q_in, k_in, v_in), do)
        with pytest.raises(ValueError, match="prefix mask"):
            flash_attn_func(
                q, k, v, mask_mod=mask, aux_tensors=[torch.zeros(3, device="cuda", dtype=torch.int32)]
            )
        with pytest.raises(ValueError, match="prefix mask"):
            _flash_attn_bwd(
                q,
                k,
                v,
                out.detach(),
                do,
                lse.detach(),
                mask_mod=mask,
                aux_tensors=[torch.zeros(3, device="cuda", dtype=torch.int32)],
            )
        if is_fake_mode():
            return
        out2, _ = flash_attn_func(
            q_in,
            k_in,
            v_in,
            mask_mod=mask,
            aux_tensors=aux,
            pack_gqa=True,
            deterministic=True,
            return_lse=True,
        )
        for a, b in zip(grads, torch.autograd.grad(out2, (q_in, k_in, v_in), do)):
            assert torch.equal(a, b)
        for b, p in enumerate(prefixes):
            qf, kf, vf = (t[b].detach().float().requires_grad_() for t in (q, k, v))
            s = (
                qf.transpose(0, 1)
                @ kf.repeat_interleave(4, 1).transpose(0, 1).transpose(-2, -1)
                * scale
            )
            idx = torch.arange(195, device="cuda")
            s = s.masked_fill((idx[None, :] > idx[:, None]) & (idx[None, :] >= p), -torch.inf)
            l_ref = s.logsumexp(-1)
            o_ref = (s.softmax(-1) @ vf.repeat_interleave(4, 1).transpose(0, 1)).transpose(0, 1)
            _check(out[b], lse[b], (o_ref, l_ref))
            for a, e in zip(grads, torch.autograd.grad(o_ref, (qf, kf, vf), do[b].float())):
                _check_grad(a[b], e, q.dtype)
    else:
        lengths = [131, 195]
        qp = torch.cat([q[b, :n] for b, n in enumerate(lengths)]).detach().requires_grad_()
        kp = torch.cat([k[b, :n] for b, n in enumerate(lengths)]).detach().requires_grad_()
        vp = torch.cat([v[b, :n] for b, n in enumerate(lengths)]).detach().requires_grad_()
        cu = torch.tensor([0, 131, 326], device="cuda", dtype=torch.int32)
        out, lse = flash_attn_varlen_func(
            qp,
            kp,
            vp,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=195,
            max_seqlen_k=195,
            mask_mod=mask,
            aux_tensors=aux,
            pack_gqa=True,
            deterministic=True,
            return_lse=True,
        )
        do = torch.randn_like(out)
        grads = torch.autograd.grad(out, (qp, kp, vp), do)
        if is_fake_mode():
            return
        out2, _ = flash_attn_varlen_func(
            qp,
            kp,
            vp,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=195,
            max_seqlen_k=195,
            mask_mod=mask,
            aux_tensors=aux,
            pack_gqa=True,
            deterministic=True,
            return_lse=True,
        )
        for a, b in zip(grads, torch.autograd.grad(out2, (qp, kp, vp), do)):
            assert torch.equal(a, b)
        for b, (n, p) in enumerate(zip(lengths, prefixes)):
            sl = slice(int(cu[b]), int(cu[b + 1]))
            qf, kf, vf = (t[sl].detach().float().requires_grad_() for t in (qp, kp, vp))
            s = (
                qf.transpose(0, 1)
                @ kf.repeat_interleave(4, 1).transpose(0, 1).transpose(-2, -1)
                * scale
            )
            idx = torch.arange(n, device="cuda")
            s = s.masked_fill((idx[None, :] > idx[:, None]) & (idx[None, :] >= p), -torch.inf)
            l_ref = s.logsumexp(-1)
            o_ref = (s.softmax(-1) @ vf.repeat_interleave(4, 1).transpose(0, 1)).transpose(0, 1)
            _check(out[sl], lse[:, sl], (o_ref, l_ref))
            for a, e in zip(grads, torch.autograd.grad(o_ref, (qf, kf, vf), do[sl].float())):
                _check_grad(a[sl], e, q.dtype)


@cute.jit
def _score_bwd(grad, score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
    return grad * 0.625


def _check_grad(actual, expected, dtype):
    # Check the whole gradient as well as individual errors on low-magnitude rows.
    eps = torch.finfo(dtype).eps
    err = (actual.float() - expected.float()).norm()
    assert err <= 2 * eps * expected.float().norm() + 1e-5
    torch.testing.assert_close(actual.float(), expected.float(), rtol=4 * eps, atol=3 * eps)


@pytest.fixture
def grouped_dkv(monkeypatch):
    # A silently ignored override would still produce correct gradients through
    # the reduction path. No split owner should need a gradient conversion here.
    def unexpected_postprocess(*args, **kwargs):
        pytest.fail("SM90 D512 full-group ownership must store gradients directly")

    monkeypatch.setenv("FLASH_ATTENTION_BWD_HEAD_LOOP", "1")
    utils._get_bwd_head_loop_override.cache_clear()
    monkeypatch.setattr(interface, "_bwd_postprocess_convert", unexpected_postprocess)
    yield
    utils._get_bwd_head_loop_override.cache_clear()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "g,mode",
    [
        (1, "plain"),
        (1, "causal"),
        (2, "local"),
        (3, "prefix"),
        (4, "score"),
        (7, "softcap"),
        (8, "causal"),
        (16, "plain"),
        (3, "sink"),
    ],
)
@maybe_fake_tensor_mode(FAKE)
def test_backward(dtype, g, mode):
    _check_backward(dtype, g, mode)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("g,mode", [(4, "local"), (8, "causal"), (16, "plain")])
@maybe_fake_tensor_mode(FAKE)
def test_backward_head_loop(dtype, g, mode, grouped_dkv):
    _check_backward(dtype, g, mode)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@maybe_fake_tensor_mode(FAKE)
def test_backward_score_ownership(dtype, monkeypatch):
    # Keep one shape across the eight calls. Correct gradients alone would
    # also pass if a switch accidentally reused the baseline compilation.
    cache = _flash_attn_bwd.compile_cache
    get = cache.get
    keys = set()

    def record(key):
        cfg = next(x for x in key if isinstance(x, BwdConfig))
        assert (cfg.single_wg_sdp, cfg.Q_in_regs, cfg.head_loop) == (single, q_regs, grouped)
        keys.add(key)
        return get(key)

    monkeypatch.setattr(cache, "get", record)
    try:
        for single, q_regs, grouped in itertools.product((False, True), repeat=3):
            monkeypatch.setenv("FLASH_ATTENTION_SM90_HD512_SINGLE_WG_SDP", str(int(single)))
            monkeypatch.setenv("FLASH_ATTENTION_SM90_HD512_Q_IN_REGS", str(int(q_regs)))
            monkeypatch.setenv("FLASH_ATTENTION_BWD_HEAD_LOOP", str(int(grouped)))
            utils._get_bwd_head_loop_override.cache_clear()
            # Odd head ratio, three Q tiles, six KV tiles and deterministic repeats.
            _check_backward(dtype, 3, "causal")
    finally:
        utils._get_bwd_head_loop_override.cache_clear()
    assert len(keys) == 8


@pytest.fixture
def shared_scores_and_register_q(monkeypatch):
    monkeypatch.setenv("FLASH_ATTENTION_SM90_HD512_SINGLE_WG_SDP", "1")
    monkeypatch.setenv("FLASH_ATTENTION_SM90_HD512_Q_IN_REGS", "1")


@pytest.mark.parametrize("g,mode", [(1, "plain"), (2, "local"), (7, "softcap")])
@maybe_fake_tensor_mode(FAKE)
def test_backward_score_ownership_features(g, mode, shared_scores_and_register_q):
    _check_backward(torch.bfloat16, g, mode)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@maybe_fake_tensor_mode(FAKE)
def test_backward_score_ownership_head_slice(dtype, shared_scores_and_register_q, grouped_dkv):
    # A noncompact ring-attention view, with one-row tails on both axes. At
    # scale one, errors in the saved normalization can dominate the gradients.
    torch.manual_seed(7)
    m, n = 129, 257

    def normalized(rows, heads):
        x = torch.randn(rows, heads, 512, device="cuda", dtype=dtype).float()
        return (x * x.square().mean(-1, keepdim=True).rsqrt()).to(dtype)

    parent, k = normalized(m, 8), normalized(n, 1)
    v = torch.randn_like(k)
    out_parent, dq_parent = (torch.full_like(parent, torch.nan) for _ in range(2))
    q, dout, out, dq = (
        x[:, 2:6] for x in (parent, torch.randn_like(parent), out_parent, dq_parent)
    )
    kwargs = dict(
        cu_seqlens_q=torch.tensor([0, m], device="cuda", dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, n], device="cuda", dtype=torch.int32),
        max_seqlen_q=m,
        max_seqlen_k=n,
        causal=True,
        softmax_scale=1.0,
    )
    actual, lse, *_ = interface._flash_attn_fwd(q, k, v, out=out, return_lse=True, **kwargs)
    grads = _flash_attn_bwd(q, k, v, out, dout, lse, dq=dq, **kwargs)
    if is_fake_mode():
        return
    assert actual.data_ptr() == out.data_ptr() and grads[0].data_ptr() == dq.data_ptr()
    for buf in (out_parent, dq_parent):
        assert buf[:, :2].isnan().all() and buf[:, 6:].isnan().all()
    qr, kr, vr = (x.double().requires_grad_() for x in (q, k, v))
    scores = qr.transpose(0, 1) @ kr.permute(1, 2, 0)
    i, j = torch.arange(m, device="cuda"), torch.arange(n, device="cuda")
    scores = scores.masked_fill(j[None, :] > i[:, None] + n - m, -torch.inf)
    ref = (scores.softmax(-1) @ vr.transpose(0, 1)).transpose(0, 1)
    torch.testing.assert_close(actual.double(), ref, atol=3e-2, rtol=0)
    torch.testing.assert_close(lse.double(), scores.logsumexp(-1), atol=3e-2, rtol=0)
    expected = torch.autograd.grad(ref, (qr, kr, vr), dout.double())
    for got, want in zip(grads, expected, strict=True):
        assert (got.double() - want).norm() <= 1e-2 * want.norm()


def _check_backward(dtype, g, mode):
    q, k, v = _inputs(dtype, g, m=131, n=161, kv_heads=4 if g == 8 else 1)
    leaves = [x.requires_grad_() for x in (q, k, v)]
    kwargs = _kwargs(mode, len(q[0]))
    if mode == "score":
        kwargs.update(score_mod_bwd=_score_bwd)
    if mode == "sink":
        sink = torch.tensor([100.0, 0.0, 3.0], device="cuda", requires_grad=True)
        leaves.append(sink)
        kwargs.update(learnable_sink=sink)
    do = torch.randn_like(q)
    dl = torch.randn(1, q.shape[2], q.shape[1], device="cuda")
    det = g in (1, 3, 8)

    def run():
        out, lse = flash_attn_func(q, k, v, return_lse=True, deterministic=det, **kwargs)
        return torch.autograd.grad((out, lse), leaves, (do, dl))

    grads = run()
    if is_fake_mode():
        return
    if det:
        for a, b in zip(grads, run()):
            assert torch.equal(a, b)
    refs = [x.detach().float().requires_grad_() for x in leaves]
    o, l = _reference(*(x[0] for x in refs[:3]), mode, refs[3] if mode == "sink" else None)
    expected = torch.autograd.grad((o, l), refs, (do[0].float(), dl[0]))
    for a, b in zip(grads, expected):
        _check_grad(a, b, dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout,g", [("cu", 1), ("cu", 8), ("used", 1), ("used", 7), ("both", 3)])
@maybe_fake_tensor_mode(FAKE)
def test_backward_ragged(dtype, layout, g):
    _check_backward_ragged(dtype, layout, g)


@pytest.mark.parametrize("layout,g", [("cu", 8), ("used", 7), ("both", 3)])
@maybe_fake_tensor_mode(FAKE)
def test_backward_ragged_head_loop(layout, g, grouped_dkv):
    _check_backward_ragged(torch.bfloat16, layout, g)


@maybe_fake_tensor_mode(FAKE)
def test_backward_score_ownership_ragged(shared_scores_and_register_q, grouped_dkv):
    _check_backward_ragged(torch.bfloat16, "both", 3)


def _check_backward_ragged(dtype, layout, g):
    # A zero-length sequence on either side, independently poisoned physical
    # tails, and sentinel outputs distinguish TMA load leaks from store leaks.
    q, k, v = _inputs(dtype, g, 145, 101, 3, 1)
    lengths = [(132, 69), (0, 33), (129, 0)]

    def meta(xs):
        return torch.tensor(xs, dtype=torch.int32, device="cuda")

    kw = dict(causal=True, deterministic=True, max_seqlen_q=145, max_seqlen_k=101)
    if layout != "cu":
        kw.update(seqused_q=meta([132, 0, 129]), seqused_k=meta([69, 33, 0]))
    oq, ok = [0, 145, 290, 435], [0, 101, 202, 303]
    if layout == "cu":
        oq, ok = [0, 132, 132, 261], [0, 69, 102, 102]
    if layout != "used":
        q, k, v = (x.flatten(0, 1) for x in (q, k, v))
        kw.update(cu_seqlens_q=meta(oq), cu_seqlens_k=meta(ok))
    sink = torch.arange(g, device="cuda", dtype=torch.float32)
    out, lse = flash_attn_varlen_func(q, k, v, return_lse=True, learnable_sink=sink, **kw)
    do = torch.randn_like(q)
    dl = torch.randn_like(lse)

    def run(q, k, v, do):
        return _flash_attn_bwd(
            q,
            k,
            v,
            out,
            do,
            lse,
            dlse=dl,
            learnable_sink=sink,
            dq=torch.full_like(q, -77),
            dk=torch.full_like(k, -77),
            dv=torch.full_like(v, -77),
            **kw,
        )

    clean = run(q, k, v, do)
    if is_fake_mode():
        return
    flat = lambda t: t.reshape(-1, *t.shape[-2:])
    valid_q, valid_k = (torch.zeros(len(flat(x)), device="cuda", dtype=torch.bool) for x in (q, k))
    dsink = torch.zeros_like(sink)
    for b, (m, n) in enumerate(lengths):
        qs, ks = slice(oq[b], oq[b] + m), slice(ok[b], ok[b] + n)
        valid_q[qs] = True
        valid_k[ks] = True
        refs = [
            x.detach().float().requires_grad_()
            for x in (flat(q)[qs], flat(k)[ks], flat(v)[ks], sink)
        ]
        o, l = _reference(*refs[:3], "causal", refs[3])
        expected = torch.autograd.grad(
            (o, l),
            refs,
            (flat(do)[qs].float(), dl[b, :, :m] if layout == "used" else dl[:, qs]),
        )
        for actual, ref, sl in zip(clean[:3], expected[:3], (qs, ks, ks)):
            _check_grad(flat(actual)[sl], ref, dtype)
        dsink += expected[3]
    _check_grad(clean[3], dsink, dtype)
    for i, valid in enumerate((valid_q, valid_k, valid_k, valid_q)):
        args = [q, k, v, do]
        args[i] = args[i].clone()
        flat(args[i])[~valid] = torch.nan
        result = run(*args)
        for actual, baseline, rows in zip(result, clean, (valid_q, valid_k, valid_k)):
            assert (flat(actual)[~rows] == -77).all()
            assert torch.equal(flat(actual)[rows], flat(baseline)[rows])
        assert torch.equal(result[3], clean[3])
    if layout == "cu":
        # Unbounded loads can reach another sequence's *valid* rows. Only
        # compare the first sequence when intentionally poisoning its neighbor.
        for i, start in enumerate((oq[1], ok[1], ok[1], oq[1])):
            args = [q, k, v, do]
            args[i] = args[i].clone()
            args[i][start] = torch.nan
            result = run(*args)
            for actual, baseline, end in zip(result, clean, (oq[1], ok[1], ok[1])):
                assert torch.equal(actual[:end], baseline[:end])


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("empty_k", [False, True])
@maybe_fake_tensor_mode(FAKE)
def test_backward_physical_empty(packed, empty_k):
    q, k, v = _inputs(torch.float16, 1, m=3 if empty_k else 0, n=0 if empty_k else 3, kv_heads=1)
    kw = {}

    def meta(*lengths):
        return torch.tensor(lengths, device="cuda", dtype=torch.int32)

    if packed:
        q, k, v = (x.flatten(0, 1) for x in (q, k, v))
        kw.update(
            cu_seqlens_q=meta(0, 2 if empty_k else 0), cu_seqlens_k=meta(0, 0 if empty_k else 2)
        )
    sink = torch.zeros(1, device="cuda")
    kw.update(seqused_q=meta(int(empty_k)), seqused_k=meta(int(not empty_k)), learnable_sink=sink)
    o, l = flash_attn_varlen_func(q, k, v, return_lse=True, **kw)
    dq, dk, dv, ds = _flash_attn_bwd(
        q,
        k,
        v,
        o,
        torch.zeros_like(o),
        l,
        dlse=torch.ones_like(l),
        dq=torch.full_like(q, -77),
        dk=torch.full_like(k, -77),
        dv=torch.full_like(v, -77),
        **kw,
    )
    if is_fake_mode():
        return
    assert ds.item() == int(empty_k)
    for grad in (dq,) if empty_k else (dk, dv):
        rows = grad.reshape(3, -1)
        assert (rows[0] == 0).all() and (rows[1:] == -77).all()


@cute.jit
def _indexed_score(score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
    i = seqlen_info.offset_q + utils.ssa_to_scalar(q_idx)
    return score * utils.scalar_to_ssa(aux_tensors[0][h[0], i], cutlass.Float32)


@cute.jit
def _indexed_grad(grad, score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
    i = seqlen_info.offset_q + utils.ssa_to_scalar(q_idx)
    return grad * utils.scalar_to_ssa(aux_tensors[0][h[0], i], cutlass.Float32)


@cute.jit
def _indexed_mask(b, h, q, k, seqlen_info, aux_tensors):
    i = seqlen_info.offset_q + utils.ssa_to_scalar(q)
    lo = utils.scalar_to_ssa(aux_tensors[1][i, 0], cutlass.Int32)
    hi = utils.scalar_to_ssa(aux_tensors[1][i, 1], cutlass.Int32)
    return (k <= q) | ((k >= lo) & (k < hi - h))


@maybe_fake_tensor_mode(FAKE)
def test_packed_indexed_modifiers():
    _check_packed_indexed_modifiers(kv_heads=1)


@maybe_fake_tensor_mode(FAKE)
def test_backward_head_loop_indexed_modifiers(grouped_dkv):
    _check_packed_indexed_modifiers(kv_heads=2)


@maybe_fake_tensor_mode(FAKE)
def test_backward_score_ownership_indexed_modifiers(shared_scores_and_register_q, grouped_dkv):
    _check_packed_indexed_modifiers(kv_heads=2)


def _check_packed_indexed_modifiers(kv_heads):
    # Put bidirectional spans across both the M=64 and N=32 boundaries.
    q, k, v = (x[0].requires_grad_() for x in _inputs(torch.bfloat16, 3, 194, 194, kv_heads=kv_heads))
    cu = torch.tensor([0, 65, 194], device="cuda", dtype=torch.int32)
    # Two and three Q tiles respectively. A KV owner must use the logical Q
    # head for both callbacks, including on the odd tile-count transition.
    gain = torch.linspace(0.25, 1.25, len(q) * q.shape[1], device="cuda").view(q.shape[1], -1)
    spans = torch.zeros((len(q), 2), device="cuda", dtype=torch.int32)
    spans[:49, 1] = 49
    spans[65 + 52 : 65 + 118, 0] = 52
    spans[65 + 52 : 65 + 118, 1] = 118
    o, l = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=129,
        max_seqlen_k=129,
        causal=True,
        mask_mod=_indexed_mask,
        score_mod=_indexed_score,
        score_mod_bwd=_indexed_grad,
        aux_tensors=[gain, spans],
        return_lse=True,
    )
    do = torch.randn_like(o)
    grads = torch.autograd.grad(o, (q, k, v), do)
    if is_fake_mode():
        return
    for start, end in [(0, 65), (65, 194)]:
        sl = slice(start, end)
        x, y, z = (t[sl].detach().float().requires_grad_() for t in (q, k, v))
        s = x.transpose(0, 1) @ y.repeat_interleave(3, 1).transpose(0, 1).transpose(1, 2) / math.sqrt(512)
        j = torch.arange(end - start, device="cuda")
        h = torch.arange(q.shape[1], device="cuda")[:, None, None]
        valid = (j <= j[:, None]) | ((j >= spans[sl, 0, None]) & (j < spans[sl, 1, None] - h))
        s = (s * gain[:, sl, None]).masked_fill(~valid, -torch.inf)
        ref = (s.softmax(-1) @ z.repeat_interleave(3, 1).transpose(0, 1)).transpose(0, 1)
        _check(o[sl], l[:, sl], (ref, s.logsumexp(-1)))
        for a, b in zip(grads, torch.autograd.grad(ref, (x, y, z), do[sl].float())):
            _check_grad(a[sl], b, q.dtype)


@cute.jit
def _inv_score(score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
    return -1.0 / score


@cute.jit
def _inv_score_bwd(grad, score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
    return grad / (score * score)


@maybe_fake_tensor_mode(FAKE)
def test_singular_score_mod_bwd_masked_zeros():
    torch.manual_seed(7)
    q = torch.rand(1, 33, 2, 512, device="cuda", dtype=torch.bfloat16) + 0.5
    k = torch.rand(1, 33, 1, 512, device="cuda", dtype=torch.bfloat16) + 0.5
    v = torch.randn(1, 33, 1, 512, device="cuda", dtype=torch.bfloat16)
    if not is_fake_mode():
        # Orthogonal support on (q < 20, k = 20): exact S = 0 on masked entries (0 / 0 = NaN in
        # _inv_score_bwd), while all visible pairs (k <= q) sum >= 256 positive random features.
        q[:, :20, :, 256:] = 0.0
        k[:, 20, :, :256] = 0.0
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    o, _ = flash_attn_func(
        q,
        k,
        v,
        causal=True,
        score_mod=_inv_score,
        score_mod_bwd=_inv_score_bwd,
        return_lse=True,
    )
    do = torch.randn_like(o)
    dq, dk, dv = torch.autograd.grad(o, (q, k, v), do)
    if is_fake_mode():
        return
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()
    qf, kf, vf = (t[0].detach().float().requires_grad_(True) for t in (q, k, v))
    s = (qf.transpose(0, 1) @ kf.repeat_interleave(2, 1).transpose(0, 1).transpose(1, 2)) / math.sqrt(512)
    idx = torch.arange(33, device="cuda")
    valid = idx[None, :] <= idx[:, None]
    s_mod = torch.where(valid, -1.0 / s.clamp_min(1e-6), -torch.inf)
    ref = (s_mod.softmax(-1) @ vf.repeat_interleave(2, 1).transpose(0, 1)).transpose(0, 1)
    for act, exp in zip((dq[0], dk[0], dv[0]), torch.autograd.grad(ref, (qf, kf, vf), do[0].float())):
        _check_grad(act, exp, q.dtype)


@cute.jit
def _pos_reciprocal(score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
    return 1.0 / score


@cute.jit
def _pos_reciprocal_bwd(grad, score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
    return -grad / (score * score)


@pytest.mark.parametrize("sq", [64, 1])
@pytest.mark.parametrize("packed", [False, True])
@maybe_fake_tensor_mode(FAKE)
def test_backward_positive_reciprocal_padded_q_rows(sq, packed):
    """Padded Q rows produce S=0 -> score_mod(0)=+inf; with LSE=+inf, P must stay 0 (not NaN)."""
    opts = dict(device="cuda", dtype=torch.bfloat16)
    if not packed:
        q = torch.zeros(1, sq, 1, 512, **opts)
        k = torch.zeros(1, 32, 1, 512, **opts)
        v = torch.zeros_like(k)
        q[..., 0] = 1.0
        k[..., 0] = 1.0
        for x in (q, k, v):
            x.requires_grad_()
        out, _ = flash_attn_func(
            q, k, v, softmax_scale=1.0, score_mod=_pos_reciprocal, score_mod_bwd=_pos_reciprocal_bwd
        )
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), torch.ones_like(out))
        if is_fake_mode():
            return
        assert all(torch.isfinite(g).all() for g in (dq, dk, dv))
        torch.testing.assert_close(dv, torch.full_like(dv, sq / 32.0), rtol=0.01, atol=0)
    else:
        q = torch.zeros(sq + 3, 1, 512, **opts)
        k = torch.zeros(64, 1, 512, **opts)
        v = torch.zeros_like(k)
        q[..., 0] = 1.0
        k[..., 0] = 1.0
        cu_q = torch.tensor([0, sq, sq + 3], device="cuda", dtype=torch.int32)
        cu_k = torch.tensor([0, 32, 64], device="cuda", dtype=torch.int32)
        for x in (q, k, v):
            x.requires_grad_()
        out, _ = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max(sq, 3),
            max_seqlen_k=32,
            softmax_scale=1.0,
            score_mod=_pos_reciprocal,
            score_mod_bwd=_pos_reciprocal_bwd,
        )
        grad_out = torch.zeros_like(out)
        grad_out[:sq] = 1.0
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_out)
        if is_fake_mode():
            return
        assert all(torch.isfinite(g).all() for g in (dq, dk, dv))
        torch.testing.assert_close(dv[:32], torch.full_like(dv[:32], sq / 32.0), rtol=0.01, atol=0)
