"""`--titan-moe-token-chunks`: the token slicing around the routed-expert pass (torch only, no torchtitan)."""

import pytest
import torch
from tests.ci.ci_register import register_cpu_ci

from miles.backends.torchtitan_utils.moe_token_chunks import chunk_bounds, chunked_routed_forward

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

_T, _D, _E, _K = 24, 8, 6, 2


class _State:
    """Stands in for the dispatcher module's per-microbatch valid-token mask."""

    def __init__(self, mask):
        self.mask = mask
        self.seen = []

    def get(self):
        return self.mask

    def set(self, mask):
        self.mask = mask


def _routed_experts(weights_EDD: torch.Tensor, state: _State):
    """A dense stand-in for RoutedExperts.forward: each token's top-k experts, weighted by the routing scores.
    Like the dispatcher it reads the valid mask from module state and zeroes the padding rows."""

    def forward(x_TD, topk_scores_TK, topk_expert_ids_TK, num_local_tokens_per_expert_E, *, padding_mask_T=None):
        del num_local_tokens_per_expert_E
        mask_T = state.get()
        state.seen.append(None if mask_T is None else mask_T.clone())
        assert mask_T is None or mask_T.shape[0] == x_TD.shape[0]
        assert padding_mask_T is None or padding_mask_T.shape[0] == x_TD.shape[0]
        per_expert_TKD = torch.einsum("td,tkde->tke", x_TD, weights_EDD[topk_expert_ids_TK])
        out_TD = (per_expert_TKD * topk_scores_TK.unsqueeze(-1)).sum(1)
        return out_TD if mask_T is None else out_TD * mask_T.unsqueeze(-1)

    return forward


def _inputs(seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(_T, _D, generator=gen, dtype=torch.float64, requires_grad=True)
    weights = torch.randn(_E, _D, _D, generator=gen, dtype=torch.float64, requires_grad=True)
    scores = torch.rand(_T, _K, generator=gen, dtype=torch.float64).requires_grad_()
    ids = torch.randint(0, _E, (_T, _K), generator=gen)
    counts = torch.zeros(_E, dtype=torch.int32)
    return x, weights, scores, ids, counts


def test_chunk_bounds_cover_the_tokens_in_equal_slices():
    assert chunk_bounds(24, 1) == [(0, 24)]
    assert chunk_bounds(24, 4) == [(0, 6), (6, 12), (12, 18), (18, 24)]
    with pytest.raises(ValueError, match="equal chunks"):
        chunk_bounds(24, 5)
    with pytest.raises(ValueError, match=">= 1"):
        chunk_bounds(24, 0)


@pytest.mark.parametrize("chunks", [1, 2, 3, 8])
def test_chunked_forward_matches_one_pass_and_its_gradients(chunks):
    x, weights, scores, ids, counts = _inputs()
    state = _State(None)
    forward = _routed_experts(weights, state)
    expected = forward(x, scores, ids, counts)
    expected_grads = torch.autograd.grad(expected.square().sum(), (x, weights, scores))

    chunked = chunked_routed_forward(forward, chunks, get_valid_tokens=state.get, set_valid_tokens=state.set)
    out = chunked(x, scores, ids, counts)
    grads = torch.autograd.grad(out.square().sum(), (x, weights, scores))

    torch.testing.assert_close(out, expected, rtol=1e-12, atol=1e-12)
    for got, want in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-12)


def test_each_chunk_sees_its_own_slice_of_the_valid_mask_and_the_mask_is_restored():
    x, weights, scores, ids, counts = _inputs(1)
    mask = torch.ones(_T, dtype=torch.float64)
    mask[-5:] = 0  # trailing padding, as a short microbatch pads to --seq-length
    state = _State(mask)
    forward = _routed_experts(weights, state)
    expected = forward(x, scores, ids, counts)
    state.seen.clear()

    padding = mask == 0
    chunked = chunked_routed_forward(forward, 4, get_valid_tokens=state.get, set_valid_tokens=state.set)
    out = chunked(x, scores, ids, counts, padding_mask_T=padding)

    torch.testing.assert_close(out, expected, rtol=1e-12, atol=1e-12)
    assert [m.tolist() for m in state.seen] == [mask[a:b].tolist() for a, b in chunk_bounds(_T, 4)]
    assert state.get() is mask


def test_an_uneven_split_is_refused_at_call_time():
    x, weights, scores, ids, counts = _inputs()
    state = _State(None)
    chunked = chunked_routed_forward(
        _routed_experts(weights, state), 5, get_valid_tokens=state.get, set_valid_tokens=state.set
    )
    with pytest.raises(ValueError, match="equal chunks"):
        chunked(x, scores, ids, counts)
