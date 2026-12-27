"""Token chunks for the routed-expert pass (`--titan-moe-token-chunks`).

The static-shape EP dispatch (`AllGatherTokenDispatcher`) sizes every routed buffer by the tokens of one call: its
copy buffer has `capacity * T * top_k` rows and it all-gathers `ep * T` tokens. Running the routed experts over the
block's tokens in `n` equal slices makes each of those buffers `n` times smaller; routing is per token, so with the
dropless capacity (no `--titan-moe-capacity-factor`) the result is the same up to the order of floating-point sums in
the combine. With a capacity factor the cap applies per chunk instead of per microbatch.

This module imports torch only, so the slicing is unit-testable without torchtitan; `install` binds it to the model.
"""

from collections.abc import Callable

import torch


def chunk_bounds(num_tokens: int, chunks: int) -> list[tuple[int, int]]:
    """`chunks` equal [start, end) slices of `num_tokens` tokens; a static-shape platform compiles one size."""
    if chunks < 1:
        raise ValueError(f"token chunks must be >= 1, got {chunks}")
    if num_tokens % chunks:
        raise ValueError(f"{num_tokens} tokens do not split into {chunks} equal chunks")
    size = num_tokens // chunks
    return [(i * size, (i + 1) * size) for i in range(chunks)]


def chunked_routed_forward(
    forward: Callable[..., torch.Tensor],
    chunks: int,
    *,
    get_valid_tokens: Callable[[], torch.Tensor | None],
    set_valid_tokens: Callable[[torch.Tensor | None], None],
) -> Callable[..., torch.Tensor]:
    """Wrap `RoutedExperts.forward` to run over `chunks` token slices and concatenate the outputs.

    `get_valid_tokens` / `set_valid_tokens` read and write the dispatcher's per-microbatch valid-token mask, which the
    dispatcher reads from module state rather than from its arguments; each slice sees its own part of the mask.
    `num_local_tokens_per_expert_E` is passed through unchanged: the dispatcher this is installed on counts from the
    gathered routing and ignores it.
    """

    def forward_in_chunks(
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        num_local_tokens_per_expert_E: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mask_T = get_valid_tokens()
        outputs = []
        for start, end in chunk_bounds(x_TD.shape[0], chunks):
            set_valid_tokens(None if mask_T is None else mask_T[start:end])
            outputs.append(
                forward(
                    x_TD[start:end],
                    topk_scores_TK[start:end],
                    topk_expert_ids_TK[start:end],
                    num_local_tokens_per_expert_E,
                    padding_mask_T=None if padding_mask_T is None else padding_mask_T[start:end],
                )
            )
        set_valid_tokens(mask_T)
        return torch.cat(outputs, dim=0)

    return forward_in_chunks


def install(model_parts: list[torch.nn.Module], chunks: int) -> int:
    """Chunk every routed-expert module of `model_parts`; returns how many were wrapped."""
    # imported here: both pull in torchtitan and torch_remat
    from torchtitan.models.common.moe.moe import RoutedExperts

    from miles.backends.torchtitan_utils import allgather_token_dispatcher as dispatch

    wrapped = 0
    for part in model_parts:
        for module in part.modules():
            if not isinstance(module, RoutedExperts):
                continue
            if not isinstance(module.token_dispatcher, dispatch.AllGatherTokenDispatcher):
                raise ValueError(
                    "--titan-moe-token-chunks slices the static-shape EP dispatch; "
                    f"{type(module.token_dispatcher).__name__} sizes its buffers from the routing instead"
                )
            module.forward = chunked_routed_forward(
                module.forward,
                chunks,
                get_valid_tokens=dispatch.current_valid_tokens,
                set_valid_tokens=dispatch.set_valid_tokens,
            )
            wrapped += 1
    return wrapped
