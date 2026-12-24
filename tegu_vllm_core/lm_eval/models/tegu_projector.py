"""Projector topology for the raw sequential MTP checkpoints."""

from torch import nn


def build_mtp_projector(hidden_size: int) -> nn.Sequential:
    """Build the layers loaded by vllm_tegu.install with strict=True."""
    intermediate_size = 2 * hidden_size
    return nn.Sequential(
        nn.Linear(hidden_size, intermediate_size, bias=False),
        nn.LayerNorm(intermediate_size),
        nn.SiLU(),
        nn.Linear(intermediate_size, hidden_size, bias=False),
    )
