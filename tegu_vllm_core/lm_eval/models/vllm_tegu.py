"""Single-step TeGu for vLLM 0.8.5 V0, greedy generate_until only."""

import logging
import math
import os
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
from packaging.version import Version

from lm_eval.api.registry import register_model
from lm_eval.models.vllm_causallms import VLLM


logger = logging.getLogger(__name__)


def contrast(expert, amateur, alpha, beta):
    p = expert.float().log_softmax(-1)
    q = amateur.float().log_softmax(-1)
    scores = (1 + alpha) * p - alpha * q
    if beta:
        probs = p.exp()
        scores.masked_fill_(probs < beta * probs.amax(-1, keepdim=True), -torch.inf)
    return scores


class TemporalLogits:
    """Cache one final hidden vector per request instead of full MTP logits."""

    def __init__(self, model, projector, alpha, beta):
        self.original = model.compute_logits
        self.projector = projector
        self.alpha = alpha
        self.beta = beta
        self.previous = {}

    def __call__(self, hidden_states, sampling_metadata):
        meta = sampling_metadata
        groups = meta.seq_groups
        expert = self.original(hidden_states, meta)
        if not self.alpha:
            return expert
        # V0 without chunking/prefix caching packs complete prompts or single
        # decode tokens. CUDA graph padding is outside selected_token_indices.
        current = hidden_states.index_select(0, meta.selected_token_indices)
        prior = []
        offset = 0
        skip = []
        for row, group in enumerate(groups):
            if len(group.seq_ids) != 1 or group.sample_indices != [row]:
                raise ValueError("TeGu expects one greedy sample per sequence")
            sid = group.seq_ids[0]
            if group.is_prompt:
                length = group.query_len
                if length != group.seq_len:
                    raise ValueError("TeGu requires full prompt prefill")
                if length < 2:
                    skip.append(row)
                prior.append(hidden_states[offset + max(length - 2, 0)])
                offset += length
            else:
                # Missing state must fail loudly, never use another row's MTP.
                prior.append(self.previous[sid])
                offset += 1
            self.previous[sid] = current[row]

        # Projecting the previous vector now gives the same time alignment as
        # HF's cached prediction without retaining a vocabulary-sized tensor.
        amateur = self.original(self.projector(torch.stack(prior)), None)
        scores = contrast(expert, amateur, self.alpha, self.beta)
        for row in skip:
            scores[row] = expert[row]
        return scores


def install(model, checkpoint, alpha, beta):
    from lm_eval.models.tegu_projector import build_mtp_projector

    if model.config.model_type not in ("qwen3", "llama"):
        raise ValueError("Expected a Qwen3 or Llama causal LM")
    weight = model.lm_head.weight
    projector = build_mtp_projector(model.config.hidden_size)
    if str(checkpoint).endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(str(checkpoint), device="cpu")
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    projector.load_state_dict(state, strict=True)
    projector.to(device=weight.device, dtype=weight.dtype).eval().requires_grad_(False)
    model.compute_logits = TemporalLogits(model, projector, alpha, beta)
    return type(model).__name__


def clear_cache(model):
    model.compute_logits.previous.clear()


def switch_alpha(model, alpha):
    hook = model.compute_logits
    if hook.previous:
        raise RuntimeError("Cannot switch TeGu alpha during generation")
    hook.alpha = alpha
    return hook.alpha


@register_model("vllm-tegu")
class TeGuVLLM(VLLM):
    def __init__(self, pretrained, mtp_checkpoint, mtp_alpha=0.1, beta=0.1, **kwargs):
        if os.environ.get("VLLM_USE_V1") != "0" or Version(version("vllm")).release != (
            0,
            8,
            5,
        ):
            raise RuntimeError("Use VLLM_USE_V1=0 with vLLM 0.8.5[.post1]")
        alpha, beta = float(mtp_alpha), float(beta)
        if not math.isfinite(alpha) or alpha < 0 or not 0 <= beta <= 1:
            raise ValueError("Expected finite mtp_alpha >= 0 and 0 <= beta <= 1")
        checkpoint = Path(mtp_checkpoint).expanduser().resolve(strict=True)
        for key in (
            "tensor_parallel_size",
            "pipeline_parallel_size",
            "data_parallel_size",
            "num_scheduler_steps",
        ):
            if int(kwargs.get(key, 1)) != 1:
                raise ValueError(f"TeGu requires {key}=1")
        for key in (
            "enable_chunked_prefill",
            "enable_prefix_caching",
            "lora_local_path",
            "speculative_model",
            "quantization",
        ):
            if kwargs.get(key):
                raise ValueError(f"Unsupported TeGu option: {key}")
        kwargs.update(enable_chunked_prefill=False, enable_prefix_caching=False)
        kwargs.setdefault("max_num_seqs", 32)
        kwargs.setdefault("generation_config", "vllm")
        super().__init__(pretrained, **kwargs)
        names = self.model.apply_model(
            partial(install, checkpoint=checkpoint, alpha=alpha, beta=beta)
        )
        logger.info(
            "TeGu %s loaded %s, alpha=%s beta=%s", names, checkpoint, alpha, beta
        )

    def set_alpha(self, alpha):
        """Switch between completed synchronous generation calls on the same engine."""
        alpha = float(alpha)
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("Expected finite mtp_alpha >= 0")
        if self.model.apply_model(partial(switch_alpha, alpha=alpha)) != [alpha]:
            raise RuntimeError("vLLM worker did not confirm TeGu alpha")

    def _model_generate(self, requests=None, generate=False, sampling_params=None):
        if not generate or not sampling_params:
            raise NotImplementedError("TeGu supports generate_until only")
        for params in sampling_params:
            if (
                params.temperature
                or params.n != 1
                or params.prompt_logprobs is not None
            ):
                raise ValueError(
                    "TeGu requires greedy generation without prompt logprobs"
                )
        try:
            return super()._model_generate(requests, generate, sampling_params)
        finally:
            self.model.apply_model(clear_cache)
