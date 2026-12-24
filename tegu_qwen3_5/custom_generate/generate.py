"""Temporal Guidance with the native Qwen3.5 MTP head."""

from typing import Union

import torch
import torch.nn.functional as F
from transformers import GenerationConfig
from transformers.generation.utils import (
    GenerationMixin,
    GenerateDecoderOnlyOutput,
)
from transformers import LogitsProcessorList, StoppingCriteriaList

import logging

logger = logging.getLogger(__name__)


def compute_contrast_logits(expert_logits, amateur_logits, alpha=0.5, beta=0.1):
    curr_alpha = alpha
    curr_beta = beta

    expert_log_probs = F.log_softmax(expert_logits, dim=-1)
    amateur_log_probs = F.log_softmax(amateur_logits, dim=-1)

    diff_log_probs = (1 + curr_alpha) * expert_log_probs - curr_alpha * amateur_log_probs

    if curr_beta > 0:
        expert_probs = torch.exp(expert_log_probs)
        expert_max_probs, _ = torch.max(expert_probs, dim=-1, keepdim=True)

        mask = expert_probs < (curr_beta * expert_max_probs)
        diff_log_probs = diff_log_probs.masked_fill(mask, -float('inf'))

    return diff_log_probs


def truncate_mtp_cache(cache, keep_len: int):
    """Keep the cached prefix and discard the previous rollout."""
    if cache is None:
        return cache

    if hasattr(cache, "crop") and callable(cache.crop):
        try:
            cache.crop(keep_len)
            return cache
        except Exception:
            pass

    if hasattr(cache, "layers") and isinstance(cache.layers, list):
        for layer in cache.layers:
            if hasattr(layer, "crop") and callable(layer.crop):
                layer.crop(keep_len)
            elif hasattr(layer, "keys") and hasattr(layer, "values"):
                if layer.keys is not None:
                    layer.keys = layer.keys[..., :keep_len, :]
                if layer.values is not None:
                    layer.values = layer.values[..., :keep_len, :]

        if hasattr(cache, '_seen_tokens'):
            cache._seen_tokens = keep_len
        return cache

    # Older caches keep separate key and value lists.
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        if isinstance(cache.key_cache, list):
            for i in range(len(cache.key_cache)):
                cache.key_cache[i] = cache.key_cache[i][..., :keep_len, :]
                cache.value_cache[i] = cache.value_cache[i][..., :keep_len, :]

        if hasattr(cache, '_seen_tokens'):
            cache._seen_tokens = keep_len
        return cache

    return cache


def _tegu_decoding(
    model,
    input_ids: torch.LongTensor,
    logits_processor: LogitsProcessorList,
    stopping_criteria: StoppingCriteriaList,
    generation_config: GenerationConfig,
    synced_gpus: bool = False,
    streamer=None,
    **model_kwargs,
) -> Union[GenerateDecoderOnlyOutput, torch.LongTensor]:
    mtp_alpha = getattr(generation_config, "mtp_alpha", model_kwargs.pop("mtp_alpha", 0.5))
    mtp_delay = getattr(generation_config, "mtp_delay", model_kwargs.pop("mtp_delay", 1))

    if getattr(generation_config, "num_beams", 1) != 1:
        raise ValueError("TeGu decoding only supports num_beams == 1")

    pad_token_id = generation_config.pad_token_id
    output_scores = generation_config.output_scores
    output_logits = generation_config.output_logits
    return_dict_in_generate = generation_config.return_dict_in_generate
    has_eos_stopping = any(hasattr(c, "eos_token_id") for c in stopping_criteria)
    do_sample = generation_config.do_sample

    if pad_token_id is None:
        pad_token_id = 151643

    scores = () if (return_dict_in_generate and output_scores) else None
    raw_logits = () if (return_dict_in_generate and output_logits) else None

    batch_size, cur_length = input_ids.shape[:2]
    unfinished = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)

    if model_kwargs.get("cache_position") is None:
        cache_position = torch.arange(cur_length, device=input_ids.device)
        past_length = 0
        if model_kwargs.get("past_key_values") is not None:
            cache = model_kwargs["past_key_values"]
            if isinstance(cache, tuple):
                past_length = cache[0][0].shape[2]
            elif hasattr(cache, "get_seq_length"):
                past_length = cache.get_seq_length()
            if past_length > 0:
                cache_position = cache_position[past_length:]
        model_kwargs["cache_position"] = cache_position

    this_peer_finished = False

    mtp_past_key_values = None
    is_prefill_step = True

    expert_h_buffer = []
    prev_canonical_len = 0
    full_position_ids = None
    full_cache_position = None

    while model._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
        model_inputs = model.prepare_inputs_for_generation(input_ids, **model_kwargs)
        outputs = model(
            **model_inputs,
            return_dict=True,
            output_hidden_states=True,
        )
        expert_logits = outputs.logits[:, -1, :].float()
        last_hidden_state = outputs.hidden_states[-1]

        if is_prefill_step:
            for i in range(last_hidden_state.shape[1]):
                expert_h_buffer.append(last_hidden_state[:, i:i+1, :].clone())
            full_position_ids = model_inputs.get("position_ids")
            full_cache_position = model_inputs.get("cache_position")
        else:
            expert_h_buffer.append(last_hidden_state[:, -1:, :].clone())
            if full_position_ids is not None and model_inputs.get("position_ids") is not None:
                full_position_ids = torch.cat([full_position_ids, model_inputs["position_ids"]], dim=-1)
            if full_cache_position is not None and model_inputs.get("cache_position") is not None:
                full_cache_position = torch.cat([full_cache_position, model_inputs["cache_position"]], dim=-1)

        t = input_ids.shape[1] - 1

        if t == 0:
            amateur_logits = expert_logits
        else:
            canonical_len = max(0, t - mtp_delay)

            # Only the prefix computed from expert states can be reused.
            mtp_past_key_values = truncate_mtp_cache(mtp_past_key_values, prev_canonical_len)

            # Extend that prefix as the rollout advances.
            if canonical_len > prev_canonical_len:
                can_start = prev_canonical_len + 1
                can_end = canonical_len + 1

                can_inputs = {
                    "input_ids": input_ids[:, can_start : can_end],
                    "hidden_states": torch.cat(expert_h_buffer[can_start - 1 : can_end - 1], dim=1),
                    # Token j pairs with state j - 1, so MTP positions start at token 1.
                    "attention_mask": model_inputs["attention_mask"][:, 1 : can_end],
                }

                if full_position_ids is not None:
                    can_inputs["position_ids"] = full_position_ids[..., can_start : can_end] - 1
                if full_cache_position is not None:
                    can_inputs["cache_position"] = full_cache_position[..., can_start : can_end] - 1

                mtp_output = model.get_mtp_hidden_states(
                    **can_inputs,
                    past_key_values=mtp_past_key_values,
                    use_cache=True,
                )
                mtp_past_key_values = mtp_output.past_key_values
                prev_canonical_len = canonical_len

            # Start from the expert state, then feed each MTP state into the next step.
            h_in = expert_h_buffer[canonical_len]

            for j in range(canonical_len + 1, t + 1):
                amateur_inputs = {
                    "input_ids": input_ids[:, j : j+1],
                    "hidden_states": h_in,
                    "attention_mask": model_inputs["attention_mask"][:, 1 : j+1],
                }

                if full_position_ids is not None:
                    amateur_inputs["position_ids"] = full_position_ids[..., j : j+1] - 1
                if full_cache_position is not None:
                    amateur_inputs["cache_position"] = full_cache_position[..., j : j+1] - 1

                is_last_step = (j == t)
                if is_last_step:
                    mtp_output = model.get_mtp_logits(
                        **amateur_inputs,
                        past_key_values=mtp_past_key_values,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    amateur_logits = mtp_output.logits[:, -1, :].float()
                    mtp_past_key_values = mtp_output.past_key_values
                else:
                    mtp_output = model.get_mtp_hidden_states(
                        **amateur_inputs,
                        past_key_values=mtp_past_key_values,
                        use_cache=True,
                    )
                    mtp_past_key_values = mtp_output.past_key_values
                    h_in = mtp_output.last_hidden_state[:, -1:, :]

        is_prefill_step = False

        next_token_logits = compute_contrast_logits(
            expert_logits, amateur_logits, alpha=mtp_alpha
        )
        next_token_logits = next_token_logits.to(input_ids.device)
        next_token_scores = logits_processor(input_ids, next_token_logits)

        if return_dict_in_generate and output_scores:
            scores += (next_token_scores,)
        if return_dict_in_generate and output_logits:
            raw_logits += (expert_logits,)

        if do_sample:
            probs = F.softmax(next_token_scores, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            next_tokens = torch.argmax(next_token_scores, dim=-1)

        if has_eos_stopping:
            next_tokens = next_tokens * unfinished + pad_token_id * (1 - unfinished)

        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)

        if streamer is not None:
            streamer.put(next_tokens.cpu())

        model_kwargs = model._update_model_kwargs_for_generation(
            outputs,
            model_kwargs,
            is_encoder_decoder=model.config.is_encoder_decoder,
        )

        unfinished = unfinished & ~stopping_criteria(input_ids, scores)
        this_peer_finished = unfinished.max() == 0

    if streamer is not None:
        streamer.end()

    if return_dict_in_generate:
        return GenerateDecoderOnlyOutput(
            sequences=input_ids,
            scores=scores,
            logits=raw_logits,
            past_key_values=model_kwargs.get("past_key_values"),
        )
    return input_ids


def generate(model, *args, **kwargs) -> torch.LongTensor:
    """Set contrast strength with mtp_alpha and rollout length with mtp_delay."""
    mtp_alpha = kwargs.pop("mtp_alpha", 0.5)
    mtp_delay = kwargs.pop("mtp_delay", 1)

    gen_config = kwargs.get("generation_config")
    if gen_config is None:
        gen_config = GenerationConfig.from_model_config(model.config)
        kwargs["generation_config"] = gen_config

    kwargs["generation_config"].mtp_alpha = mtp_alpha
    kwargs["generation_config"].mtp_delay = mtp_delay

    return GenerationMixin.generate(
        model, *args, custom_generate=_tegu_decoding, **kwargs
    )
