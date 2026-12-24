"""Native MTP for Qwen3.5 Base checkpoints such as Qwen/Qwen3.5-4B-Base."""

from typing import Optional, Union

import torch
import torch.nn as nn
from transformers import Qwen3_5ForCausalLM
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    Qwen3_5MLP,
    Qwen3_5RMSNorm,
)

try:
    from transformers.masking_utils import create_causal_mask
except ImportError:
    create_causal_mask = None


class MTPDynamicCache(DynamicCache):
    """Expose the mask interface Qwen3.5 expects for the separate MTP cache."""

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        past_seen = self.get_seq_length(layer_idx)
        return query_length + past_seen, 0

    @property
    def has_previous_state(self) -> bool:
        return False


class Qwen3_5MTPLayer(nn.Module):
    """Full attention uses slot zero in the independent MTP cache."""

    def __init__(self, config) -> None:
        super().__init__()
        self.self_attn = Qwen3_5Attention(config, layer_idx=0)
        self.mlp = Qwen3_5MLP(config, config.intermediate_size)
        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class Qwen3_5MTPModule(nn.Module):
    """Use native mtp.* keys and the Qwen3.5 MTP layout used by vLLM."""

    def __init__(self, config) -> None:
        super().__init__()
        num_mtp_layers = getattr(config, "mtp_num_hidden_layers", 1)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.fc = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)
        self.layers = nn.ModuleList(
            [Qwen3_5MTPLayer(config) for _ in range(num_mtp_layers)]
        )
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class Qwen3_5ForCausalLMWithMTP(Qwen3_5ForCausalLM):
    _keys_to_ignore_on_load_unexpected = [r"^model\.visual.*"]

    parent_keys = Qwen3_5ForCausalLM._tied_weights_keys or {}
    _tied_weights_keys = {
        **parent_keys,
        "mtp.embed_tokens.weight": "model.embed_tokens.weight"
    }

    def __init__(self, config) -> None:
        actual_config = config.text_config if hasattr(config, "text_config") else config
        super().__init__(actual_config)
        self.mtp = Qwen3_5MTPModule(actual_config)
        self.post_init()

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        if past_key_values is not None:
            past_length = past_key_values.get_seq_length()
            if input_ids.shape[1] > past_length:
                remove_prefix_length = past_length
            else:
                remove_prefix_length = input_ids.shape[1] - 1

            input_ids = input_ids[:, remove_prefix_length:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)

        # MRoPE stores the sequence on the last axis.
        if position_ids is not None:
            position_ids = position_ids[..., -input_ids.shape[1]:]

        model_inputs = {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache"),
            "position_ids": position_ids,
            "attention_mask": attention_mask,
        }

        # Keep one cache position per uncached query.
        if "cache_position" in kwargs:
            cache_position = kwargs["cache_position"]
            if cache_position is not None:
                model_inputs["cache_position"] = cache_position[-input_ids.shape[1]:]

        return model_inputs

    def _prepare_mtp_position_ids(
        self,
        hidden_states: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        past_key_values: Optional[Cache],
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Split text positions for the mask from the three MRoPE axes."""
        batch_size, seq_len = hidden_states.shape[:2]

        if position_ids is None:
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            pos = torch.arange(seq_len, device=hidden_states.device) + past_seen
            position_ids = pos.view(1, 1, -1).expand(4, batch_size, -1)

        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, batch_size, -1)

        text_position_ids = position_ids[0]
        rope_position_ids = position_ids[1:]

        return text_position_ids, rope_position_ids

    def _build_mtp_causal_mask(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache],
        text_position_ids: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Build the causal mask, with a fallback for older cache APIs."""
        if create_causal_mask is not None:
            try:
                return create_causal_mask(
                    config=self.model.config,
                    inputs_embeds=hidden_states,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    position_ids=text_position_ids,
                )
            except Exception:
                pass

        batch_size, seq_len, _ = hidden_states.shape
        past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
        total_len = seq_len + past_seen
        dtype = hidden_states.dtype
        device = hidden_states.device
        min_val = torch.finfo(dtype).min

        mask = torch.full((batch_size, 1, seq_len, total_len), min_val, dtype=dtype, device=device)
        # Query i sees the cached prefix and new tokens through i.
        for i in range(seq_len):
            mask[:, :, i, : past_seen + i + 1] = 0.0

        if attention_mask is not None and attention_mask.ndim == 2:
            pad = (1.0 - attention_mask.to(dtype)) * min_val
            mask = mask + pad[:, None, None, :]

        return mask

    def get_mtp_hidden_states(
        self,
        input_ids: torch.LongTensor,
        hidden_states: torch.FloatTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        """Pair each known token with the preceding hidden state and update the MTP cache."""
        inputs_embeds = self.mtp.embed_tokens(input_ids)
        inputs_embeds = self.mtp.pre_fc_norm_embedding(inputs_embeds)
        h = self.mtp.pre_fc_norm_hidden(hidden_states)
        h = self.mtp.fc(torch.cat([inputs_embeds, h], dim=-1))

        if use_cache and past_key_values is None:
            past_key_values = MTPDynamicCache()

        text_pos_ids, rope_pos_ids = self._prepare_mtp_position_ids(h, position_ids, past_key_values)
        position_embeddings = self.model.rotary_emb(h, rope_pos_ids)

        causal_mask = self._build_mtp_causal_mask(h, attention_mask, past_key_values, text_pos_ids)

        for layer in self.mtp.layers:
            h = layer(
                hidden_states=h,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask,
                position_ids=text_pos_ids,
                past_key_values=past_key_values,
                **kwargs,
            )

        h = self.mtp.norm(h)

        return BaseModelOutputWithPast(
            last_hidden_state=h,
            past_key_values=past_key_values if use_cache else None,
        )

    def get_mtp_logits(
        self,
        input_ids: torch.LongTensor,
        hidden_states: torch.FloatTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        """Project MTP states through the shared LM head."""
        outputs = self.get_mtp_hidden_states(
            input_ids=input_ids,
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        h = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(h[:, slice_indices, :])

        return CausalLMOutputWithPast(
            loss=None,
            logits=logits,
            past_key_values=outputs.past_key_values,
        )
