"""
Extension of Qwen3.5 ForCausalLM with MTP (Multi-Token Prediction) support for TeGu decoding.

Weight naming mirrors the HuggingFace checkpoint layout:
  mtp.embed_tokens.*
  mtp.pre_fc_norm_hidden.*
  mtp.pre_fc_norm_embedding.*
  mtp.fc.*
  mtp.layers.N.{input_layernorm, self_attn, post_attention_layernorm, mlp}.*
  mtp.norm.*

Usage:
    model = Qwen3_5ForCausalLMWithMTP.from_pretrained("Qwen/Qwen3.5-7B", ...)
    # The MTP weights are now loaded automatically (no longer ignored).
"""

from typing import Optional, Union

import torch
import torch.nn as nn
from transformers import Qwen3_5ForCausalLM
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

# These are internal but stable across transformers versions that support Qwen3.5
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    Qwen3_5MLP,
    Qwen3_5RMSNorm,
)

try:
    from transformers.masking_utils import create_causal_mask
except ImportError:
    create_causal_mask = None


# ---------------------------------------------------------------------------
# Cache wrapper
# ---------------------------------------------------------------------------

class MTPDynamicCache(DynamicCache):
    """
    DynamicCache extended with Qwen3.5-specific interface methods.

    Qwen3.5's create_causal_mask may call get_mask_sizes() which only exists on
    the hybrid Qwen3_5DynamicCache.  This wrapper adds that method so we can use
    a plain 1-layer KV cache for the MTP transformer block.
    """

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        """Return (kv_length, kv_offset) for mask construction."""
        past_seen = self.get_seq_length(layer_idx)
        return query_length + past_seen, 0

    @property
    def has_previous_state(self) -> bool:
        """Linear-attention specific; always False for standard attention."""
        return False


# ---------------------------------------------------------------------------
# MTP building blocks
# ---------------------------------------------------------------------------

class Qwen3_5MTPLayer(nn.Module):
    """
    A single full-attention transformer layer used inside the MTP module.

    Structurally identical to Qwen3_5DecoderLayer with layer_type="full_attention",
    but constructed independently so that it does not depend on config.layer_types[idx].
    The self-attention uses layer_idx=0 for KV-cache slot allocation, which is correct
    because the MTP uses its own isolated MTPDynamicCache.
    """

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
        # Self-attention with pre-norm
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

        # FFN with pre-norm
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class Qwen3_5MTPModule(nn.Module):
    """
    Qwen3.5 Multi-Token Prediction module.

    Forward logic (matching vllm's Qwen3_5MultiTokenPredictor):
        emb = embed_tokens(input_ids)               # token embeddings
        emb = pre_fc_norm_embedding(emb)            # normalize embeddings
        h   = pre_fc_norm_hidden(hidden_states)     # normalize backbone hidden states
        h   = fc(cat([emb, h], dim=-1))             # project to hidden_size
        h   = layers[0](h, ...)                     # single full-attn transformer block
        h   = norm(h)                               # final norm
    """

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


# ---------------------------------------------------------------------------
# Main model class
# ---------------------------------------------------------------------------

class Qwen3_5ForCausalLMWithMTP(Qwen3_5ForCausalLM):
    """
    Qwen3_5ForCausalLM extended with an MTP (Multi-Token Prediction) module.
    """

    # Keep the visual filter but remove the mtp filter
    _keys_to_ignore_on_load_unexpected = [r"^model\.visual.*"]

    parent_keys = Qwen3_5ForCausalLM._tied_weights_keys or {}
    print("Parent tied weights keys:", parent_keys) # {'lm_head.weight': 'model.embed_tokens.weight'}
    _tied_weights_keys = {
        **parent_keys,
        "mtp.embed_tokens.weight": "model.embed_tokens.weight"
    }

    def __init__(self, config) -> None:
        # 👉 核心修复：如果是多模态顶层 config（含有 text_config），则提取出纯文本 config
        actual_config = config.text_config if hasattr(config, "text_config") else config
        
        # 将提取出来的文本 config 传给父类和 MTP 模块
        super().__init__(actual_config)
        self.mtp = Qwen3_5MTPModule(actual_config)
        self.post_init()

# ------------------------------------------------------------------
    # 添加用于生成的输入准备逻辑，修复 input_ids 和 position_ids 长度未对齐的问题
    # ------------------------------------------------------------------
    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        # 1. 针对 decode 阶段切片 input_ids
        if past_key_values is not None:
            past_length = past_key_values.get_seq_length()
            
            # 保留尚未处理的新 token（通常是最后一个 token）
            if input_ids.shape[1] > past_length:
                remove_prefix_length = past_length
            else:
                remove_prefix_length = input_ids.shape[1] - 1
                
            input_ids = input_ids[:, remove_prefix_length:]

        # 2. 获取或生成 position_ids
        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            # 动态生成 position_ids
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)

        # 🚨 关键修复：强制裁剪 position_ids，使其最后一维（seq_len）与 input_ids 长度严格一致
        # 使用省略号（...）以兼容 Qwen3.5 可能传入的 2D、3D 或 4D MRoPE 坐标
        if position_ids is not None:
            position_ids = position_ids[..., -input_ids.shape[1]:]

        model_inputs = {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache"),
            "position_ids": position_ids,
            "attention_mask": attention_mask,
        }

# 确保缓存位置信息被正确透传并进行裁剪，严格对齐 input_ids 长度
        # 避免在新版 transformers 中因 cache_position 长度不对导致 SDPA 掩码形状错误
        if "cache_position" in kwargs:
            cache_position = kwargs["cache_position"]
            if cache_position is not None:
                model_inputs["cache_position"] = cache_position[-input_ids.shape[1]:]

        return model_inputs

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prepare_mtp_position_ids(
        self,
        hidden_states: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        past_key_values: Optional[Cache],
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Qwen3.5 uses MRoPE with position_ids that can be:
          - 2D [batch, seq_len]  → expand to 4D [4, batch, seq_len]
          - 4D [4, batch, seq_len] already (multimodal)
          - None → generate from cache length

        Returns (text_position_ids, rope_position_ids) where
          text_position_ids: [batch, seq_len]   used for causal mask
          rope_position_ids: [3, batch, seq_len] used for rotary embeddings
        """
        batch_size, seq_len = hidden_states.shape[:2]

        if position_ids is None:
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            pos = torch.arange(seq_len, device=hidden_states.device) + past_seen
            position_ids = pos.view(1, 1, -1).expand(4, batch_size, -1)

        if position_ids.ndim == 2:
            # [batch, seq_len] → [4, batch, seq_len]
            position_ids = position_ids[None, ...].expand(4, batch_size, -1)

        # Split text pos (for mask) from the three spatial dims (for RoPE)
        text_position_ids = position_ids[0]   # [batch, seq_len]
        rope_position_ids = position_ids[1:]  # [3, batch, seq_len]

        return text_position_ids, rope_position_ids

    def _build_mtp_causal_mask(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache],
        text_position_ids: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """
        Build the 4D additive causal mask for the MTP attention layer.
        Falls back to a hand-crafted mask if create_causal_mask is unavailable.
        """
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
                pass  # fall through to manual construction

        # ---- Fallback: manual 4D causal mask ----
        batch_size, seq_len, _ = hidden_states.shape
        past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
        total_len = seq_len + past_seen
        dtype = hidden_states.dtype
        device = hidden_states.device
        min_val = torch.finfo(dtype).min

        # Start with a fully masked additive mask [batch, 1, seq_len, total_len]
        mask = torch.full((batch_size, 1, seq_len, total_len), min_val, dtype=dtype, device=device)

        # Apply causal pattern: query i can attend to keys 0 … past_seen+i
        for i in range(seq_len):
            mask[:, :, i, : past_seen + i + 1] = 0.0

        # Apply padding from the 2D attention_mask (1=attend, 0=ignore)
        if attention_mask is not None and attention_mask.ndim == 2:
            pad = (1.0 - attention_mask.to(dtype)) * min_val  # [batch, total_len]
            mask = mask + pad[:, None, None, :]

        return mask

    # ------------------------------------------------------------------
    # Public API consumed by generate.py
    # ------------------------------------------------------------------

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
        """
        Run the MTP module and return updated hidden states + KV cache.

        Args:
            input_ids:      [batch, seq_len] – the token IDs at the *current* positions
            hidden_states:  [batch, seq_len, hidden_size] – the main model's last_hidden_state
                            for the *previous* positions (post-norm)
            attention_mask: [batch, total_seq_len] – standard 2D padding mask
            position_ids:   [batch, seq_len] or [4, batch, seq_len]
            past_key_values: MTPDynamicCache from the previous decode step
            use_cache:      whether to accumulate a KV cache for the MTP layer
        """
        # ── 1. Fuse token embeddings and backbone hidden states ────────────
        inputs_embeds = self.mtp.embed_tokens(input_ids)
        inputs_embeds = self.mtp.pre_fc_norm_embedding(inputs_embeds)
        h = self.mtp.pre_fc_norm_hidden(hidden_states)
        h = self.mtp.fc(torch.cat([inputs_embeds, h], dim=-1))

        # ── 2. Set up KV cache ─────────────────────────────────────────────
        if use_cache and past_key_values is None:
            past_key_values = MTPDynamicCache()

        # ── 3. Position IDs and rotary embeddings ─────────────────────────
        text_pos_ids, rope_pos_ids = self._prepare_mtp_position_ids(h, position_ids, past_key_values)
        # Reuse the backbone's rotary_emb (same RoPE config)
        position_embeddings = self.model.rotary_emb(h, rope_pos_ids)

        # ── 4. Causal attention mask ───────────────────────────────────────
        causal_mask = self._build_mtp_causal_mask(h, attention_mask, past_key_values, text_pos_ids)

        # ── 5. Run transformer block(s) ────────────────────────────────────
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
        """
        Compute MTP logits (the 'amateur' distribution for TeGu contrastive decoding).

        Returns a CausalLMOutputWithPast whose .logits is the MTP's predicted
        token distribution, and .past_key_values is the updated MTP KV cache.
        """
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