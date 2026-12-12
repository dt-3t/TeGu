"""
TeGu (Temporal Guidance) decoding for Qwen3.5.

引入了 mtp_delay 参数。
"""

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


# ---------------------------------------------------------------------------
# 对比解码工具函数
# ---------------------------------------------------------------------------

def compute_contrast_logits(expert_logits, amateur_logits, alpha=0.5, beta=0.1):
    # log_softmax + apc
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

# ---------------------------------------------------------------------------
# Cache 辅助函数
# ---------------------------------------------------------------------------

def truncate_mtp_cache(cache, keep_len: int):
    """
    截断 MTP 的 KV Cache，保留前 keep_len 个位置。
    极致安全兼容版：放弃反射，精准适配各版本 transformers 的缓存数据结构。
    """
    if cache is None:
        return cache
    
    # 策略 1: 官方推荐 API（适用于 transformers 较新版本）
    # DynamicCache 或 DynamicLayer 现在通常自带 crop() 方法用于回退
    if hasattr(cache, "crop") and callable(cache.crop):
        try:
            cache.crop(keep_len)
            return cache
        except Exception:
            pass

    # 策略 2: 适用于引入了 self.layers 架构的中间/最新版本
    if hasattr(cache, "layers") and isinstance(cache.layers, list):
        for layer in cache.layers:
            # 有些 layer 暴露了 crop()
            if hasattr(layer, "crop") and callable(layer.crop):
                layer.crop(keep_len)
            # 有些 layer 暴露了直接存储张量的 keys 和 values 属性
            elif hasattr(layer, "keys") and hasattr(layer, "values"):
                if layer.keys is not None:
                    layer.keys = layer.keys[..., :keep_len, :]
                if layer.values is not None:
                    layer.values = layer.values[..., :keep_len, :]
                    
        # 手动更新外部的 seen_tokens 计数器
        if hasattr(cache, '_seen_tokens'):
            cache._seen_tokens = keep_len
        return cache

    # 策略 3: 适用于旧版本 (如 <= 4.40) 传统的列表型 DynamicCache
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        if isinstance(cache.key_cache, list):
            for i in range(len(cache.key_cache)):
                cache.key_cache[i] = cache.key_cache[i][..., :keep_len, :]
                cache.value_cache[i] = cache.value_cache[i][..., :keep_len, :]
                
        if hasattr(cache, '_seen_tokens'):
            cache._seen_tokens = keep_len
        return cache

    return cache

# ---------------------------------------------------------------------------
# TeGu decoding loop
# ---------------------------------------------------------------------------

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
    # 获取 mtp_delay，默认为 1
    mtp_delay = getattr(generation_config, "mtp_delay", model_kwargs.pop("mtp_delay", 1))

    if getattr(generation_config, "num_beams", 1) != 1:
        raise ValueError("TeGu decoding only supports num_beams == 1")

    # ── 解包 generation config ───────────────────────────────────────────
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

    # ── 初始化 cache_position ──────────────────────────────────────────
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

    # ── MTP 状态管理 ──────────────────────────────────────────────────────
    mtp_past_key_values = None   
    is_prefill_step = True
    
    # 全局历史缓冲，用于支持 delay
    expert_h_buffer = []       # 保存每一步的专家隐状态 [batch, 1, hidden]
    prev_canonical_len = 0     # 记录上一轮干净 Cache 的长度
    full_position_ids = None   # 记录全局的 position_ids
    full_cache_position = None # 记录全局的 cache_position

    # ── 主生成循环 ───────────────────────────────────────────────
    while model._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):

        # ── 1. 主模型（专家）Forward ─────────────────────────────────────
        model_inputs = model.prepare_inputs_for_generation(input_ids, **model_kwargs)
        outputs = model(
            **model_inputs,
            return_dict=True,
            output_hidden_states=True,
        )
        expert_logits = outputs.logits[:, -1, :].float()
        last_hidden_state = outputs.hidden_states[-1] # 当前步的主模型隐藏状态

        # ── 2. 更新全局状态缓冲 ─────────────────────────────────────────
        if is_prefill_step:
            # Prefill 阶段将所有 token 的专家状态逐个切片存入 buffer
            for i in range(last_hidden_state.shape[1]):
                expert_h_buffer.append(last_hidden_state[:, i:i+1, :].clone())
            full_position_ids = model_inputs.get("position_ids")
            full_cache_position = model_inputs.get("cache_position")
        else:
            # Decode 阶段将新的 1 个 token 专家状态追加进去
            expert_h_buffer.append(last_hidden_state[:, -1:, :].clone())
            if full_position_ids is not None and model_inputs.get("position_ids") is not None:
                full_position_ids = torch.cat([full_position_ids, model_inputs["position_ids"]], dim=-1)
            if full_cache_position is not None and model_inputs.get("cache_position") is not None:
                full_cache_position = torch.cat([full_cache_position, model_inputs["cache_position"]], dim=-1)

        # t 表示当前拥有的历史 token 最高索引 (0-based)
        t = input_ids.shape[1] - 1

        # ── 3. MTP (业余) 前向推演 ───────────────────────────────────────
        if t == 0:
            # 第一步如果没有历史 token，则无法进行 MTP，回退为专家分布
            amateur_logits = expert_logits
        else:
            # 标准（干净）Cache 的最大长度：减去 mtp_delay 的安全锚点
            canonical_len = max(0, t - mtp_delay)

            # (a) 清除上一轮 Decode 的“业余污染”，回退到上一次的干净状态
            mtp_past_key_values = truncate_mtp_cache(mtp_past_key_values, prev_canonical_len)

# (b) 推进标准 Cache：如果锚点向前移动了，则安全地使用专家隐状态进行计算
            if canonical_len > prev_canonical_len:
                can_start = prev_canonical_len + 1
                can_end = canonical_len + 1

                can_inputs = {
                    "input_ids": input_ids[:, can_start : can_end],
                    "hidden_states": torch.cat(expert_h_buffer[can_start - 1 : can_end - 1], dim=1),
                    # MTP 的有效序列跳过了主模型的第 0 个 token
                    # 因此 mask 必须从索引 1 开始切片，确保与 MTP 内部真实的 KV 长度对齐
                    "attention_mask": model_inputs["attention_mask"][:, 1 : can_end],
                }
                
                # 位置编码和缓存写入位置必须相对主模型减 1，以对齐 Temporal Shift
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

            # (c) 业余推演阶段：从最新的锚点开始，用自己预测的隐状态向后推演 mtp_delay 步
            h_in = expert_h_buffer[canonical_len] # 锚点的专家状态

            for j in range(canonical_len + 1, t + 1):
                amateur_inputs = {
                    "input_ids": input_ids[:, j : j+1],
                    "hidden_states": h_in,  # <== 这里使用的是上一步 MTP 自己的输出
                    # 同样从索引 1 开始切片，总长度刚好等于 j
                    "attention_mask": model_inputs["attention_mask"][:, 1 : j+1],
                }
                
                # 同理减 1 对齐
                if full_position_ids is not None:
                    amateur_inputs["position_ids"] = full_position_ids[..., j : j+1] - 1
                if full_cache_position is not None:
                    amateur_inputs["cache_position"] = full_cache_position[..., j : j+1] - 1

                # ... 后续 is_last_step 逻辑保持不变 ...

                is_last_step = (j == t)
                if is_last_step:
                    # 最后一步获取 logits 用于分布对比
                    mtp_output = model.get_mtp_logits(
                        **amateur_inputs,
                        past_key_values=mtp_past_key_values,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    amateur_logits = mtp_output.logits[:, -1, :].float()
                    mtp_past_key_values = mtp_output.past_key_values
                else:
                    # 递推步只获取 hidden_states，并作为下一次的 h_in
                    mtp_output = model.get_mtp_hidden_states(
                        **amateur_inputs,
                        past_key_values=mtp_past_key_values,
                        use_cache=True,
                    )
                    mtp_past_key_values = mtp_output.past_key_values
                    h_in = mtp_output.last_hidden_state[:, -1:, :]

        is_prefill_step = False

        # ── 4. 对比解码逻辑 ───────────────────────────────────────────
        next_token_logits = compute_contrast_logits(
            expert_logits, amateur_logits, alpha=mtp_alpha
        )
        next_token_logits = next_token_logits.to(input_ids.device)
        next_token_scores = logits_processor(input_ids, next_token_logits)

        if return_dict_in_generate and output_scores:
            scores += (next_token_scores,)
        if return_dict_in_generate and output_logits:
            raw_logits += (expert_logits,)

        # ── 5. 采样 / 选取最大值 ────────────────────────────────────────────────
        if do_sample:
            probs = F.softmax(next_token_scores, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            next_tokens = torch.argmax(next_token_scores, dim=-1)

        # 为已完成的序列替换为 pad_token_id
        if has_eos_stopping:
            next_tokens = next_tokens * unfinished + pad_token_id * (1 - unfinished)

        # ── 6. 追加 token 并更新状态 ──────────────────────────────────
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


# ---------------------------------------------------------------------------
# 公开调用入口
# ---------------------------------------------------------------------------

def generate(model, *args, **kwargs) -> torch.LongTensor:
    """
    TeGu generate() for Qwen3_5ForCausalLMWithMTP.

    支持额外参数:
        mtp_alpha (float, default 0.5): 对比解码信号强度
        mtp_delay (int, default 1): MTP 的业余状态推演深度
    """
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