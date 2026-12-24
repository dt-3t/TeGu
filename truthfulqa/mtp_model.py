# mtp_model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.modeling_outputs import ModelOutput
from dataclasses import dataclass
from typing import Optional, Tuple
from transformers.generation.utils import GenerationMixin

RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
RESET = "\033[0m"

@dataclass
class MTPModelOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    mtp_logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None

class MTPProjector(nn.Module):
    """MTP projector head with an optional LM-head LoRA branch."""
    def __init__(self, config, lm_head_lora=False, dtype=None):
        super().__init__()
        self.config = config
        self.lm_head_lora = lm_head_lora
        
        mid_dim = self.config.hidden_size * 2
        
        # Main projector MLP
        self.projector = nn.Sequential(
            nn.Linear(self.config.hidden_size, mid_dim, bias=False),
            nn.LayerNorm(mid_dim),
            nn.SiLU(),
            nn.Linear(mid_dim, self.config.hidden_size, bias=False),
        )
        
        if dtype is not None:
            self.projector.to(dtype=dtype)

        # Optional LM-head LoRA branch
        self.lora_head = None
        if self.lm_head_lora:
            lm_head_lora_rank = 16
            self.lora_head = nn.Sequential(
                nn.Linear(self.config.hidden_size, lm_head_lora_rank, bias=False),
                nn.LayerNorm(lm_head_lora_rank),
                nn.SiLU(),
                nn.Linear(lm_head_lora_rank, self.config.vocab_size, bias=False),
            )
            if dtype is not None:
                self.lora_head.to(dtype=dtype)

        self._init_weights()

    def _init_weights(self):
        # Initialize projector weights
        for m in self.projector.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in', nonlinearity='relu')
        # Zero-initialize the final projection to minimize initial perturbation
        nn.init.zeros_(self.projector[-1].weight)
        
        # Initialize optional LoRA weights
        if self.lora_head is not None:
             for m in self.lora_head.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in', nonlinearity='relu')

    def forward(self, x):
        """Returns (mtp_features, lora_delta), where lora_delta is None if LoRA is disabled."""
        mtp_features = self.projector(x)
        
        lora_delta = None
        if self.lora_head is not None:
            lora_delta = self.lora_head(mtp_features)
            
        return mtp_features, lora_delta

class QwenWithMTP(nn.Module):
    def __init__(self, model_path, alpha=0.5, beta=0.1, apply_contrast=False, lm_head_lora=False, **kwargs):
        super().__init__()
        self.base_model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
        self.config = self.base_model.config
        
        self.apply_contrast = apply_contrast
        self.alpha = alpha 
        self.beta = beta

        print(f"{GREEN}Init QwenWithMTP with apply_contrast={apply_contrast}, alpha={alpha}, beta={beta}{RESET}")
        
        # Freeze base model parameters
        for param in self.base_model.parameters():
            param.requires_grad = False
            
        # Initialize MTP module (projector and optional LoRA)
        self.mtp_module = MTPProjector(
            config=self.config, 
            lm_head_lora=lm_head_lora, 
            dtype=self.base_model.dtype
        )

    @property
    def device(self):
        return self.base_model.device

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_model, name)

    def generate(self, *args, **kwargs):
        return GenerationMixin.generate(self, *args, **kwargs)

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return self.base_model.prepare_inputs_for_generation(*args, **kwargs)

    def compute_contrast_logits(self, expert_logits, amateur_logits, alpha=None, beta=None):
        # log_softmax + apc
        curr_alpha = alpha if alpha is not None else self.alpha
        curr_beta = beta if beta is not None else self.beta

        expert_log_probs = F.log_softmax(expert_logits, dim=-1)
        amateur_log_probs = F.log_softmax(amateur_logits, dim=-1)

        diff_log_probs = (1 + curr_alpha) * expert_log_probs - curr_alpha * amateur_log_probs

        if curr_beta > 0:
            expert_probs = torch.exp(expert_log_probs)
            expert_max_probs, _ = torch.max(expert_probs, dim=-1, keepdim=True)
            
            mask = expert_probs < (curr_beta * expert_max_probs)
            diff_log_probs = diff_log_probs.masked_fill(mask, -float('inf'))

        return diff_log_probs

    def compute_contrast_logits_(self, expert_logits, amateur_logits, alpha=None, beta=0.1):
        # logits + apc
        diffs = (1 + alpha) * expert_logits - alpha * amateur_logits

        cutoff = torch.log(torch.tensor(beta)) + expert_logits.max(dim=-1, keepdim=True).values
        cd_logits = diffs.masked_fill(expert_logits < cutoff, float('-inf'))
        
        return cd_logits

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        past_key_values=None,
        labels=None,
        use_cache=None,
        output_hidden_states=None,
        return_dict=None,
        **kwargs
    ):
        with torch.no_grad():
            outputs = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                output_hidden_states=True,
                use_cache=use_cache,
                labels=labels,
                return_dict=True,
                **kwargs
            )
        
        final_logits = outputs.logits
        mtp_logits = None

        last_hidden_state = outputs.hidden_states[-1]
        
        # Ensure mtp_module is on the same device as hidden states
        target_device = last_hidden_state.device
        if next(self.mtp_module.parameters()).device != target_device:
            self.mtp_module.to(target_device)

        # Forward pass through MTP module
        mtp_features, lora_delta = self.mtp_module(last_hidden_state)
        mtp_logits = self.base_model.lm_head(mtp_features)
        if lora_delta is not None:
            mtp_logits = mtp_logits + lora_delta

        # Apply contrastive decoding when enabled
        if self.apply_contrast and input_ids.shape[1] > 1:
            valid_expert_logits = final_logits[:, 1:, :]
            valid_amateur_logits = mtp_logits[:, :-1, :]

            if valid_amateur_logits.device != valid_expert_logits.device:
                valid_amateur_logits = valid_amateur_logits.to(valid_expert_logits.device)
            
            contrasted_logits = self.compute_contrast_logits(
                valid_expert_logits, 
                valid_amateur_logits
            )
            
            final_logits = torch.cat([final_logits[:, :1, :], contrasted_logits], dim=1)

        return MTPModelOutput(
            loss=outputs.loss,
            logits=final_logits, 
            mtp_logits=mtp_logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions
        )
    
    @property
    def output_keys(self):
        return ["loss", "logits", "mtp_logits", "past_key_values", "hidden_states", "attentions"]
    
    def state_dict(self, *args, **kwargs):
        # Return only MTP module parameters (projector and optional LoRA)
        return self.mtp_module.state_dict()
    
    def load_state_dict(self, state_dict, strict=True):
        # Load only MTP module parameters
        return self.mtp_module.load_state_dict(state_dict, strict=strict)
    
    def load_mtp_projector(self, ckpt_path, map_location="cpu"):
        """Load MTP projector weights, supporting both legacy Sequential and MTPProjector formats."""
        if str(ckpt_path).endswith(".safetensors"):
            from safetensors.torch import load_file
            state_dict = load_file(str(ckpt_path), device=str(map_location))
        else:
            state_dict = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        
        # Check whether keys already have the 'projector.' prefix
        has_prefix = any(k.startswith("projector.") for k in state_dict.keys())
        
        if not has_prefix:
            print(f"{YELLOW}Warning: Loading legacy weights (no 'projector.' prefix). Attempting to map keys.{RESET}")
            # Map legacy Sequential keys (e.g. "0.weight", "1.bias") under "projector."
            new_state_dict = {}
            for k, v in state_dict.items():
                new_state_dict[f"projector.{k}"] = v
            state_dict = new_state_dict
            
        missing, unexpected = self.mtp_module.load_state_dict(
            state_dict, strict=False  # Allow loading checkpoints without LoRA weights
        )
        
        if missing:
            print(f"{YELLOW}Missing keys in loaded state_dict: {missing}{RESET}")
        if unexpected:
            print(f"{RED}Unexpected keys in loaded state_dict: {unexpected}{RESET}")