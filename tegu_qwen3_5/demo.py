"""Generate text with a local Qwen3.5 Base checkpoint prepared by prepare.py."""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--prompt", default="The first three prime numbers are")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    checkpoint = str(args.checkpoint.resolve())
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, padding_side="left")
    model, info = AutoModelForCausalLM.from_pretrained(
        checkpoint, trust_remote_code=True, dtype=torch.bfloat16,
        device_map={"": args.device}, output_loading_info=True,
    )
    if not hasattr(model, "get_mtp_logits") or any(k.startswith("mtp.") for k in info["missing_keys"]):
        raise RuntimeError("Native MTP weights were not loaded. Check the checkpoint and run prepare.py.")
    inputs = tokenizer(args.prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(
            input_ids=inputs.input_ids, attention_mask=inputs.attention_mask,
            max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            custom_generate=str(Path(__file__).resolve().parent), trust_remote_code=True,
            mtp_alpha=args.alpha, mtp_delay=1,
        )
    print(tokenizer.decode(output[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
