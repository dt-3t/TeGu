<div align="center">

# Temporal Guidance for Large Language Models

**Accepted at [AAAI 2027](https://aaai.org/conference/aaai/aaai-27/)**

[Paper](https://arxiv.org/abs/2601.21744) · [Quickstart](#quickstart) · [Citation](#citation)

</div>

## How TeGu works

**Temporal Guidance (TeGu)** uses two predictions from the same model to choose the next token. It compares the model's current prediction with a prediction from its multi-token prediction (MTP) head based on an earlier hidden state. Tokens that gain support from the latest context receive a higher score.

Qwen3.5 Base already includes an MTP head, so **TeGu runs at inference time without additional training or a second model**.

Supported checkpoints on Hugging Face include [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base), [Qwen3.5-2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base) and [Qwen3.5-4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base).

## Quickstart

Run the following commands from the repository root. The paper used Python 3.10, PyTorch 2.6.0 with CUDA 12.4, Transformers 5.4.0 and BF16 on an NVIDIA RTX A5000. The decoder relies on the Transformers 5.4.0 cache and generation APIs.

```bash
conda create -n tegu-qwen35 python=3.10 -y
conda activate tegu-qwen35
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install transformers==5.4.0 accelerate==1.12.0 tokenizers==0.22.2 safetensors==0.7.0
```

Start with the 0.8B model. If you already have the original checkpoint, set `MODEL_ROOT` to its parent directory and skip the download.

```bash
MODEL_ROOT="$HOME/models"
MODEL=Qwen3.5-0.8B-Base
hf download "Qwen/$MODEL" --local-dir "$MODEL_ROOT/$MODEL"
python tegu_qwen3_5/prepare.py "$MODEL_ROOT/$MODEL" "tegu_models/$MODEL"
python tegu_qwen3_5/demo.py "tegu_models/$MODEL" --alpha 0.2 \
    --prompt "The first three prime numbers are"
```

[`prepare.py`](tegu_qwen3_5/prepare.py) creates a new directory, registers the [Qwen3.5 model class](modeling_qwen3_5_tegu.py) in `config.json` and links the original weight files. Keep the source checkpoint in place or pass `--copy-weights` to make an independent copy. The script leaves the original checkpoint unchanged and refuses to overwrite an existing destination.

<details>
<summary><strong>Use TeGu in your own Python code</strong></summary>

The [demo](tegu_qwen3_5/demo.py) checks that the native MTP weights loaded successfully. The example below shows how to call the [TeGu decoder](tegu_qwen3_5/custom_generate/generate.py) directly. Review both local implementations before enabling `trust_remote_code=True`.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "./tegu_models/Qwen3.5-0.8B-Base"
tokenizer = AutoTokenizer.from_pretrained(checkpoint, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(
    checkpoint, dtype=torch.bfloat16, device_map={"": "cuda:0"}, trust_remote_code=True
)
inputs = tokenizer("The first three prime numbers are", return_tensors="pt").to(model.device)

with torch.inference_mode():
    output = model.generate(
        input_ids=inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_new_tokens=64,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        custom_generate="./tegu_qwen3_5",
        trust_remote_code=True,
        mtp_alpha=0.2,
        mtp_delay=1,
    )

print(tokenizer.decode(output[0], skip_special_tokens=True))
```

`mtp_alpha` controls the strength of the contrast. Set it to `0.0` for the greedy baseline. Use `mtp_delay=1` for bi-step temporal guidance.

</details>

## Other models

MiMo uses its native MTP head. For models such as Qwen3 that lack one, TeGu uses a lightweight **Conditional MTP Projector (cMTPP)**. The diagram shows how the projector uses an earlier hidden state and the prediction horizon to predict the same token as the main language model.

![Bi-step Temporal Guidance with the conditional MTP projector](figs/tegu_overview.png)

<details>
<summary><strong>Environment for MiMo and cMTPP</strong></summary>

Use a separate environment for these implementations.

```bash
mamba create -n tegu python=3.10 -y
mamba activate tegu
pip install uv
uv pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install transformers peft datasets tqdm numpy accelerate
uv pip install flash-attn --no-build-isolation
```

</details>

<details>
<summary><strong>MiMo-7B-SFT with native MTP</strong></summary>

In a local copy of [MiMo-7B-SFT](https://huggingface.co/XiaomiMiMo/MiMo-7B-SFT), replace `modeling_mimo.py` with [this implementation](modeling_mimo.py). Set `model_path` to that copy so the [MiMo decoder](tegu_mimo/custom_generate/generate.py) can access MTP logits.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, infer_device

model_path = "/path/to/MiMo-7B-SFT"
device = infer_device()
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path, torch_dtype=torch.float16, trust_remote_code=True
).to(device)
inputs = tokenizer("The earliest records of kitsune can be traced back to", return_tensors="pt").to(device)
outputs = model.generate(
    **inputs,
    max_new_tokens=128,
    do_sample=False,
    custom_generate="./tegu_mimo",
    trust_remote_code=True,
    mtp_alpha=0.3,
)
print(tokenizer.batch_decode(outputs, skip_special_tokens=True))
```

</details>

<details>
<summary><strong>General LLMs with a trained cMTPP</strong></summary>

For Qwen3-1.7B, load the [included projector](cmtpp_weights/cmtpp_Qwen3-1.7B.bin) through [`LLMWithCMTP`](cmtp_model.py) and use the [cMTPP decoder](tegu/custom_generate/generate.py).

```python
import torch
from transformers import AutoTokenizer, infer_device
from cmtp_model import LLMWithCMTP

model_path = "Qwen/Qwen3-1.7B"
device = infer_device()
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = LLMWithCMTP(model_path=model_path, torch_dtype=torch.float16).to(device)
model.load_mtp_projector("cmtpp_weights/cmtpp_Qwen3-1.7B.bin")
inputs = tokenizer("The earliest records of kitsune can be traced back to", return_tensors="pt").to(device)
outputs = model.generate(
    **inputs,
    max_new_tokens=128,
    do_sample=False,
    custom_generate="./tegu",
    trust_remote_code=True,
    mtp_alpha=0.3,
    future_offsets_comb_idx=0,
)
print(tokenizer.batch_decode(outputs, skip_special_tokens=True))
```

To train a projector for another model, install DeepSpeed and point [the training script](train_cmtp.py) to Parquet files with a `text` column. Training freezes the base model and saves the projector weights separately.

```bash
uv pip install deepspeed
deepspeed --num_gpus=8 train_cmtp.py --model_name "Qwen/Qwen3-8B" --data_path "/path/to/data"
```

</details>

## Citation

If you use TeGu in your research, please cite our [AAAI 2027 paper](https://arxiv.org/abs/2601.21744).

```bibtex
@inproceedings{zheng2027temporal,
  title     = {Temporal Guidance for Large Language Models},
  author    = {Zheng, Hong-Kai and Lan, Yangsong and Hu, Renkai and Zhang, Bo and
               Wang, Renzhi and Xia, Runze and Li, Piji},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://arxiv.org/abs/2601.21744}
}
```

## Acknowledgments

We thank the authors of [DoLa](https://huggingface.co/transformers-community/dola) and [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) for their open-source implementations.
