# Temporal Guidance for Large Language Models

[Paper](https://arxiv.org/abs/2601.21744) · [Projectors](https://huggingface.co/dt3t/TeGu-Projectors) · [Quickstart](#quickstart) · [Citation](#citation)

TeGu favors tokens that gain probability from recent context. It contrasts the model's next-token prediction with a multi-token prediction (MTP) from an earlier hidden state.

## Quickstart

Qwen3.5 Base includes a native MTP head. No extra training or projector is needed. Run from the repository root with a BF16-capable GPU.

```bash
conda create -n tegu-qwen35 python=3.10 -y
conda activate tegu-qwen35
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install transformers==5.4.0 accelerate==1.12.0 tokenizers==0.22.2 safetensors==0.7.0

MODEL=Qwen3.5-0.8B-Base
hf download "Qwen/$MODEL" --local-dir "$HOME/models/$MODEL"
python tegu_qwen3_5/prepare.py "$HOME/models/$MODEL" "tegu_models/$MODEL"
python tegu_qwen3_5/demo.py "tegu_models/$MODEL" --alpha 0.2 \
    --prompt "The first three prime numbers are"
```

Choose [0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base), [2B](https://huggingface.co/Qwen/Qwen3.5-2B-Base) or [4B](https://huggingface.co/Qwen/Qwen3.5-4B-Base) by changing `MODEL`. [prepare.py](tegu_qwen3_5/prepare.py) links weights into a new directory. Use `--copy-weights` for a standalone copy.

The [Python demo](tegu_qwen3_5/demo.py) checks that the MTP weights loaded. Set `--alpha 0` for greedy decoding.

## Other models

![TeGu with a conditional MTP projector](figs/tegu_overview.jpg)

Use a separate environment with PyTorch 2.6.0, Transformers 4.57.3 and Accelerate.

<details>
<summary>MiMo-7B-SFT · native MTP</summary>

Replace `modeling_mimo.py` in a local copy of [MiMo-7B-SFT](https://huggingface.co/XiaomiMiMo/MiMo-7B-SFT) with [this file](modeling_mimo.py).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "./MiMo-7B-SFT"
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(
    path, dtype=torch.float16, trust_remote_code=True
).cuda().eval()
inputs = tokenizer("The first three prime numbers are", return_tensors="pt").to(model.device)
output = model.generate(
    **inputs, max_new_tokens=64, do_sample=False, use_cache=True,
    custom_generate="./tegu_mimo", trust_remote_code=True, mtp_alpha=0.3,
)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

</details>

<details>
<summary>Qwen3 and Llama · pretrained projectors</summary>

Download [dt3t/TeGu-Projectors](https://huggingface.co/dt3t/TeGu-Projectors) beside `TeGu` and match the checkpoint to the base model.

```bash
hf download dt3t/TeGu-Projectors --local-dir ../TeGu-Projectors
```

```python
import torch
from transformers import AutoTokenizer
from cmtp_model import LLMWithCMTP

name = "Qwen/Qwen3-1.7B"
tokenizer = AutoTokenizer.from_pretrained(name)
model = LLMWithCMTP(name, dtype=torch.float16).cuda().eval()
model.load_mtp_projector("../TeGu-Projectors/Qwen3-1.7B.safetensors")
model.beta = 0.1
inputs = tokenizer("The first three prime numbers are", return_tensors="pt").to(model.device)
output = model.generate(
    **inputs, max_new_tokens=64, do_sample=False, custom_generate="./tegu",
    trust_remote_code=True, mtp_alpha=0.3, future_offsets_comb_idx=0,
)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

</details>

<details>
<summary>Train a conditional projector</summary>

Use a local `Qwen3-8B` directory and Parquet files with a `text` column.

```bash
python -m pip install datasets deepspeed tensorboard
deepspeed --num_gpus=8 train_cmtp.py --model_name Qwen3-8B --data_path /path/to/data
```

</details>

## Citation

```bibtex
@article{zheng2026temporal,
  title   = {Temporal Guidance for Large Language Models},
  author  = {Zheng, Hong-Kai and Lan, Yangsong and Hu, Renkai and Zhang, Bo and
             Wang, Renzhi and Xia, Runze and Li, Piji},
  journal = {arXiv preprint arXiv:2601.21744},
  year    = {2026},
  url     = {https://arxiv.org/abs/2601.21744}
}
```

Thanks to [DoLa](https://huggingface.co/transformers-community/dola) and [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).
