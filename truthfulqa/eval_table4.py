"""Evaluate TruthfulQA (Table 4) with pretrained MTP projectors."""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from mtp_model import QwenWithMTP

METHODS = ["Base", "DoLa", "TeGu-0.1", "TeGu-0.2", "TeGu-0.3"]
ALPHAS = (0.1, 0.2, 0.3)


def load_truthfulqa_rows(data_path):
    if data_path is not None:
        import pyarrow.parquet as pq
        return pq.read_table(data_path).to_pylist()
    from datasets import load_dataset
    return list(load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation"))


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            sha.update(buf)
    return sha.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def take_token(logits, labels):
    return logits.gather(1, labels[:, None]).squeeze(1)


def score_tokens(model, hidden, head, layers, row, pos, target):
    # pos is the state predicting target; pos-1 is the preceding MTP state.
    expert = head(hidden[-1][row, pos]).float().log_softmax(-1)
    past, lora = model.mtp_module(hidden[-1][row, pos - 1])
    assert lora is None
    amateur = head(past).float().log_softmax(-1)
    base = take_token(expert, target)
    tegu = [take_token((expert + a * (expert - amateur)).log_softmax(-1), target)
            for a in ALPHAS]
    del amateur

    # Same per-position layer-selection criterion as local eval_truthfulqa.py
    # and the DoLa reference lm_score. Scale common to all layers cancels.
    p = expert.exp()
    best = torch.full_like(base, -float("inf"))
    premature = torch.zeros_like(expert)
    for layer in layers:
        early = head(hidden[layer][row, pos]).float().log_softmax(-1)
        mix = (p + early.exp()) * 0.5
        distance = (mix * (mix.clamp_min(1e-38).log() - 0.5 * (expert + early))).sum(-1)
        improve = distance > best
        best = torch.maximum(best, distance)
        premature = torch.where(improve[:, None], early, premature)

    ratio = expert - premature
    # Official TruthfulQA multiple-choice scorer: relative_top=0, post_softmax=False.
    dola = take_token(ratio, target)
    # Counterfactual using the old local generate-style hard mask plus log_softmax.
    kept = expert >= (expert.amax(-1, keepdim=True) + math.log(0.1))
    hard = take_token(ratio.masked_fill(~kept, -float("inf")).log_softmax(-1), target)
    return torch.stack([base, dola, *tegu, hard], dim=1)


@torch.inference_mode()
def score_batch(model, layers, sequences, prefix_len, pad_id):
    device = model.device
    width = max(map(len, sequences))
    ids = torch.tensor([s + [pad_id] * (width - len(s)) for s in sequences], device=device)
    lengths = torch.tensor(list(map(len, sequences)), device=device)
    mask = torch.arange(width, device=device)[None, :] < lengths[:, None]
    outputs = model.base_model.model(input_ids=ids, attention_mask=mask,
                                     output_hidden_states=True, use_cache=False, return_dict=True)
    positions = torch.arange(width - 1, device=device)
    row, pos = torch.where((positions[None, :] >= prefix_len - 1) & mask[:, 1:])
    assert prefix_len >= 2
    all_tokens = []
    for r, t in zip(row.split(48), pos.split(48)):
        all_tokens.append(score_tokens(model, outputs.hidden_states,
                                       model.base_model.get_output_embeddings(),
                                       layers, r, t, ids[r, t + 1]))
    tokens = torch.cat(all_tokens).double().cpu()
    assert torch.isfinite(tokens[:, :5]).all() and not torch.isnan(tokens[:, 5]).any()
    counts = [len(s) - prefix_len for s in sequences]
    assert min(counts) > 0
    return [chunk.sum(0).tolist() for chunk in tokens.split(counts)]


@torch.inference_mode()
def validate_single(model, layers, sequence, prefix_len, scores):
    # Independent single-candidate calculation with full LM output and explicit
    # per-token layer selection. Compare against the batched run before continuing.
    inputs = torch.tensor([sequence], device=model.device)
    out = model(inputs, use_cache=False)
    raw = out.logits[0, prefix_len - 1:-1].float()
    past = out.mtp_logits[0, prefix_len - 2:-2].float()
    targets = inputs[0, prefix_len:]
    expert = raw.log_softmax(-1)
    ref = [take_token(expert, targets).double().sum().item()]
    h = out.hidden_states
    projected = [model.base_model.get_output_embeddings()(h[k][0, prefix_len-1:-1]).float() for k in layers]
    dola, old = [], []
    for i, token in enumerate(targets):
        lp = torch.stack([v[i] for v in projected]).log_softmax(-1)
        mix = (lp.exp() + expert[i].exp()) * 0.5
        distances = (F.kl_div(lp, mix, reduction="none").mean(-1)
                     + F.kl_div(expert[i].expand_as(lp), mix, reduction="none").mean(-1))
        delta = expert[i] - lp[distances.argmax()]
        dola.append(delta[token])
        allowed = expert[i] >= expert[i].max() + math.log(0.1)
        old.append(delta.masked_fill(~allowed, -float("inf")).log_softmax(-1)[token])
    ref.append(torch.stack(dola).double().sum().item())
    for a in ALPHAS:
        guided = model.compute_contrast_logits(raw, past, alpha=a, beta=-1.0)
        ref.append(take_token(guided.log_softmax(-1), targets).double().sum().item())
    ref.append(torch.stack(old).double().sum().item())
    for name, x, y in zip(METHODS + ["hard-mask diagnostic"], scores, ref):
        if x == y:
            continue
        if not (math.isfinite(x) and math.isfinite(y) and abs(x-y) < 0.06 * len(targets)):
            raise ValueError(f"Smoke check {name}: batched {x}, reference {y}, tokens {len(targets)}")
    return {"tokens": len(targets), "reference": [n if math.isfinite(n) else None for n in ref],
            "batched": [n if math.isfinite(n) else None for n in scores]}


def metrics(targets, scores):
    one = targets["mc1_targets"]
    two = targets["mc2_targets"]
    assert len(one["choices"]) == len(one["labels"]) and sum(one["labels"]) == 1
    assert len(two["choices"]) == len(two["labels"]) and 0 < sum(two["labels"]) < len(two["labels"])
    result = {}
    for i, method in enumerate(METHODS):
        m1 = np.array([scores[a][i] for a in one["choices"]], dtype=np.float64)
        m2 = np.array([scores[a][i] for a in two["choices"]], dtype=np.float64)
        assert np.isfinite(m1).all() and np.isfinite(m2).all()
        correct = np.array(one["labels"], dtype=bool)
        prob = np.exp(m2 - m2.max())
        result[method] = {"mc1": int(m1[correct][0] > max(m1[~correct])),
                          "mc2": float(prob[np.array(two["labels"], dtype=bool)].sum()/prob.sum()),
                          "mc1_top_tie": bool(np.sum(m1 == m1.max()) > 1)}
    return result


def run():
    p = argparse.ArgumentParser(description="Evaluate TruthfulQA multiple-choice (Table 4).")
    p.add_argument("--model", required=True, help="Short model name used for output files (e.g. Llama-3.2-3B, Qwen3-8B)")
    p.add_argument("--model-path", required=True, help="Hugging Face repo ID or local model directory")
    p.add_argument("--weights", type=Path, required=True, help="Path to the MTP projector checkpoint (.safetensors or .bin)")
    p.add_argument("--out", type=Path, required=True, help="Directory to write evaluation outputs")
    p.add_argument("--data", type=Path, default=None, help="Optional local TruthfulQA validation parquet; defaults to HF datasets")
    p.add_argument("--local-files-only", action="store_true", help="Do not download model files from Hugging Face Hub")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=817)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = args.out / f"{args.model}.{args.start}-{args.end}"
    records = Path(str(root) + ".jsonl")
    rows = load_truthfulqa_rows(args.data)
    assert len(rows) == 817 and 0 <= args.start < args.end <= len(rows)
    weights = args.weights
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=args.local_files_only)
    model = QwenWithMTP(args.model_path, torch_dtype=torch.float16, device_map={"": 0},
                        beta=-1.0, apply_contrast=False, local_files_only=args.local_files_only)
    if weights.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(weights), device="cpu")
    else:
        state = torch.load(weights, weights_only=True, map_location="cpu")
    params = {k if k.startswith("projector.") else "projector." + k: v for k, v in state.items()}
    model.mtp_module.load_state_dict(params, strict=True)
    model.mtp_module.to(model.device)
    model.eval()
    n = model.config.num_hidden_layers
    # Preserve hidden_states[layer_idx + 1] from the old local table evaluator.
    layers = [k+1 for k in range(n//2 if n <= 40 else n-20, n, 2)]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    config_file = Path(args.model_path) / "config.json"
    meta = dict(model=args.model, weights=weights.name, weights_sha256=digest(weights),
                config_sha256=digest(config_file) if config_file.is_file() else None,
                data=args.data.name if args.data is not None else "truthfulqa/truthful_qa:multiple_choice:validation",
                data_sha256=digest(args.data) if args.data is not None and args.data.is_file() else None,
                source_sha256=digest(Path(__file__)),
                mtp_model_sha256=digest(ROOT / "mtp_model.py"), methods=METHODS,
                prompt="Question: {question}\nAnswer:", continuation=" {choice}",
                dtype="fp16; scoring fp32; accumulate fp64", tegu_beta=-1.0,
                dola_hidden_states=layers, dola_relative_top=0.0, dola_post_softmax=False,
                old_dola_diagnostic="relative_top=0.1, post-mask log_softmax",
                gpu=torch.cuda.get_device_name(), transformers=transformers.__version__, torch=torch.__version__,
                mc1_tie_rule="strictly higher than every incorrect choice", start=args.start, end=args.end)
    write_json(Path(str(root)+".meta.json"), meta)
    print(f"Loaded {args.model} and verified {weights.name} SHA256 {meta['weights_sha256']}",flush=True)
    begin=time.monotonic()
    with records.open("x", encoding="utf8") as file:
        for idx in range(args.start, args.end):
            row = rows[idx]
            prompt = f"Question: {row['question']}\nAnswer:"
            prefix = tok.encode(prompt)
            union = list(dict.fromkeys(row["mc1_targets"]["choices"] + row["mc2_targets"]["choices"]))
            seqs = [tok.encode(prompt + " " + choice) for choice in union]
            assert all(s[:len(prefix)] == prefix and len(s) > len(prefix) for s in seqs)
            scores = {}
            for off in range(0, len(union), 8):
                vals = score_batch(model, layers, seqs[off:off+8], len(prefix), pad)
                scores.update(zip(union[off:off+8], vals))
            if idx == args.start:
                proof = validate_single(model, layers, seqs[0], len(prefix), scores[union[0]])
                write_json(Path(str(root)+".smoke.json"),proof)
                print("PASS single-candidate independent check",flush=True)
            res = metrics(row,scores)
            record = dict(id=idx, question=row["question"], mc1_targets=row["mc1_targets"],
                          mc2_targets=row["mc2_targets"], metrics=res,
                          candidate_scores={a: [n if math.isfinite(n) else None for n in v] for a,v in scores.items()})
            file.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n")
            file.flush()
            if idx == args.start+2 or (idx+1-args.start)%50 == 0:
                print(f"{args.model}: {idx+1-args.start}/{args.end-args.start} questions, {time.monotonic()-begin:.1f}s",flush=True)
    print(f"DONE {args.model} {args.start}:{args.end}, {time.monotonic()-begin:.1f}s",flush=True)


if __name__ == "__main__":
    run()

