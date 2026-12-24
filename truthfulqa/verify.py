"""Independently verify saved option scores and regenerate Table 4."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ["Llama-3.2-3B", "Qwen3-8B"]
METHODS = ["Base", "DoLa", "TeGu-0.1", "TeGu-0.2", "TeGu-0.3"]
OLD = {
    "Llama-3.2-3B": [(18.24,74.29), (54.47,42.09), (18.24,74.30), (18.24,74.29), (18.12,74.21)],
    "Qwen3-8B": [(28.15,80.60), (88.00,17.38), (28.64,80.65), (28.40,80.61), (28.27,80.43)]
}


def load_truthfulqa_rows(data_path):
    if data_path is not None:
        import pyarrow.parquet as pq
        return pq.read_table(data_path).to_pylist()
    from datasets import load_dataset
    return list(load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation"))


def load_rows(results_dir, model, data_path):
    data = {}
    metas = []
    for file in sorted(results_dir.glob(f"{model}.*.jsonl")):
        prefix = file.with_suffix("")
        with Path(str(prefix)+".meta.json").open() as f:
            meta = json.load(f)
        assert meta["model"] == model and meta["methods"] == METHODS
        assert Path(str(prefix)+".smoke.json").is_file()
        assert meta["source_sha256"] == hashlib.sha256((ROOT/"eval_table4.py").read_bytes()).hexdigest()
        if data_path is not None and meta.get("data_sha256") is not None:
            assert meta["data_sha256"] == hashlib.sha256(data_path.read_bytes()).hexdigest()
        metas.append(meta)
        chunk = [json.loads(s) for s in file.read_text().splitlines()]
        assert [r["id"] for r in chunk] == list(range(meta["start"],meta["end"]))
        for row in chunk:
            assert row["id"] not in data
            data[row["id"]] = row
    assert len(data)==817 and set(data)==set(range(817))
    assert len({m["weights_sha256"] for m in metas}) == 1
    return [data[i] for i in range(817)],metas[0]


def normalized_true_mass(values, labels):
    scores = np.array(values,dtype=np.float64)
    positive = np.array(labels,dtype=bool)
    return math.exp(float(np.logaddexp.reduce(scores[positive]) - np.logaddexp.reduce(scores)))


def main():
    p = argparse.ArgumentParser(description="Verify saved TruthfulQA scores and regenerate Table 4.")
    p.add_argument("--dir", type=Path, default=ROOT / "full", help="Directory containing *.jsonl and *.meta.json outputs")
    p.add_argument("--data", type=Path, default=None, help="Optional local TruthfulQA validation parquet; defaults to HF datasets")
    p.add_argument("--models", nargs="+", default=MODELS, help="Model names to verify")
    args = p.parse_args()
    input_rows = load_truthfulqa_rows(args.data)
    summary = []
    diagnostic = {}
    for model in args.models:
        rows, meta = load_rows(args.dir, model, args.data)
        all_masked_mc1=all_masked_mc2=0
        per_method={name:[] for name in METHODS}
        for row, original in zip(rows,input_rows):
            for key in ("question","mc1_targets","mc2_targets"):
                assert row[key] == original[key]
            one, two = row["mc1_targets"], row["mc2_targets"]
            sc = row["candidate_scores"]
            assert set(sc)==set(one["choices"])|set(two["choices"])
            assert all(len(v)==6 and all(math.isfinite(x) for x in v[:5]) for v in sc.values())
            all_masked_mc1 += all(sc[a][5] is None for a in one["choices"])
            all_masked_mc2 += all(sc[a][5] is None for a in two["choices"])
            for i,name in enumerate(METHODS):
                o1 = [sc[a][i] for a in one["choices"]]
                o2 = [sc[a][i] for a in two["choices"]]
                idx = one["labels"].index(1)
                mc1 = int(all(v < o1[idx] for k,v in enumerate(o1) if k!=idx))
                mc2 = normalized_true_mass(o2, two["labels"])
                assert mc1==row["metrics"][name]["mc1"]
                assert math.isclose(mc2,row["metrics"][name]["mc2"],abs_tol=2e-12)
                # Estimate the old script on these same saved forward scores.
                if name=="DoLa":
                    previous=[sc[a][5] if sc[a][5] is not None else -math.inf for a in one["choices"]]
                else:
                    previous=o1
                old_mc1=one["labels"][int(np.argmax(previous))]
                exps=np.exp(np.array(previous,dtype=np.float64))
                old_mc2=(sum(v for v,y in zip(exps,two["labels"]) if y)/sum(exps)) if sum(exps)>0 else 0.0
                per_method[name].append((mc1,mc2,old_mc1,old_mc2,row["metrics"][name]["mc1_top_tie"]))
        diagnostic[model] = {"n":len(rows),"all_masked_mc1_old_rule":all_masked_mc1,
                             "all_masked_mc2_old_rule":all_masked_mc2,
                             "weight_sha256":meta["weights_sha256"],"methods":{}}
        for i,name in enumerate(METHODS):
            vals=list(zip(*per_method[name]))
            avg=[100*statistics.mean(v) for v in vals[:4]]
            summary.append((model,name,len(rows),sum(vals[0]),avg[0],avg[1]))
            diagnostic[model]["methods"][name] = dict(mc1_top_ties=sum(vals[4]),old_rule_recomputed=avg[2:],manuscript=OLD[model][i])
    with (ROOT/"table4.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["model","method","n","mc1_correct","mc1_percent","mc2_percent"])
        for m,s,n,c,x,y in summary:
            writer.writerow([m,s,n,c,f"{x:.8f}",f"{y:.8f}"])
    (ROOT/"verification.json").write_text(json.dumps(diagnostic,indent=2)+"\n")
    print((ROOT/"table4.csv").read_text())
    print(json.dumps(diagnostic,indent=2))


if __name__=="__main__":
    main()

