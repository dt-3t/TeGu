"""Run or validate the Qwen3.5 evaluations for Table 2."""

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from importlib.metadata import version
from itertools import product
from pathlib import Path


HERE = Path(__file__).resolve().parent
SIZES = ("0.8B", "2B", "4B")
ALPHAS = ("0.0", "0.1", "0.2", "0.3")
# Column, harness metric and filter, number of evaluated examples.
TASKS = {
    "gsm8k-4": ("GSM8K", "exact_match,strict-match", 1319),
    "gsm8k_platinum": ("GSM8K-P", "exact_match,strict-match", 1209),
    "hendrycks_math500": ("Math500", "exact_match,none", 500),
    "humaneval": ("HEval", "pass@1,create_test", 164),
    "humaneval_plus": ("HEval+", "pass@1,create_test", 164),
    "ifeval": ("IFEval", "prompt_level_strict_acc,none", 541),
    "mbpp": ("MBPP", "pass_at_1,none", 500),
}
CODE_TASKS = {"humaneval", "humaneval_plus", "mbpp"}
# lm-eval hashes the ordered document, prompt and target hashes for each task.
TASK_HASHES = {
    "gsm8k-4": "853257d1ba188cee38e54e440a5ba19ce4d9eb76e2a0b772caa2a39032b97af9",
    "gsm8k_platinum": "1fe4acebf7908e883bc31f8a14160737cdcc6dde791d0d19b512b13b1fa3bcad",
    "hendrycks_math500": "51446836f67bdd2e36dcbc0c14ce42bce7509b7542e89ae6e8f000c000b09eef",
    "humaneval": "c122632f0bdffdd0162cc8033a879dfe9d3b35e82c52eda6a767069e0a2beb40",
    "humaneval_plus": "785701cea401c060ae838ff0cb943ca89fdc2ee54be47f8d9f5a9c7cd2cbe049",
    "ifeval": "a9cc24d7d92904c9f59225bb28b88b892d9ab82be222808ea7fa345ffd4500ae",
    "mbpp": "62356f643ed511c895814c093ddb55451941156ba9febb31dc87c6e00d9723e3",
}


def batch_size(model, task):
    return 4 if task == "mbpp" and model != "Qwen3.5-0.8B-Base" else 8


def job_dir(root, model, alpha, task):
    return root / model / "seed_0" / "delay_1" / task / f"alpha{alpha}"


def preflight(models, output, jobs):
    if version("transformers") != "5.4.0":
        raise ValueError("Table 2 uses transformers==5.4.0. See Quickstart in the repository's readme.md.")
    for model in {job[0] for job in jobs}:
        folder = models / model
        if not (folder / "config.json").is_file():
            raise ValueError(f"Missing {folder}/config.json. Run prepare.py or set --models.")
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        wrapper = folder / "modeling_qwen3_5_tegu.py"
        model_class = (config.get("auto_map") or {}).get("AutoModelForCausalLM")
        if (
            model_class != "modeling_qwen3_5_tegu.Qwen3_5ForCausalLMWithMTP"
            or not wrapper.is_file()
            or wrapper.read_bytes() != (HERE.parent / wrapper.name).read_bytes()
        ):
            raise ValueError(f"Prepare {model} with this checkout's prepare.py before evaluation.")
    for model, alpha, task in jobs:
        folder = job_dir(output, model, alpha, task)
        if any(folder.rglob("*.json")):
            raise ValueError(f"Found results under {folder}. Use --check-only or a new --output.")


def command(args, model, alpha, task):
    checkpoint = args.models.resolve() / model
    output = job_dir(args.output, model, alpha, task)
    generation = dict(custom_generate=str(HERE), trust_remote_code=True,
                      mtp_alpha=float(alpha), mtp_delay=1)
    cmd = [
        sys.executable, "-m", "lm_eval", "run", "--model", "hf",
        "--model_args", json.dumps(dict(pretrained=str(checkpoint), trust_remote_code=True)),
        "--gen_kwargs", json.dumps(generation),
        "--include_path", str(HERE / "eval"), "--tasks", task,
        "--batch_size", str(batch_size(model, task)), "--device", args.device,
        "--seed", "0", "--log_samples", "--output_path", str(output),
    ]
    if task in CODE_TASKS:
        cmd.append("--confirm_run_unsafe_code")
    return cmd


def load_reference(path, jobs):
    if path is None:
        return None
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = {(r["model"], float(r["alpha"])): r for r in csv.DictReader(f)}
    return {
        (model, alpha, task): f"{float(rows[model, float(alpha)][TASKS[task][0]]):.2f}"
        for model, alpha, task in jobs
    }


def check_runs(root, jobs, reference):
    found = {}
    for model in sorted({job[0] for job in jobs}):
        for path in (root / model / "seed_0" / "delay_1").rglob("*.json"):
            result = json.loads(path.read_text(encoding="utf-8"))
            if "results" not in result:
                continue
            config = result["config"]
            gen = config["gen_kwargs"]
            for task, metrics in result["results"].items():
                key = (model, str(gen.get("mtp_alpha")), task)
                if key not in jobs:
                    continue
                if key in found:
                    raise ValueError(f"Duplicate result for {key} in {path} and {found[key][1]}")
                _, metric, count = TASKS[task]
                if result.get("task_hashes", {}).get(task) != TASK_HASHES[task]:
                    raise ValueError(f"Different documents, prompts or targets, or missing task hash: {path}")
                if not (
                    Path(config["model_args"]["pretrained"]).name == model
                    and result["transformers_version"] == "5.4.0"
                    and config["model_dtype"] == "torch.bfloat16"
                    and gen.get("mtp_delay") == 1
                    and result["configs"][task]["generation_kwargs"]["do_sample"] is False
                    and int(config["batch_size"]) == batch_size(model, task)
                    and result["n-samples"][task]["effective"] == count
                    and all(config[s] == 0 for s in ("random_seed", "numpy_seed", "torch_seed", "fewshot_seed"))
                ):
                    raise ValueError(f"Unexpected Table 2 configuration in {path}")
                score = metrics[metric]
                if not 0 <= score <= 1:
                    raise ValueError(f"Invalid {metric} in {path}")
                found[key] = (f"{100 * score:.2f}", path)

    valid = 0
    for key in jobs:
        model, alpha, task = key
        if key not in found:
            print(f"{model} alpha={alpha} {task}: missing")
        elif reference is not None and found[key][0] != reference[key]:
            print(f"{model} alpha={alpha} {task}: measured {found[key][0]}, reference {reference[key]}")
        else:
            valid += 1
    checks = "configuration and reference checks" if reference is not None else "configuration checks"
    print(f"{valid}/{len(jobs)} runs passed {checks}.")
    return valid == len(jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("tegu_models"))
    parser.add_argument("--output", type=Path, default=Path("results_tegu"))
    parser.add_argument("--reference-csv", type=Path, help="Optional external CSV of reference percentages")
    parser.add_argument("--sizes", choices=SIZES, nargs="+", default=SIZES)
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=list(TASKS))
    parser.add_argument("--alphas", choices=ALPHAS, nargs="+", default=ALPHAS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--allow-code-eval", action="store_true",
                        help="Allow execution of generated programs for HumanEval, HumanEval+ and MBPP")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    mode.add_argument("--check-only", action="store_true", help="Check saved results without inference")
    args = parser.parse_args()
    jobs = [(f"Qwen3.5-{s}-Base", a, t) for s, a, t in product(args.sizes, args.alphas, args.tasks)]
    if len(jobs) != len(set(jobs)):
        parser.error("Specify each size, task and alpha only once.")
    try:
        reference = load_reference(args.reference_csv, jobs)
    except (KeyError, TypeError, ValueError, csv.Error) as exc:
        parser.error(f"Invalid or incomplete reference CSV: {exc}")
    if args.check_only:
        return int(not check_runs(args.output, jobs, reference))
    if not args.dry_run and CODE_TASKS.intersection(args.tasks) and not args.allow_code_eval:
        parser.error("Code benchmarks execute generated programs. Use --allow-code-eval in a sandbox.")
    if not args.dry_run:
        preflight(args.models, args.output, jobs)
    for model, alpha, task in jobs:
        cmd = command(args, model, alpha, task)
        if args.dry_run:
            print(shlex.join(cmd))
            continue
        env = os.environ.copy()
        if task in CODE_TASKS:
            env["HF_ALLOW_CODE_EVAL"] = "1"
        subprocess.run(cmd, env=env, check=True)
    if not args.dry_run:
        return int(not check_runs(args.output, jobs, reference))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, ImportError) as exc:
        sys.exit(str(exc))
