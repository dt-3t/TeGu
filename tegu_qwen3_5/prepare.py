"""Create a local Qwen3.5 checkpoint directory for TeGu without editing the source."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


MODEL_FILE = Path(__file__).resolve().parents[1] / "modeling_qwen3_5_tegu.py"
MODEL_CLASS = "Qwen3_5ForCausalLMWithMTP"


def prepare(source: Path, destination: Path, copy_weights: bool = False) -> None:
    source, destination = source.resolve(), destination.resolve()
    if destination.exists() or source in destination.parents:
        raise ValueError("Choose a new destination outside the source checkpoint.")

    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config", {})
    if config.get("model_type") != "qwen3_5" or text.get("mtp_num_hidden_layers") != 1:
        raise ValueError("Expected a dense Qwen3.5 checkpoint with one native MTP layer.")

    index = source / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        keys = weight_map.keys()
        shards = set(weight_map.values())
    else:
        from safetensors import safe_open

        with safe_open(str(source / "model.safetensors"), framework="pt") as weights:
            keys = weights.keys()
        shards = {"model.safetensors"}
    if "mtp.fc.weight" not in keys or not any(k.startswith("mtp.layers.0.") for k in keys):
        raise ValueError("Missing native MTP weights. Use the original Qwen3.5 Base checkpoint.")
    for shard in shards:
        if Path(shard).name != shard or not shard.endswith(".safetensors") or not (source / shard).is_file():
            raise ValueError(f"Invalid or missing weight shard: {shard}")

    config["architectures"] = [MODEL_CLASS]
    config["auto_map"] = {
        name: f"{MODEL_FILE.stem}.{MODEL_CLASS}" for name in ("AutoModel", "AutoModelForCausalLM")
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "checkpoint"
        stage.mkdir()
        for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                     "special_tokens_map.json", "added_tokens.json", index.name):
            if (source / name).is_file() or name in {"tokenizer.json", "tokenizer_config.json"}:
                shutil.copyfile(source / name, stage / name)
        for shard in shards:
            if copy_weights:
                shutil.copyfile(source / shard, stage / shard)
            else:
                (stage / shard).symlink_to((source / shard).resolve())
        shutil.copyfile(MODEL_FILE, stage / MODEL_FILE.name)
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local Qwen3.5 Base checkpoint")
    parser.add_argument("destination", type=Path, help="New TeGu checkpoint directory")
    parser.add_argument("--copy-weights", action="store_true", help="Copy weight files instead of linking")
    args = parser.parse_args()
    prepare(args.source, args.destination, args.copy_weights)
    print(f"Prepared {args.destination.resolve()}")
