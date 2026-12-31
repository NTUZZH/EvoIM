"""Trains EvoIM-12B or one of the compared variants.

    python scripts/finetune/train_adapter.py scripts/finetune/configs/evoim12b.yaml --dry-run
    python scripts/finetune/train_adapter.py scripts/finetune/configs/evoim12b.yaml --probe
    python scripts/finetune/train_adapter.py scripts/finetune/configs/evoim12b.yaml

--dry-run  CPU only: a small random model of the same architecture, the real tokenizer and the first two examples
           pass through every step, including the export and the check that the exported adapter is equivalent.
--probe    GPU: the longest sequences and 16 usual ones, forward and backward; prints peak memory and seconds per sequence.

The same command continues a stopped run. The result is runs/finetune/<name>/serve, the adapter for the server.

Two optional entries of a configuration file are not part of the training loop:
  data: sft_relabeled              supervised rows from sft_relabeled_{train,val}.jsonl, checked against manifest_relabeled.json (default: sft, manifest.json)
  adapters_per_epoch: 2    validation and an adapter for the server at every half epoch, in epoch_0.5/serve, epoch_1/serve, ...
The NVIDIA management library is not used; free memory comes from torch.cuda.mem_get_info.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if "--dry-run" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch  # noqa: E402
import yaml  # noqa: E402

from evoim.finetune import train as t  # noqa: E402
from evoim.finetune.chat import MODEL, tokenizer  # noqa: E402
from evoim.finetune.export import export  # noqa: E402
from evoim.finetune.records import ENGINES, LOCAL_ENGINE  # noqa: E402
from evoim.finetune.split import TRAIN  # noqa: E402

DATA = ROOT / "data/finetune"
VERSIONS = {"transformers": "5.14.1", "peft": "0.22.0"}


def check_data(data: str = "sft", engines=ENGINES) -> dict:
    """The files are those of the manifest and hold only answers of the allowed engines in training settings."""
    manifest = json.loads((DATA / f"manifest{data.removeprefix('sft')}.json").read_text())
    for name, about in manifest["files"].items():
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != about["sha256"]:
            raise SystemExit(f"{name} differs from the manifest")
        for r in t.read(DATA / name):
            if r["engine"] not in engines or r.get("rejected_engine", r["engine"]) != r["engine"] or r["setting"] not in TRAIN:
                raise SystemExit(f"{r['id']} may not be used for training")
    return manifest


def load_data(tok, config, limit=0, data="sft"):
    get = lambda name: t.read(DATA / f"{name}.jsonl", limit, (LOCAL_ENGINE,) if name.endswith("_val") else config.engines)  # noqa: E731
    sft = t.encode_sft(tok, t.select_sft(get(f"{data}_train"), config.pool))
    sft_val = t.encode_sft(tok, get(f"{data}_val"))
    if config.objective == "sft":
        return sft, [], sft_val, []
    cost = t.sample(get("pairs_cost_train"), config.max_cost_pairs, config.seed)
    validity = t.sample(get("pairs_validity_train"), config.max_validity_pairs, config.seed)
    return sft, t.encode_pairs(tok, cost + validity), sft_val, t.encode_pairs(tok, get("pairs_cost_val"))


def small_model(seed: int):
    """Random model of the same architecture with six layers, one of them a full-attention layer."""
    from transformers import AutoConfig, AutoModelForCausalLM
    c = AutoConfig.from_pretrained(MODEL, local_files_only=True)
    x = c.text_config
    x.hidden_size, x.intermediate_size, x.num_hidden_layers, x.layer_types = 32, 64, 6, x.layer_types[:6]
    x.num_attention_heads, x.num_key_value_heads, x.head_dim, x.global_head_dim = 4, 2, 8, 16
    c.vision_config = c.audio_config = None
    torch.manual_seed(seed)
    return AutoModelForCausalLM.from_config(c, dtype=torch.float32), x


def big_model(config):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    options = {}
    if config.load == "nf4":
        options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                            bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["lm_head", "embed_vision", "embed_audio", "vision_embedder"])
    return AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
                                                attn_implementation="sdpa", **options)


def fit_in_parts(model, config, folder: Path, data: tuple, parts: int, layer_types: list) -> dict:
    """The run of ``t.fit``, stopped after every part of an epoch for the validation and an adapter for the server.

    ``t.fit`` continues from its saved state and computes the learning rate from the full number of updates, so the
    updates are those of a run without stops.
    """
    per_epoch = math.ceil(len(data[0]) / config.batch_size)
    for i in range(1, parts * config.epochs + 1):
        target = folder / f"epoch_{i / parts:g}" / "serve"
        if (target / "adapter_config.json").exists() and i < parts * config.epochs:      # written last by the export
            continue
        result = t.fit(model, config, folder, *data, max_steps=round(i * per_epoch / parts))
        export(folder / "adapter", target, layer_types)
        if i < parts * config.epochs:
            (folder / "done.json").unlink()
    return result


def dry_run(config, tok, name="sft") -> None:
    from peft import PeftModel
    from safetensors.torch import load_file
    config.batch_size, config.epochs, config.sft_per_batch, config.learning_rate = 1, 1, 1, 1e-2
    data = load_data(tok, config, 2, name)
    base, x = small_model(config.seed)
    model = t.add_lora(base, config)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert count == t.expected_parameters(x.to_dict(), config.rank), "number of adapter weights"
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        if data[1]:
            t.reference(model, data[1] + data[3], folder / "reference.json")
        result = t.fit(model, config, folder, *data)
        about = export(folder / "adapter", folder / "serve", x.layer_types)
        e = data[2][0]
        with torch.no_grad():
            model.eval()
            trained = t.log_probs(model, e["prompt"], e["answer"])
            fresh = PeftModel.from_pretrained(small_model(config.seed)[0], folder / "adapter").eval()
            again = t.log_probs(fresh, e["prompt"], e["answer"])
            with fresh.disable_adapter():
                untrained = t.log_probs(fresh, e["prompt"], e["answer"])
        assert torch.allclose(trained, again, atol=1e-4) and not torch.allclose(trained, untrained, atol=1e-4)
        names = load_file(folder / "serve/adapter_model.safetensors")
        assert torch.equal(*(names[f"base_model.model.model.language_model.layers.5.self_attn.{p}_proj.lora_A.weight"] for p in "kv"))
    print(json.dumps({"dry_run": "passed", "objective": config.objective, "adapter_weights_small_model": count, **result, "export": about}))


def probe(config, model, data) -> None:
    sft, pairs = data[0], data[1]
    items = sft or [{"prompt": p["prompt"], "answer": p["chosen"]} for p in pairs]
    by_length = sorted(items, key=lambda e: len(e["prompt"]) + len(e["answer"]))
    by_answer = max(items, key=lambda e: len(e["answer"]))
    torch.cuda.reset_peak_memory_stats()
    for e in (by_length[-1], by_answer):
        t.sft_backward(model, [e])
        print(f"{len(e['prompt'])} + {len(e['answer'])} tokens: peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB allocated, "
              f"{torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GiB reserved")
    usual = [by_length[i * len(by_length) // 16] for i in range(16)]
    t.sft_backward(model, usual[:2])
    torch.cuda.synchronize()
    start = time.perf_counter()
    t.sft_backward(model, usual)
    torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / 16
    print(f"{seconds:.2f} s per sequence; {len(sft)} supervised examples, {len(pairs)} pairs, {config.epochs} epochs")
    if config.objective == "sft":
        print(f"expected training time {seconds * len(sft) * config.epochs / 3600:.1f} h")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("config", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--pool", choices=("all", "strict"), help="replaces the pool; the name of the run gets the suffix")
    p.add_argument("--max-steps", type=int, default=0)
    a = p.parse_args()
    options = yaml.safe_load(a.config.read_text())
    data_name, parts = options.pop("data", "sft"), options.pop("adapters_per_epoch", 0)
    config = t.TrainConfig(**options)
    if data_name != "sft" and config.objective != "sft":
        raise SystemExit("other data files exist for the supervised objective only")
    if a.pool and a.pool != config.pool:
        config.pool, config.name = a.pool, f"{config.name}_{a.pool}"
    torch.set_num_threads(2)
    torch.manual_seed(config.seed)
    manifest = check_data() if data_name == "sft" else check_data(data_name, config.engines)
    tok = tokenizer()
    if a.dry_run:
        return dry_run(config, tok, data_name)

    for package, wanted in VERSIONS.items():
        if version(package) != wanted:
            raise SystemExit(f"{package} {version(package)} is installed, the pipeline was checked with {wanted}")
    free, total = (v / 2 ** 30 for v in torch.cuda.mem_get_info())
    if free < config.memory_gib + 1:
        raise SystemExit(f"only {free:.1f} GiB free on the card, the limit of the run is {config.memory_gib} GiB")
    torch.cuda.set_per_process_memory_fraction(config.memory_gib / total)
    data = load_data(tok, config, data=data_name)
    missing = set(config.engines) - {r["engine"] for r in t.read(DATA / f"{data_name}_train.jsonl")}
    if missing:
        raise SystemExit(f"the data set has no answer of {sorted(missing)}; build it again")
    model = t.add_lora(big_model(config), config)
    text_config = json.loads((MODEL / "config.json").read_text())["text_config"]
    count = sum(q.numel() for q in model.parameters() if q.requires_grad)
    if count != t.expected_parameters(text_config, config.rank):
        raise SystemExit(f"{count} adapter weights, expected {t.expected_parameters(text_config, config.rank)}")
    if a.probe:
        return probe(config, model, data)

    folder = ROOT / "runs/finetune" / config.name
    folder.mkdir(parents=True, exist_ok=True)
    header = {"config": asdict(config), "data": manifest["files"], "examples": {"sft": len(data[0]), "pairs": len(data[1])},
              "adapter_weights": count, "model": str(MODEL), "python": platform.python_version(),
              "versions": {k: version(k) for k in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "tokenizers", "safetensors")}}
    if parts:
        header["adapters_per_epoch"] = parts
    if (folder / "header.json").exists() and json.loads((folder / "header.json").read_text()) != json.loads(json.dumps(header)):
        raise SystemExit(f"{folder} was started with another configuration; use a new name")
    (folder / "header.json").write_text(json.dumps(header, indent=1) + "\n")
    if data[1]:
        t.reference(model, data[1] + data[3], folder / "reference.json")
    if parts and not a.max_steps:
        print(json.dumps(fit_in_parts(model, config, folder, data, parts, text_config["layer_types"])))
    else:
        print(json.dumps(t.fit(model, config, folder, *data, max_steps=a.max_steps)))
    if not a.max_steps:
        print(export(folder / "adapter", folder / "serve", text_config["layer_types"]))


if __name__ == "__main__":
    main()
