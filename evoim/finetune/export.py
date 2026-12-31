"""Adapter in the form that the model server needs.

The full-attention layers of the model have no value projection: the output of the key projection is used for keys
and values. The server implements these layers with a joint projection and loads the key weights into both
places, but it takes an adapter only for the projections that the adapter names. Without a change the adapter would
act on the keys and not on the values. The export repeats the key adapter of these layers under the name of the
value projection. This changes nothing in the function that was trained.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

_KEY = re.compile(r"^(base_model\.model\.model\.language_model\.layers\.(\d+)\.self_attn\.)k_proj(\.lora_[AB]\.weight)$")


def export(adapter: Path, target: Path, layer_types: list[str]) -> dict:
    from safetensors.torch import load_file, save_file
    tensors = load_file(adapter / "adapter_model.safetensors")
    extra = {}
    for name, value in tensors.items():
        found = _KEY.match(name)
        if found and layer_types[int(found[2])] == "full_attention":
            copy = f"{found[1]}v_proj{found[3]}"
            if copy in tensors:
                raise ValueError(f"{copy} exists already")
            extra[copy] = value.clone()
    if len(extra) != 2 * layer_types.count("full_attention"):
        raise ValueError(f"{len(extra)} repeated tensors, expected {2 * layer_types.count('full_attention')}")
    target.mkdir(parents=True, exist_ok=True)
    save_file({**tensors, **extra}, target / "adapter_model.safetensors", metadata={"format": "pt"})
    config = json.loads((adapter / "adapter_config.json").read_text())
    config["target_modules"] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    (target / "adapter_config.json").write_text(json.dumps(config, indent=1) + "\n")
    if (adapter / "README.md").exists():
        shutil.copy(adapter / "README.md", target / "README.md")
    return {"tensors": len(tensors), "repeated": len(extra)}
