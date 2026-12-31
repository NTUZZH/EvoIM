"""Training code on a small random model. Needs the training environment and the model folder; skipped elsewhere."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json
import math
import sys
from pathlib import Path

import pytest

pytest.importorskip("peft")
torch = pytest.importorskip("torch")

from evoim.finetune import chat, export  # noqa: E402
from evoim.finetune import train as t  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/finetune"))
if not chat.MODEL.exists():
    pytest.skip("no model folder", allow_module_level=True)
from train_adapter import small_model  # noqa: E402

PAIR = {"id": "p", "prompt": [2, 105, 9731, 107, 50, 60, 70], "chosen": [11, 12, 13, 106], "rejected": [21, 22, 106]}


def model_and_config(**changes):
    config = t.TrainConfig(name="x", **changes)
    base, x = small_model(1)
    model = t.add_lora(base, config)
    for n, p in model.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.05)
    return model, config, x


def grads(model):
    out = torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad])
    model.zero_grad()
    return out


def test_prompt_is_that_of_the_server():
    tok = chat.tokenizer()
    messages = [{"role": "system", "content": "a"}, {"role": "user", "content": "b"}]
    ids = chat.prompt_ids(tok, messages)
    assert tok.decode(ids) == "<bos><|turn>system\na <turn|>\n<|turn>user\nb<turn|>\n" + chat.PROMPT_END
    assert chat.answer_ids(tok, "x")[-1] == tok.convert_tokens_to_ids("<turn|>")


def test_prompt_length_equals_the_server_log():
    path = ROOT / "data/finetune/sft_val.jsonl"
    if not path.exists():
        pytest.skip("data set not built")
    tok = chat.tokenizer()
    rows = [r for r in t.read(path, 40, ("gemma-4-12b",))]
    assert rows and all(len(chat.prompt_ids(tok, r["messages"])) == r["logged_prompt_tokens"] for r in rows)


def test_number_of_adapter_weights():
    model, config, x = model_and_config()
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == t.expected_parameters(x.to_dict(), 16)


def test_pair_gradient_equals_the_joint_loss():
    model, _, _ = model_and_config()
    pair = dict(PAIR)
    t.reference(model, [pair])
    out = t.dpo_backward(model, [pair], 0.3)
    split = grads(model)
    c, r = (t.log_probs(model, pair["prompt"], pair[k]).sum() for k in ("chosen", "rejected"))
    loss = torch.nn.functional.softplus(-0.3 * ((c - pair["ref_chosen"]) - (r - pair["ref_rejected"])))
    loss.backward()
    assert math.isclose(out["dpo_loss"], loss.item(), abs_tol=1e-5)
    assert torch.allclose(split, grads(model), atol=1e-6, rtol=1e-3)


def test_continued_run_equals_an_uninterrupted_one(tmp_path):
    data = [{"id": str(i), "prompt": PAIR["prompt"], "answer": [30 + i, 40, 106]} for i in range(6)]
    result = []
    for parts in ((0,), (2, 0)):
        model, config, _ = model_and_config(batch_size=2, epochs=2, learning_rate=1e-2, save_every=1)
        folder = tmp_path / str(len(parts))
        for steps in parts:
            t.fit(model, config, folder, data, [], data[:1], [], max_steps=steps)
            if steps:
                model = model_and_config()[0]
        result.append(torch.cat([p.detach().flatten() for p in model.parameters() if p.requires_grad]))
    assert torch.allclose(*result, atol=1e-6)


def test_export_repeats_the_key_adapter(tmp_path):
    """With the key adapter on a separate value projection, a full-attention layer gives the trained function."""
    from safetensors.torch import load_file
    model, _, x = model_and_config()
    model.save_pretrained(tmp_path / "a")
    assert export.export(tmp_path / "a", tmp_path / "s", x.layer_types)["repeated"] == 2
    old, new = (load_file(tmp_path / d / "adapter_model.safetensors") for d in "as")
    added = set(new) - set(old)
    assert added == {f"base_model.model.model.language_model.layers.5.self_attn.v_proj.lora_{m}.weight" for m in "AB"}
    assert all(torch.equal(new[n], new[n.replace("v_proj", "k_proj")]) for n in added)
    assert json.loads((tmp_path / "s/adapter_config.json").read_text())["r"] == 16


def test_engines_are_restricted():
    with pytest.raises(ValueError):
        t.TrainConfig(name="x", engines=("claude-haiku-5-5",))
