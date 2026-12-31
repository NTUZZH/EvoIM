"""LoRA training of the language model that proposes the rules: supervised, or preference pairs with a supervised term.

One sequence is processed at a time and the gradients are accumulated, so no padding and no attention mask are
needed. Logits are computed for the answer positions only. The model has no active dropout.

Preference objective: mean over pairs of  -log sigmoid(beta * ((log p(y+) - log p0(y+)) - (log p(y-) - log p0(y-))))
plus ``sft_weight`` times the supervised loss on improving answers. p0 is the base model (the adapter switched
off). The gradient of a pair is a weight times the gradients of the two log probabilities, so the two answers are
propagated one after the other; the memory need is that of one sequence.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from evoim.finetune.chat import answer_ids, prompt_ids
from evoim.finetune.records import ENGINES

TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"


@dataclass
class TrainConfig:
    name: str
    objective: str = "sft"                # "sft" or "dpo"
    engines: tuple = ("gemma-4-12b",)     # writers of the answers; validation always uses the answers of the base model
    pool: str = "all"                     # "all": improved or best of run; "strict": also 2% below the initial rules, or best of run
    rank: int = 16
    alpha: int = 16
    learning_rate: float = 1e-4
    epochs: int = 2
    batch_size: int = 16                  # sequences (sft) or pairs (dpo) per update
    beta: float = 0.1
    sft_weight: float = 0.5               # weight of the supervised term of "dpo"
    sft_per_batch: int = 8                # supervised examples per update of "dpo"
    max_cost_pairs: int = 0               # 0: all
    max_validity_pairs: int = 0
    warmup_share: float = 0.03
    clip: float = 1.0
    seed: int = 1
    load: str = "bf16"                    # "bf16" or "nf4"
    memory_gib: float = 34.0              # limit of this process on the card
    save_every: int = 50                  # updates between two resumable states
    validate_every: int = 100

    def __post_init__(self):
        self.engines = tuple(self.engines)
        if not self.engines or set(self.engines) - set(ENGINES):
            raise ValueError(f"allowed engines are {sorted(ENGINES)}")
        if self.objective not in ("sft", "dpo") or self.pool not in ("all", "strict") or self.load not in ("bf16", "nf4"):
            raise ValueError("unknown objective, pool or load")


# ------------------------------------------------------------------------------------------ data
def read(path: Path, limit: int = 0, engines: tuple = ()) -> list[dict]:
    out = []
    with open(path) as handle:
        for line in handle:
            row = json.loads(line)
            if engines and row["engine"] not in engines:
                continue
            out.append(row)
            if limit and len(out) == limit:
                break
    return out


def select_sft(rows: list[dict], pool: str) -> list[dict]:
    return rows if pool == "all" else [r for r in rows if r["strict"] or "best_of_run" in r["pools"]]


def encode_sft(tok, rows: list[dict]) -> list[dict]:
    return [{"id": r["id"], "prompt": prompt_ids(tok, r["messages"]), "answer": answer_ids(tok, r["answer"])} for r in rows]


def encode_pairs(tok, rows: list[dict]) -> list[dict]:
    return [{"id": r["id"], "prompt": prompt_ids(tok, r["messages"]), "chosen": answer_ids(tok, r["chosen"]),
             "rejected": answer_ids(tok, r["rejected"])} for r in rows]


def sample(rows: list, size: int, seed: int) -> list:
    if not size or len(rows) <= size:
        return rows
    return [rows[i] for i in sorted(random.Random(seed).sample(range(len(rows)), size))]


def order(count: int, epoch: int, seed: int) -> list[int]:
    out = list(range(count))
    random.Random(1000 * seed + epoch).shuffle(out)
    return out


# ------------------------------------------------------------------------------------------ model
def add_lora(model, config: TrainConfig):
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(r=config.rank, lora_alpha=config.alpha, target_modules=TARGETS, lora_dropout=0.0,
                                             bias="none", task_type="CAUSAL_LM"))
    for name, p in model.named_parameters():
        if p.requires_grad and ("lora_" not in name or "language_model.layers" not in name):
            raise RuntimeError(f"unexpected trainable parameter {name}")
    model.get_base_model().config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()                                       # needed for checkpointing; no dropout is active
    active = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Dropout) and m.p > 0]
    if active:
        raise RuntimeError(f"active dropout in {active[:3]}")
    return model


def expected_parameters(text_config: dict, rank: int) -> int:
    """Number of adapter weights from the shapes in the model configuration."""
    c, total = text_config, 0
    h = c["hidden_size"]
    for kind in c["layer_types"]:
        glob = kind == "full_attention"
        head = c["global_head_dim"] if glob else c["head_dim"]
        kv = (c["num_global_key_value_heads"] if glob else c["num_key_value_heads"]) * head
        q = c["num_attention_heads"] * head
        projections = 1 if glob and c["attention_k_eq_v"] else 2
        total += rank * (2 * (h + q) + projections * (h + kv) + 3 * (h + c["intermediate_size"]))
    return total


def log_probs(model, prompt: list[int], answer: list[int]) -> torch.Tensor:
    """Log probability of every answer token, shape (len(answer),)."""
    device = next(model.parameters()).device
    ids = torch.tensor([prompt + answer], device=device)
    keep = torch.arange(len(prompt) - 1, ids.shape[1] - 1, device=device)
    logits = model(input_ids=ids, logits_to_keep=keep, use_cache=False).logits[0]
    return -F.cross_entropy(logits.float(), ids[0, len(prompt):], reduction="none")


# ------------------------------------------------------------------------------------------ steps
def sft_backward(model, batch: list[dict], weight: float = 1.0) -> float:
    """Adds the gradient of the mean token loss of the batch and returns this loss."""
    tokens, total = sum(len(e["answer"]) for e in batch), 0.0
    for e in batch:
        loss = -log_probs(model, e["prompt"], e["answer"]).sum() / tokens
        (weight * loss).backward()
        total += loss.item()
    return total


def dpo_backward(model, batch: list[dict], beta: float) -> dict:
    """Adds the gradient of the mean pair loss. The entries ``ref_*`` of a pair hold the log probabilities of the base model."""
    loss_sum, right, margin_sum = 0.0, 0, 0.0
    for e in batch:
        with torch.no_grad():
            rejected = log_probs(model, e["prompt"], e["rejected"]).sum().item()
        chosen = log_probs(model, e["prompt"], e["chosen"]).sum()
        margin = beta * ((chosen.item() - e["ref_chosen"]) - (rejected - e["ref_rejected"]))
        slope = beta / (1.0 + math.exp(min(margin, 700.0))) / len(batch)          # beta * sigmoid(-margin) / pairs
        (-slope * chosen).backward()
        (slope * log_probs(model, e["prompt"], e["rejected"]).sum()).backward()
        loss_sum += F.softplus(torch.tensor(-margin)).item()
        margin_sum += margin
        right += margin > 0
    return {"dpo_loss": loss_sum / len(batch), "margin": margin_sum / len(batch), "pairs_right": right / len(batch)}


@torch.no_grad()
def reference(model, pairs: list[dict], path: Path | None = None) -> None:
    """Log probabilities of the base model; they are stored so that a continued run does not repeat them."""
    known = json.loads(path.read_text()) if path and path.exists() else {}
    with model.disable_adapter():
        for i, e in enumerate(pairs):
            if e["id"] not in known:
                known[e["id"]] = [log_probs(model, e["prompt"], e[k]).sum().item() for k in ("chosen", "rejected")]
            e["ref_chosen"], e["ref_rejected"] = known[e["id"]]
            if path and (i % 200 == 199 or i + 1 == len(pairs)):
                path.with_suffix(".tmp").write_text(json.dumps(known))
                path.with_suffix(".tmp").replace(path)


@torch.no_grad()
def validate(model, sft: list[dict], pairs: list[dict]) -> dict:
    nll = tokens = 0.0
    for e in sft:
        nll -= log_probs(model, e["prompt"], e["answer"]).sum().item()
        tokens += len(e["answer"])
    out = {"val_nll_per_token": nll / tokens}
    if pairs:
        right = 0
        for e in pairs:
            c = log_probs(model, e["prompt"], e["chosen"]).sum().item() - e["ref_chosen"]
            r = log_probs(model, e["prompt"], e["rejected"]).sum().item() - e["ref_rejected"]
            right += c > r
        out["val_pairs_right"] = right / len(pairs)
    return out


def rate(step: int, steps: int, config: TrainConfig) -> float:
    """Linear warm-up, then a cosine decay to zero."""
    warm = max(1, round(config.warmup_share * steps))
    if step < warm:
        return config.learning_rate * (step + 1) / warm
    return config.learning_rate * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))


# ------------------------------------------------------------------------------------------ loop
def fit(model, config: TrainConfig, folder: Path, sft: list, pairs: list, sft_val: list, pairs_val: list, max_steps: int = 0) -> dict:
    """Trains, writes ``log.jsonl``, ``state.pt`` (last resumable state) and one adapter per epoch."""
    folder.mkdir(parents=True, exist_ok=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, betas=(0.9, 0.999), weight_decay=0.0)
    items = sft if config.objective == "sft" else pairs
    if not items:
        raise ValueError("no training data")
    per_epoch = math.ceil(len(items) / config.batch_size)
    steps = per_epoch * config.epochs
    end = min(steps, max_steps) if max_steps else steps
    step, state = 0, folder / "state.pt"
    if state.exists():
        saved = torch.load(state, map_location="cpu", weights_only=True)
        for p, value in zip(params, saved["params"], strict=True):
            p.data.copy_(value)
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["step"]

    def log(entry: dict) -> None:
        with open(folder / "log.jsonl", "a") as handle:
            handle.write(json.dumps({"step": step, **entry}) + "\n")

    def save_state() -> None:
        torch.save({"params": [p.detach().cpu() for p in params], "optimizer": optimizer.state_dict(), "step": step}, folder / "state.tmp")
        (folder / "state.tmp").replace(state)

    if step == 0:
        log(validate(model, sft_val, pairs_val))
    last = {}
    while step < end:
        begin, epoch = time.perf_counter(), step // per_epoch
        at = (step % per_epoch) * config.batch_size
        batch = [items[i] for i in order(len(items), epoch, config.seed)[at:at + config.batch_size]]
        for group in optimizer.param_groups:
            group["lr"] = rate(step, steps, config)
        if config.objective == "sft":
            last = {"loss": sft_backward(model, batch)}
        else:
            last = dpo_backward(model, batch, config.beta)
            if sft and config.sft_weight:
                first = step * config.sft_per_batch
                shuffled = [order(len(sft), first // len(sft) + k, config.seed + 7) for k in range(2 + config.sft_per_batch // len(sft))]
                flat = [i for part in shuffled for i in part][first % len(sft):][:config.sft_per_batch]
                last["sft_loss"] = sft_backward(model, [sft[i] for i in flat], config.sft_weight)
        last["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params, config.clip))
        if not math.isfinite(last["grad_norm"]):
            raise FloatingPointError(f"gradient is not finite at update {step}")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        last.update(epoch=epoch, learning_rate=optimizer.param_groups[0]["lr"], seconds=round(time.perf_counter() - begin, 2))
        if torch.cuda.is_available() and next(model.parameters()).is_cuda:
            last["peak_gib"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
        log(last)
        if step % config.validate_every == 0 or step == end:
            last = {**last, **validate(model, sft_val, pairs_val)}
            log({k: v for k, v in last.items() if k.startswith("val_")})
        if step % config.save_every == 0 or step == end:
            save_state()
        if step % per_epoch == 0:
            model.save_pretrained(folder / f"epoch_{step // per_epoch}")
    model.save_pretrained(folder / "adapter")
    (folder / "done.json").write_text(json.dumps({"config": asdict(config), "steps": step, "last": last}, indent=1) + "\n")
    return {"steps": step, **last}
