"""Client for the language model engine: requests, cost limit, and extraction of programs from answers.

The engine is described by a YAML file (``configs/engines/``) that is read into ``EngineConfig``. Three kinds
exist: ``openai`` talks to any server with an OpenAI-compatible endpoint, ``anthropic`` uses the Messages API with
the official client, ``scripted`` returns canned programs and canned faults and needs no server.

One call of the search is one answer of the engine. A request that fails for a technical reason (connection,
time limit, overload) is repeated with increasing pauses and is not a call. When the engine stays unreachable,
``EngineError`` ends the run, which can be resumed later.

Cost limit. Before a request to a priced engine, the highest possible price of the request is reserved: one
token per byte of the prompt plus the full output length. The request is sent only when all money spent, all
open reservations and this reservation stay within the limit; otherwise ``CostCapReached`` is raised. After the
answer the reservation is replaced by the price of the reported tokens. The amounts are kept in a ledger file
that all runs share, so the limit holds for the project and not for one run.
"""
from __future__ import annotations

import ast
import fcntl
import json
import os
import re
import threading
import time
import urllib.request
import uuid
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from evoim.program import FREE_NUMBERS, MAX_NUMBER, index_numbers


class EngineError(RuntimeError):
    """The engine cannot answer; the run stops and can be resumed."""


class RequestCancelled(EngineError):
    """The run was asked to stop while a failed request waited for its repetition."""


class CostCapReached(RuntimeError):
    """The next request could exceed the cost limit."""


# -------------------------------------------------------------------- configuration
@dataclass
class EngineConfig:
    name: str
    kind: str = "openai"
    model: str = ""
    base_url: str = ""
    revision: str = ""
    quantization: str = ""
    license: str = ""
    training_use: bool = False            # True only when the terms allow training on the outputs
    api_key_env: str = ""                 # name of the environment variable that holds the key
    temperature: float | None = 0.8       # not sent by the kind "anthropic", where it must be null
    top_p: float | None = 1.0             # likewise
    effort: str = ""                      # kind "anthropic" only: depth of the reasoning before the answer
    max_tokens: int = 2000
    max_tokens_field: str = "max_tokens"
    send_seed: bool = True
    extra_body: dict = field(default_factory=dict)
    timeout_s: float = 180.0
    attempts: int = 6
    price_input: float = 0.0              # USD per million tokens
    price_cached_input: float | None = None
    price_output: float = 0.0
    cap_usd: float | None = None
    ledger: str = ""
    fault_rate: float = 0.25              # scripted engine only
    delay_s: float = 0.0                  # scripted engine only

    def __post_init__(self):
        if self.kind not in ("openai", "anthropic", "scripted"):
            raise ValueError(f"unknown engine kind {self.kind!r}")
        if self.kind == "openai" and not (self.model and self.base_url):
            raise ValueError("an engine needs a model and a base_url")
        if self.kind == "anthropic" and not (self.model and self.api_key_env and self.effort and self.priced):
            raise ValueError("an engine of the kind 'anthropic' needs a model, api_key_env, effort and prices")
        if self.kind == "anthropic" and (self.temperature is not None or self.top_p is not None or self.extra_body
                                         or self.send_seed):
            raise ValueError("the kind 'anthropic' sends no temperature, top_p, extra_body and seed; set null, {} and false")
        if self.priced and (self.cap_usd is None or not self.ledger):
            raise ValueError("a priced engine needs cap_usd and a ledger file")

    @property
    def priced(self) -> bool:
        return self.price_input > 0 or self.price_output > 0

    def record(self) -> dict:
        """The configuration for the run header; it holds the name of the key variable, never the key."""
        return {**asdict(self), "ledger": Path(self.ledger).name}


@dataclass
class Answer:
    text: str
    reasoning: str = ""
    finish_reason: str = ""
    prompt_tokens: int = 0
    cached_tokens: int = 0
    response_tokens: int = 0
    usd: float = 0.0
    seconds: float = 0.0
    attempts: int = 1
    model: str = ""


# -------------------------------------------------------------------- cost limit
class CostMeter:
    """Adds up the money spent by all runs that share one ledger file and refuses to pass the limit."""

    def __init__(self, engine: EngineConfig, run_id: str = ""):
        self.engine, self.run_id = engine, run_id
        self.path = Path(engine.ledger) if engine.ledger else None
        self.cap = engine.cap_usd
        self._settled = 0.0
        self._open: dict[str, float] = {}
        self._offset = 0
        self._lock = threading.Lock()

    def price(self, prompt_tokens: int, response_tokens: int, cached_tokens: int = 0) -> float:
        e = self.engine
        cached_price = e.price_input if e.price_cached_input is None else e.price_cached_input
        return ((prompt_tokens - cached_tokens) * e.price_input + cached_tokens * cached_price
                + response_tokens * e.price_output) / 1e6

    def spent(self) -> float:
        """Settled amounts plus open reservations, over all runs of the ledger."""
        with self._lock, self._ledger() as handle:
            self._read(handle)
            return self._settled + sum(self._open.values())

    def reserve(self, prompt_bytes: int, max_tokens: int) -> str:
        amount = self.price(prompt_bytes + 64, max_tokens)
        with self._lock, self._ledger() as handle:
            self._read(handle)
            total = self._settled + sum(self._open.values())
            if self.cap is not None and total + amount > self.cap:
                raise CostCapReached(f"{total:.4f} USD spent or reserved, limit {self.cap:.2f} USD")
            key = uuid.uuid4().hex[:12]
            self._write(handle, {"event": "reserve", "id": key, "usd": amount})
            return key

    def settle(self, key: str, usd: float | None, **tokens) -> float:
        """Replaces a reservation by the amount paid; ``None`` keeps the reserved amount. ``tokens`` are only noted."""
        with self._lock, self._ledger() as handle:
            self._read(handle)
            if usd is None:
                usd = self._open.get(key, 0.0)
            self._write(handle, {"event": "settle", "id": key, "usd": usd, **tokens})
            return usd

    # The ledger is an append-only file; a lock on it serializes the runs that share it.
    def _ledger(self):
        return _LockedFile(self.path)

    def _read(self, handle) -> None:
        if handle is None:
            return
        handle.seek(self._offset)
        for line in handle.read().splitlines():
            self._apply(json.loads(line))
        self._offset = handle.tell()

    def _write(self, handle, entry: dict) -> None:
        entry = {**entry, "run_id": self.run_id, "engine": self.engine.name, "time": round(time.time(), 1)}
        self._apply(entry)
        if handle is not None:
            handle.seek(0, os.SEEK_END)
            handle.write((json.dumps(entry) + "\n").encode())
            handle.flush()
            os.fsync(handle.fileno())
            self._offset = handle.tell()

    def _apply(self, entry: dict) -> None:
        if entry["event"] == "reserve":
            self._open[entry["id"]] = entry["usd"]
        else:
            self._open.pop(entry["id"], None)
            self._settled += entry["usd"]


class _LockedFile:
    def __init__(self, path: Path | None):
        self.path = path

    def __enter__(self):
        if self.path is None:
            self.handle = None
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(self.path, "a+b")
        fcntl.flock(self.handle, fcntl.LOCK_EX)
        return self.handle

    def __exit__(self, *exc):
        if self.handle is not None:
            fcntl.flock(self.handle, fcntl.LOCK_UN)
            self.handle.close()


# -------------------------------------------------------------------- clients
class ChatClient:
    """Chat completions from an OpenAI-compatible server. Safe to use from several threads."""

    def __init__(self, engine: EngineConfig, run_id: str = ""):
        import openai
        self.engine, self._api = engine, openai
        key = self._key()
        self._client = openai.OpenAI(base_url=engine.base_url, api_key=key, timeout=engine.timeout_s,
                                     max_retries=0)
        self.meter = CostMeter(engine, run_id) if engine.priced else None

    def _key(self) -> str:
        name = self.engine.api_key_env
        key = os.environ.get(name, "") if name else "none"
        if not key:
            raise EngineError(f"the environment variable {name} is not set")
        return key

    def identity(self) -> dict:
        """What the server says about itself. Raises EngineError when it does not serve the model."""
        info: dict = {}
        try:
            served = {m.id: m for m in self._client.models.list().data}
        except self._api.APIStatusError:
            served = {}                                     # some providers have no model list
        except self._api.APIConnectionError as error:
            raise EngineError(f"no server at {self.engine.base_url}: {error}") from error
        if served:
            if self.engine.model not in served:
                raise EngineError(f"the server offers {sorted(served)}, not {self.engine.model!r}")
            model = served[self.engine.model].model_dump()
            info["model"] = {k: model[k] for k in ("id", "owned_by", "max_model_len") if model.get(k)}
        try:
            url = re.sub(r"/v1/?$", "", self.engine.base_url) + "/version"
            with urllib.request.urlopen(url, timeout=5) as reply:
                info["server_version"] = json.load(reply).get("version", "")
        except (OSError, ValueError, AttributeError):
            pass
        return info

    def complete(self, messages: list[dict], seed: int, cancel: threading.Event | None = None) -> Answer:
        """One answer. Technical failures are repeated; every attempt passes the cost limit first."""
        e, api = self.engine, self._api
        cancel = cancel or threading.Event()
        body = self._body(messages, seed)
        size = len(json.dumps(messages, ensure_ascii=False).encode())
        start = time.perf_counter()
        failure = ""
        for attempt in range(1, e.attempts + 1):
            ticket = self.meter.reserve(size, e.max_tokens) if self.meter else None
            paid: float | None = 0.0                        # amount of a failed attempt
            try:
                reply = self._send(body)
            except api.APITimeoutError as error:
                failure, paid = f"time limit: {error}", None  # the provider may charge for it
            except (api.APIConnectionError, api.RateLimitError, api.InternalServerError, api.ConflictError,
                    EngineError) as error:
                failure = f"{type(error).__name__}: {error}"
            except api.APIError as error:                   # wrong key, wrong model, wrong request
                if ticket:
                    self.meter.settle(ticket, 0.0)
                raise EngineError(f"{type(error).__name__}: {error}") from error
            except BaseException:
                if ticket:
                    self.meter.settle(ticket, None)
                raise
            else:
                return self._answer(reply, ticket, attempt, time.perf_counter() - start)
            if ticket:
                self.meter.settle(ticket, paid)
            if attempt < e.attempts and cancel.wait(min(30.0, 2.0 ** (attempt - 1))):
                raise RequestCancelled(f"stopped after {attempt} attempts; last failure: {failure}")
        raise EngineError(f"no answer after {attempt} attempts; last failure: {failure}")

    def _body(self, messages: list[dict], seed: int) -> dict:
        e = self.engine
        body = {"model": e.model, "messages": messages, "temperature": e.temperature, "top_p": e.top_p,
                e.max_tokens_field: e.max_tokens}
        if e.send_seed:
            body["seed"] = seed
        if e.extra_body:
            body["extra_body"] = e.extra_body
        return body

    def _send(self, body: dict):
        reply = self._client.chat.completions.create(**body)
        if not reply.choices:
            raise EngineError("the answer holds no choice")
        return reply

    def _pay(self, ticket: str | None, prompt: int, output: int, cached: int = 0) -> float:
        """Settles a reservation with the price of the reported tokens; without a report the reservation is kept."""
        if not ticket:
            return 0.0
        usd = self.meter.price(prompt, output, cached) if prompt or output else None
        return self.meter.settle(ticket, usd, prompt_tokens=prompt, response_tokens=output)

    def _answer(self, reply, ticket: str | None, attempt: int, seconds: float) -> Answer:
        choice, usage = reply.choices[0], reply.usage
        message = choice.message
        prompt = usage.prompt_tokens if usage else 0
        output = usage.completion_tokens if usage else 0
        details = getattr(usage, "prompt_tokens_details", None) if usage else None
        cached = (getattr(details, "cached_tokens", None) or 0) if details else 0
        usd = self._pay(ticket, prompt, output, cached)
        reasoning = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None) or ""
        return Answer(text=message.content or "", reasoning=reasoning, finish_reason=choice.finish_reason or "",
                      prompt_tokens=prompt, cached_tokens=cached, response_tokens=output, usd=usd,
                      seconds=seconds, attempts=attempt, model=reply.model or "")

    def close(self) -> None:
        self._client.close()


class MessagesClient(ChatClient):
    """Answers of a Claude model over the Messages API. Reasoning is billed as output and its text is not returned."""

    STOP = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}

    def __init__(self, engine: EngineConfig, run_id: str = ""):
        import anthropic
        self.engine, self._api = engine, anthropic
        address = {"base_url": engine.base_url} if engine.base_url else {}
        self._client = anthropic.Anthropic(api_key=self._key(), timeout=engine.timeout_s, max_retries=0, **address)
        self.meter = CostMeter(engine, run_id)

    def identity(self) -> dict:
        try:
            return {"model": {"id": self._client.models.retrieve(self.engine.model).id}}
        except self._api.APIError as error:
            raise EngineError(f"{type(error).__name__}: {error}") from error

    def _body(self, messages: list[dict], seed: int) -> dict:
        e = self.engine
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        return {"model": e.model, "max_tokens": e.max_tokens, "system": system,
                "messages": [m for m in messages if m["role"] != "system"], "thinking": {"type": "adaptive"},
                "output_config": {"effort": e.effort}}

    def _send(self, body: dict):
        return self._client.messages.create(**body)

    def _answer(self, reply, ticket: str | None, attempt: int, seconds: float) -> Answer:
        usage = reply.usage
        if usage.cache_creation_input_tokens or usage.cache_read_input_tokens:
            raise EngineError("the answer reports cached tokens, but no request asks for them; the price is not known")
        usd = self._pay(ticket, usage.input_tokens, usage.output_tokens)
        return Answer(text="".join(block.text for block in reply.content if block.type == "text"),
                      finish_reason=self.STOP.get(reply.stop_reason, reply.stop_reason or ""),
                      prompt_tokens=usage.input_tokens, response_tokens=usage.output_tokens, usd=usd, seconds=seconds,
                      attempts=attempt, model=reply.model)


class ScriptedClient:
    """Engine without a server: the answer is a fixed function of the seed and the prompt."""

    def __init__(self, engine: EngineConfig, run_id: str = ""):
        self.engine = engine
        self.meter = CostMeter(engine, run_id) if engine.priced else None

    def identity(self) -> dict:
        return {"model": {"id": "scripted"}}

    def complete(self, messages: list[dict], seed: int, cancel: threading.Event | None = None) -> Answer:
        start = time.perf_counter()
        prompt = json.dumps(messages, ensure_ascii=False).encode()
        ticket = self.meter.reserve(len(prompt), self.engine.max_tokens) if self.meter else None
        if self.engine.delay_s:
            time.sleep(self.engine.delay_s)
        rng = np.random.default_rng([seed, zlib.crc32(prompt)])
        if rng.random() < self.engine.fault_rate:
            text = SCRIPTED_FAULTS[int(rng.integers(len(SCRIPTED_FAULTS)))]
        else:
            text = scripted_program(rng)
        prompt_tokens, tokens = len(prompt) // 4, len(text) // 4
        usd = self.meter.settle(ticket, self.meter.price(prompt_tokens, tokens)) if ticket else 0.0
        return Answer(text=text, finish_reason="stop", prompt_tokens=prompt_tokens, response_tokens=tokens,
                      usd=usd, seconds=time.perf_counter() - start, model="scripted")

    def close(self) -> None:
        pass


def make_client(engine: EngineConfig, run_id: str = ""):
    return {"openai": ChatClient, "anthropic": MessagesClient, "scripted": ScriptedClient}[engine.kind](engine, run_id)


# -------------------------------------------------------------------- programs in answers
@dataclass
class Extracted:
    program: str = ""
    reason: str = ""
    error: str = ""


_FENCE = re.compile(r"^[ \t]*```[ \t]*([\w+-]*)[ \t]*$", re.M)
_CODE_NAMES = {"np", "NO_ACTION", "INSPECT", "REPAIR", "MAJOR_REPAIR", "REPLACE"}


def extract_program(answer: str, finish_reason: str = "") -> Extracted:
    """Takes the program and the stated reason out of an answer.

    The program is the last fenced code block that defines ``policy``. A block that was cut at the length limit
    and an answer without fences are accepted when they hold the definition. ``import numpy as np`` and
    repeated definitions of the action codes are removed, because both names exist already. No other change is
    made; the limits of the program are checked by the evaluator.
    """
    text = answer.replace("\r\n", "\n").replace("\r", "\n")
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    blocks = _code_blocks(text)
    chosen = [b for b in blocks if re.search(r"^\s*def\s+policy\b", b, re.M)]
    if chosen:
        program = chosen[-1]
        if not re.search(r"^\s*PARAMS\s*=", program, re.M):
            constants = [b for b in blocks if re.match(r"\s*(#.*\n\s*)*PARAMS\s*=", b) and b is not program]
            program = "\n\n".join(constants[-1:] + [program])
    else:
        start = re.search(r"^(#[^\n]*\n)*(PARAMS\s*=|def\s+policy\b)", text, re.M)
        if not blocks and start and re.search(r"^def\s+policy\b", text, re.M):
            program = text[start.start():]
        else:
            error = "The answer holds no code block with a function named policy."
            if finish_reason == "length":
                error += " It was cut at the length limit; answer with the code block only."
            return Extracted(error=error)
    program, reason = _split_reason(_tidy(program))
    if finish_reason == "length" and not _parses(program):
        return Extracted(program, reason,
                         "The answer was cut at the length limit. Write a shorter rule and no other text.")
    return Extracted(program, reason)


def _code_blocks(text: str) -> list[str]:
    marks = list(_FENCE.finditer(text))
    blocks, i = [], 0
    while i < len(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        blocks.append(text[marks[i].end():end].strip("\n"))
        i += 2
    return blocks


def _parses(program: str) -> bool:
    try:
        ast.parse(program)
        return True
    except (SyntaxError, ValueError):
        return False


def _tidy(program: str) -> str:
    lines = [line.rstrip() for line in program.split("\n") if "EVOLVE-BLOCK" not in line]
    try:
        tree = ast.parse("\n".join(lines))
    except (SyntaxError, ValueError):
        return "\n".join(lines).strip("\n")
    drop: set[int] = set()
    for node in tree.body:
        redundant = isinstance(node, ast.Import) and all(a.name == "numpy" and a.asname == "np" for a in node.names)
        if isinstance(node, ast.Assign):
            names = [n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)]
            redundant = bool(names) and set(names) <= _CODE_NAMES
        if redundant:
            drop.update(range(node.lineno, node.end_lineno + 1))
    return "\n".join(line for i, line in enumerate(lines, 1) if i not in drop).strip("\n")


def _split_reason(program: str) -> tuple[str, str]:
    """Separates the comment lines before the first statement from the program."""
    lines = program.split("\n")
    head = 0
    while head < len(lines) and (not lines[head].strip() or lines[head].lstrip().startswith("#")):
        head += 1
    comments = [line.strip().lstrip("#").strip() for line in lines[:head] if line.strip()]
    reason = re.sub(r"^(reason|change)\s*:\s*", "", " ".join(comments), flags=re.I)
    return "\n".join(lines[head:]).strip("\n") + "\n", reason[:500]


def declare_numbers(program: str) -> tuple[str, int]:
    """Moves numbers that are written inside the function to PARAMS and returns the text and their count.

    The interface allows only 0, 1, 2, -1 and 0.5 in the function. Any other number becomes a constant
    ``num1``, ``num2``, ... with its value as start. An integer up to 50 gets the scale "int" and the bounds 1 and
    three times its value (at least 10). Every other number gets the scale "log" and one decade on both sides. The
    constants are counted and tuned like all others. A text without PARAMS or with a syntax error is returned
    unchanged, and so is a text with a number that is too large for a rule.
    """
    try:
        tree = ast.parse(program)
    except (SyntaxError, ValueError):
        return program, 0
    table = next((n.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Dict)
                  and [getattr(t, "id", "") for t in n.targets] == ["PARAMS"]), None)
    function = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "policy"), None)
    if table is None or function is None:
        return program, 0
    used = {k.value for k in table.keys if isinstance(k, ast.Constant)}
    index = {i for n in ast.walk(function) if isinstance(n, ast.Subscript) for i in index_numbers(n.slice)}
    found = [n for n in ast.walk(function) if isinstance(n, ast.Constant) and type(n.value) in (int, float)
             and n.value not in FREE_NUMBERS and id(n) not in index]
    if not found or any(not abs(n.value) <= MAX_NUMBER for n in found):
        return program, 0
    names: dict = {}
    for node in sorted(found, key=lambda n: (n.lineno, n.col_offset)):
        if node.value not in names:
            number = len(names) + 1
            while f"num{number}" in used:
                number += 1
            used.add(f"num{number}")
            names[node.value] = f"num{number}"
    entries = []
    for value, name in names.items():
        if isinstance(value, int) and value <= 50:
            entries.append(f'"{name}": ({value}, 1, {max(10, 3 * value)}, "int"), ')
        else:
            entries.append(f'"{name}": ({value!r}, {value / 10!r}, {value * 10!r}, "log"), ')
    edits = [(n.lineno, n.col_offset, n.end_col_offset, f'c["{names[n.value]}"]') for n in found]
    edits.append((table.lineno, table.col_offset + 1, table.col_offset + 1, "".join(entries)))
    lines = [line.encode() for line in program.split("\n")]                 # positions count bytes
    for line, start, end, new in sorted(edits, reverse=True):
        lines[line - 1] = lines[line - 1][:start] + new.encode() + lines[line - 1][end:]
    return b"\n".join(lines).decode(), len(found)


# -------------------------------------------------------------------- canned programs of the scripted engine
_THRESHOLD = '''PARAMS = {{
    "tau_ins": ({a:.3g}, 1e-6, 1e-1, "log"),
    "tau_rep": ({b:.3g}, 1e-5, 5e-1, "log"),
{extra}}}

def policy(assets, system, t, memory, c):
    pf = assets["pf"]
    detected = assets["last_outcome"] == 1
    action = np.where({due}, INSPECT, NO_ACTION)
    action = np.where({repair}, REPAIR, action)
    return action, {priority}
'''
_DUE = {"pf > c[\"tau_ins\"]": "",
        "top(pf, c[\"m\"], pf > c[\"tau_ins\"])": '    "m": ({m}, 1, 10, "int"),\n',
        "(pf > c[\"tau_ins\"]) & (t % c[\"period\"] == 0)": '    "period": ({p}, 1, 10, "int"),\n',
        "(pf > c[\"tau_ins\"]) & (assets[\"steps_since_inspection\"] >= c[\"wait\"])":
            '    "wait": ({p}, 0, 12, "int"),\n',
        "(pf > c[\"tau_ins\"]) & (system[\"steps_left\"] > c[\"last\"])": '    "last": ({p}, 0, 12, "int"),\n'}
_REPAIR = ("detected & (pf > c[\"tau_rep\"])", "pf > c[\"tau_rep\"]", "detected | (pf > c[\"tau_rep\"])",
           "detected & (pf == system_max(pf))")
_PRIORITY = ("pf", "assets[\"importance\"] * pf", "pf / (system_sum(pf) + c[\"tau_ins\"])")


def scripted_program(rng: np.random.Generator) -> str:
    due = list(_DUE)[int(rng.integers(len(_DUE)))]
    extra = _DUE[due].format(m=int(rng.integers(1, 6)), p=int(rng.integers(1, 8)))
    program = _THRESHOLD.format(a=10 ** rng.uniform(-5, -2), b=10 ** rng.uniform(-4, -1), extra=extra, due=due,
                                repair=_REPAIR[int(rng.integers(len(_REPAIR)))],
                                priority=_PRIORITY[int(rng.integers(len(_PRIORITY)))])
    return f"```python\n# REASON: changes when components are inspected\n{program}```"


SCRIPTED_FAULTS = (
    "I would inspect the components with the highest failure belief more often.",
    "```python\nPARAMS = {\"a\": (1e-3, 1e-6, 1e-1, \"log\")}\n\ndef policy(assets, system, t, memory, c):\n"
    "    return np.where(assets[\"pf\"] > c[\"a\"], INSPECT, NO_ACTION\n```",
    "```python\nPARAMS = {\"a\": (1e-3, 1e-6, 1e-1, \"log\")}\n\ndef policy(assets, system, t, memory, c):\n"
    "    action = np.zeros(assets[\"pf\"].shape)\n    for i in range(3):\n        action[:, i] = INSPECT\n"
    "    return action, assets[\"pf\"]\n```",
    "```python\nPARAMS = {" + ", ".join(f"\"c{i}\": (1, 0, 5, \"int\")" for i in range(13)) + "}\n\n"
    "def policy(assets, system, t, memory, c):\n    return np.full(assets[\"pf\"].shape, NO_ACTION), assets[\"pf\"]\n```",
    "```python\nPARAMS = {}\n\ndef policy(assets, system, t, memory, c):\n"
    "    return np.full(assets[\"pf\"].shape, NO_ACTION), assets[\"wind_speed\"]\n```",
    "```python\nPARAMS = {}\n\ndef policy(assets, system, t, memory, c):\n"
    "    return assets[\"pf\"] / (t - t), assets[\"pf\"]\n```",
)
