"""Client for the engine: extraction of programs, cost limit, requests against a local test server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing import get_context

import numpy as np
import pytest

from evoim.llm import (SCRIPTED_FAULTS, ChatClient, CostCapReached, CostMeter, EngineConfig, EngineError,
                       RequestCancelled, ScriptedClient, declare_numbers, extract_program, make_client,
                       scripted_program)
from evoim.program import ProgramError, load_program

RULE = ('PARAMS = {"a": (1e-3, 1e-6, 1e-1, "log")}\n\ndef policy(assets, system, t, memory, c):\n'
        '    pf = assets["pf"]\n    return np.where(pf > c["a"], INSPECT, NO_ACTION), pf\n')
MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "u" * 1000}]


# ---------------------------------------------------------------- extraction
@pytest.mark.parametrize("answer", [
    f"```python\n# REASON: less risk\n{RULE}```",
    f"Some words.\n\n```python\n# Reason: less risk\nimport numpy as np\n{RULE}\n```\nMore words with `code`.",
    f"<think>def policy: maybe ```python\nx\n``` </think>\n```\n# less risk\n{RULE}```",
    f"```py\nPARAMS = {{}}\n```\nBetter:\n```python\n# REASON: less risk\n{RULE}\n```",
    f"```python\n# REASON: less risk\nNO_ACTION, INSPECT, REPAIR, REPLACE = 0, 1, 2, 3\n{RULE}```",
    f"```python\n# REASON: less risk\n# EVOLVE-BLOCK-START\n{RULE}# EVOLVE-BLOCK-END\n```",
    f"# REASON: less risk\n{RULE}",
    f"```python\r\n# REASON: less risk\r\n{RULE.replace(chr(10), chr(13) + chr(10))}```",
    f"```python\n# REASON: less risk\n{RULE}",                                # closing fence is missing
])
def test_extraction_finds_the_program(answer):
    found = extract_program(answer)
    assert found.error == "" and found.reason == "less risk"
    assert load_program(found.program).constants == {"a": 1e-3}
    assert found.program.strip() == RULE.strip()


def test_constants_and_function_in_two_blocks():
    params, function = RULE.split("\n\n")
    found = extract_program(f"```python\n{params}\n```\nand\n```python\n{function}```")
    assert load_program(found.program).constants == {"a": 1e-3}


def test_answers_without_a_program():
    assert "no code block" in extract_program("Inspect more often.").error
    assert "length limit" in extract_program("I think", "length").error
    cut = extract_program("```python\n" + RULE[:-30], "length")
    assert "length limit" in cut.error
    assert extract_program("").error


def test_undeclared_numbers_become_constants():
    text = ('# \u00e9 before the code\nPARAMS = {\n    "num1": (0.3, 0.1, 0.9, "linear"),   # a comment }\n}\n\n'
            'def policy(assets, system, t, memory, c):\n    pf = assets["pf"][:, 0:3]\n'
            '    x = "\u00e9" in memory\n'
            '    late = system["steps_left"] < 7\n    y = pf * 1000 + 1e-6 - 1000 + 0.5 * c["num1"] + 7\n'
            '    return np.where(late, NO_ACTION, INSPECT) + 0 * y, pf / 3.5\n')
    with pytest.raises(ProgramError, match="must be declared"):
        load_program(text)
    new, count = declare_numbers(text)
    assert count == 6
    program = load_program(new)
    assert program.constants == {"num1": 0.3, "num2": 7, "num3": 1000.0, "num4": 1e-6, "num5": 3.5}
    scales = {k: (p.low, p.high, p.scale) for k, p in program.params.items()}
    assert scales["num2"] == (1, 21, "int") and scales["num3"] == (100, 10000, "log")
    assert scales["num4"][:2] == pytest.approx((1e-7, 1e-5)) and scales["num4"][2] == "log"
    assert "[:, 0:3]" in program.source and 'pf * c["num3"] + c["num4"] - c["num3"]' in program.source
    for unchanged in (RULE, "PARAMS = {", "def policy(): return 7"):
        assert declare_numbers(unchanged) == (unchanged, 0)
    empty = declare_numbers("PARAMS = {}\n\ndef policy(assets, system, t, memory, c):\n    return t > 5, t\n")[0]
    assert load_program(empty).constants == {"num1": 5}


def test_scripted_programs_are_valid_and_faults_are_not():
    for seed in range(60):
        found = extract_program(scripted_program(np.random.default_rng(seed)))
        assert not found.error
        load_program(found.program)
    kinds = []
    for text in SCRIPTED_FAULTS:
        found = extract_program(text)
        if found.error:
            kinds.append("answer")
            continue
        try:
            load_program(found.program)
            kinds.append("passes the static check")
        except ProgramError as error:
            kinds.append(error.kind)
    assert kinds == ["answer", "syntax", "interface", "limit", "passes the static check", "passes the static check"]


def test_scripted_client_is_a_function_of_seed_and_prompt():
    client = ScriptedClient(EngineConfig("x", kind="scripted"))
    texts = [client.complete(MESSAGES, s).text for s in (1, 1, 2)]
    assert texts[0] == texts[1] != texts[2]


# ---------------------------------------------------------------- cost limit
def priced(tmp_path, **changes):
    values = {"kind": "scripted", "price_input": 1.0, "price_output": 10.0, "cap_usd": 0.05, "max_tokens": 1000,
              "ledger": str(tmp_path / "ledger.jsonl"), "fault_rate": 0.0, **changes}
    return EngineConfig("priced", **values)


def test_priced_engine_needs_a_limit(tmp_path):
    with pytest.raises(ValueError):
        EngineConfig("x", kind="scripted", price_input=1.0)
    with pytest.raises(ValueError):
        EngineConfig("x", kind="scripted", price_input=1.0, cap_usd=1.0)


def test_cost_limit_is_never_passed_and_is_shared(tmp_path):
    engine = priced(tmp_path)
    a, b = CostMeter(engine, "a"), CostMeter(engine, "b")
    key = a.reserve(936, 1000)                                             # 1000 input and 1000 output tokens
    assert a.spent() == pytest.approx(0.011) == b.spent()
    assert a.settle(key, a.price(500, 100)) == pytest.approx(0.0015)
    assert b.spent() == pytest.approx(0.0015)
    keys = []
    with pytest.raises(CostCapReached):
        while True:
            keys.append((a if len(keys) % 2 else b).reserve(936, 1000))
    assert len(keys) == 4                                                  # 0.0015 + 4 * 0.011 <= 0.05
    assert a.settle(keys[0], None) == pytest.approx(0.011)                 # unknown price: the reservation stays
    assert CostMeter(engine).spent() == pytest.approx(0.0455)              # read again from the file


def _spend(engine):
    meter, n = CostMeter(engine), 0
    try:
        while True:
            meter.settle(meter.reserve(936, 1000), 0.011)
            n += 1
    except CostCapReached:
        return n


def test_cost_limit_with_several_processes(tmp_path):
    engine = priced(tmp_path, cap_usd=0.4)
    with get_context("spawn").Pool(2) as pool:
        counts = pool.map(_spend, [engine, engine])
    assert sum(counts) == 36 and CostMeter(engine).spent() <= 0.4


def test_cached_input_price(tmp_path):
    meter = CostMeter(priced(tmp_path, price_cached_input=0.1))
    assert meter.price(1_000_000, 0, 400_000) == pytest.approx(0.64)


# ---------------------------------------------------------------- requests
class _Handler(BaseHTTPRequestHandler):
    plan: list = []
    seen: list = []
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def _send(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/version":
            self._send(200, {"version": "1.2.3"})
        else:
            self._send(200, {"object": "list", "data": [{"id": "model-a", "object": "model", "created": 1,
                                                         "owned_by": "test", "root": "/secret/path", "max_model_len": 8192}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with self.lock:
            self.seen.append(body)
            step = self.plan.pop(0) if self.plan else "ok"
        if step == "slow":
            threading.Event().wait(1.5)
        if isinstance(step, int):
            return self._send(step, {"error": {"message": f"status {step}"}})
        try:
            self._send(200, {
                "id": "x", "object": "chat.completion", "created": 1, "model": "model-a",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "hello", "reasoning": "because"}}],
                "usage": None if step == "no usage" else {
                    "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                    "prompt_tokens_details": {"cached_tokens": 40}}})
        except BrokenPipeError:
            pass


@pytest.fixture
def server():
    _Handler.plan, _Handler.seen = [], []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()
    httpd.server_close()


def engine_at(url, **changes):
    return EngineConfig("local", **{"model": "model-a", "base_url": url, "timeout_s": 5, "attempts": 3,
                                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}, **changes})


def test_request_and_answer(server):
    client = ChatClient(engine_at(server))
    assert client.identity() == {"model": {"id": "model-a", "owned_by": "test", "max_model_len": 8192},
                                 "server_version": "1.2.3"}
    answer = client.complete(MESSAGES, 7)
    assert (answer.text, answer.reasoning, answer.finish_reason) == ("hello", "because", "stop")
    assert (answer.prompt_tokens, answer.cached_tokens, answer.response_tokens, answer.usd) == (100, 40, 20, 0.0)
    body = _Handler.seen[0]
    assert body["seed"] == 7 and body["temperature"] == 0.8 and body["max_tokens"] == 2000
    assert body["messages"] == MESSAGES and body["chat_template_kwargs"] == {"enable_thinking": False}


def test_wrong_model_and_missing_server(server):
    with pytest.raises(EngineError, match="not 'model-b'"):
        ChatClient(engine_at(server, model="model-b")).identity()
    with pytest.raises(EngineError, match="no server"):
        ChatClient(engine_at("http://127.0.0.1:9/v1")).identity()


def test_technical_failures_are_repeated_and_paid_correctly(server, tmp_path):
    ledger = {"price_input": 1.0, "price_output": 10.0, "cap_usd": 1.0, "ledger": str(tmp_path / "l.jsonl")}
    client = ChatClient(engine_at(server, **ledger))
    _Handler.plan = [503]
    answer = client.complete(MESSAGES, 1)
    assert answer.attempts == 2 and answer.usd == pytest.approx(100e-6 + 200e-6)
    assert client.meter.spent() == pytest.approx(300e-6)                   # the failed attempt costs nothing
    _Handler.plan = ["no usage"]
    assert client.complete(MESSAGES, 1).usd > 0.02                         # no token count: the reservation is kept
    _Handler.plan = [401]
    n = len(_Handler.seen)
    with pytest.raises(EngineError, match="AuthenticationError"):
        client.complete(MESSAGES, 1)
    assert len(_Handler.seen) == n + 1                                     # not repeated
    cancel = threading.Event()
    cancel.set()
    _Handler.plan = [503, 503, 503]
    with pytest.raises(RequestCancelled, match="stopped after 1 attempts"):
        client.complete(MESSAGES, 1, cancel)


def test_time_limit_charges_the_reservation(server, tmp_path):
    client = ChatClient(engine_at(server, timeout_s=0.3, attempts=1, price_input=1.0, price_output=10.0, cap_usd=1.0,
                                  ledger=str(tmp_path / "l.jsonl")))
    _Handler.plan = ["slow"]
    with pytest.raises(EngineError, match="time limit"):
        client.complete(MESSAGES, 1)
    assert client.meter.spent() > 0.02


def test_no_request_beyond_the_limit(server, tmp_path):
    client = ChatClient(engine_at(server, price_input=1.0, price_output=10.0, cap_usd=0.01,
                                  ledger=str(tmp_path / "l.jsonl")))
    with pytest.raises(CostCapReached):
        client.complete(MESSAGES, 1)
    assert _Handler.seen == []


def test_missing_key(monkeypatch):
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    with pytest.raises(EngineError, match="NO_SUCH_KEY"):
        ChatClient(engine_at("http://127.0.0.1:9/v1", api_key_env="NO_SUCH_KEY"))


# ---------------------------------------------------------------- Messages API
class _Messages(_Handler):
    def do_GET(self):
        self._send(200, {"type": "model", "id": "model-c", "display_name": "C", "created_at": "2026-01-01T00:00:00Z"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append(body)
        step = self.plan.pop(0) if self.plan else "end_turn"
        if isinstance(step, int):
            return self._send(step, {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
        self._send(200, {"id": "m", "type": "message", "role": "assistant", "model": "model-c", "stop_reason": step,
                         "stop_sequence": None, "usage": {"input_tokens": 100, "output_tokens": 20},
                         "content": [{"type": "thinking", "thinking": "", "signature": "s"},
                                     {"type": "text", "text": "hello"}]})


def test_messages_api(monkeypatch, tmp_path):
    monkeypatch.setenv("SOME_KEY", "k")
    _Messages.plan, _Messages.seen = [529, "end_turn", "max_tokens"], []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Messages)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    engine = EngineConfig("c", kind="anthropic", model="model-c", base_url=f"http://127.0.0.1:{httpd.server_port}",
                          api_key_env="SOME_KEY", effort="medium", temperature=None, top_p=None, send_seed=False,
                          price_input=1.0, price_output=10.0, cap_usd=1.0, ledger=str(tmp_path / "l.jsonl"), attempts=3)
    client = make_client(engine)
    try:
        assert client.identity() == {"model": {"id": "model-c"}}
        answer = client.complete([{"role": "system", "content": "rules"}, {"role": "user", "content": "go"}], 7)
        assert (answer.text, answer.finish_reason, answer.attempts) == ("hello", "stop", 2)
        assert (answer.prompt_tokens, answer.response_tokens) == (100, 20)
        assert answer.usd == pytest.approx(300e-6) == client.meter.spent()
        assert client.complete(MESSAGES, 1).finish_reason == "length"
    finally:
        client.close()
        httpd.shutdown()
        httpd.server_close()
    body = _Messages.seen[-2]
    assert body["system"] == "rules" and body["messages"] == [{"role": "user", "content": "go"}]
    assert not {"temperature", "top_p", "seed"} & set(body) and body["output_config"] == {"effort": "medium"}
    with pytest.raises(ValueError, match="sends no temperature"):
        EngineConfig("c", kind="anthropic", model="m", api_key_env="K", effort="low", price_input=1.0, cap_usd=1.0,
                     ledger="l")
