"""Answers that once ended a run: the run records a violation and goes on, also when it is resumed."""
import pytest
from loop_stub import config, engine, search

from evoim.llm import Answer, ScriptedClient, declare_numbers, extract_program
from evoim.loop import read_calls
from evoim.program import load_program

HEAD = 'PARAMS = {"x": (0.02, 0.0001, 0.5, "log")}\ndef policy(assets, system, t, memory, c):\n    pf = assets["pf"]\n'
END = '    return np.where(pf > c["x"], REPAIR, INSPECT), pf'


def answer(line=""):
    return "```python\n" + HEAD + (f"    {line}\n" if line else "") + END + "\n```"


ANSWERS = {
    "hexadecimal": (answer("pf = pf * 0x" + "f" * 6000), False),
    "index": (answer("y = pf[:, 0x" + "f" * 6000 + ":]"), False),
    "decimal": (answer("pf = pf * 1" + "0" * 400), False),
    "surrogate before the code": ("idea \ud800\n" + answer(), True),
    "surrogate in the code": (answer("# \ud800"), True),
    "surrogate without code": ("\udc00", False),
    "line separator": (answer("# note \u2028 two words"), True),
    "form feed": (answer("# note \x0c (two words"), True),
    "carriage returns": (answer("pf = pf + 0").replace("\n", "\r"), True),
}


class Given(ScriptedClient):
    """Returns one given text."""

    def __init__(self, engine, text):
        super().__init__(engine)
        self.text = text

    def complete(self, messages, seed, cancel=None):
        return Answer(text=self.text, finish_reason="stop", reasoning=self.text)


@pytest.mark.parametrize("name", list(ANSWERS))
def test_run_survives_the_answer(tmp_path, name):
    text, valid = ANSWERS[name]
    _, summary = search(tmp_path, config(calls=2), client=Given(engine(), text))
    assert summary["status"] == "finished"
    first = next(r for r in read_calls(tmp_path) if r["iteration"] == 1)
    assert first["valid"] == valid and bool(first["violation"]) != valid
    _, again = search(tmp_path, config(calls=4), client=Given(engine(), text))
    assert again["status"] == "finished" and again["calls"] == 4


def test_numbers_inside_a_mask_are_declared():
    """action[pf > 0.05] = INSPECT is a common way to write a rule; an index such as x[:, 3] stays as it is."""
    found = extract_program(answer("pf = np.where(pf[:, 3:4] > 0, pf, pf)\n    y = pf * 0\n    y[pf > 0.05] = 7"))
    text, count = declare_numbers(found.program)
    program = load_program(text)
    assert count == 2 and set(program.params) == {"num1", "num2", "x"}
    assert "pf[:, 3:4]" in text and 'y[pf > c["num1"]] = c["num2"]' in text


def test_a_number_beyond_the_limit_is_not_declared():
    program = extract_program(ANSWERS["decimal"][0]).program
    assert declare_numbers(program) == (program, 0)
