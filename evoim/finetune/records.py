"""Search runs that may enter the training data, and the checks of their origin.

Only prompts and answers of the engines in ``ENGINES`` may be used: the local open-weight model and, for a
compared variant, DeepSeek V4.1 Flash, whose terms allow training on outputs. The rule is enforced three times: the header of
a run must match an allowed engine and its folder, every record must carry the name of this engine, and every rule
quoted in a prompt must be a program of the same run or of the fixed initial population.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from evoim.loop import _source_hash

LOCAL_ENGINE = "gemma-4-12b"
HOSTED_ENGINE = "deepseek-flash"
ENGINES = {                              # engine -> model, address, run folders that may be read
    LOCAL_ENGINE: ("gemma-4-12b-it", ("http://127.0.0.1:", "http://localhost:"), ("runs/main/gemma", "runs/study/gemma")),
    HOSTED_ENGINE: ("deepseek-flash", ("https://api.deepseek.com",), ("runs/finetune/deepseek",)),
}
PROMPT_VERSION = "6815d1f859b774da"
SOURCE_HASH = _source_hash()             # searches with another version of the package are refused
SOURCES = tuple(folder for _, _, folders in ENGINES.values() for folder in folders)
OWN_MODELS = ("evoim12b", "variant_stored", "variant_added")   # fine-tuned here: no source of data, and what they write may repeat a training rule
INITIAL = ("initial_expert_heuristic", "initial_no_action", "initial_threshold")

_QUOTED = re.compile(r"^(?:PARENT|SECOND) RULE \(cost .*\)\n```python\n(.*?)\n```", re.M | re.S)


class OriginError(ValueError):
    """A record that is not from an allowed engine."""


def normalized(text: str) -> str:
    """Program text without comments and layout; the values of the constants stay."""
    try:
        return ast.unparse(ast.parse(text))
    except (SyntaxError, ValueError, RecursionError):
        return "\n".join(line.rstrip() for line in text.splitlines() if line.strip())


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def quoted_rules(messages: list[dict]) -> list[str]:
    """The parent rules that the user message shows."""
    return _QUOTED.findall(messages[1]["content"])


def check_header(header: dict, folder: str | None = None) -> None:
    """Raises OriginError when the run is not a plain search of an allowed engine with the current prompts.

    ``folder`` is the path of the run relative to the project; when it is given it must lie in a folder of the engine.
    """
    engine, config = header["engine"], header["config"]
    if engine["name"] not in ENGINES:
        raise OriginError(f"engine {engine['name']}")
    model, hosts, folders = ENGINES[engine["name"]]
    if engine["model"] != model or engine["kind"] != "openai" or not engine["base_url"].startswith(hosts) or not engine.get("training_use"):
        raise OriginError(f"the run header does not describe the allowed engine {engine['name']}")
    if folder is not None and str(Path(folder).parent) not in folders:
        raise OriginError(f"{folder} is not a folder of the engine {engine['name']}")
    if config["initial_files"] or config["card_file"]:
        raise OriginError("the run starts from further programs or uses another problem card")
    if header["prompt_version"] != PROMPT_VERSION or header["source_hash"] != SOURCE_HASH:
        raise OriginError("other prompt or code version")
    if "learned" in config["feedback_groups"]:
        raise OriginError("the feedback contains statistics of learned policies")


@dataclass
class Run:
    folder: str
    header: dict
    records: list
    rendered: dict                       # program id -> text shown in prompts, normalized

    @property
    def setting(self) -> str:
        return self.header["setting"]

    @property
    def id(self) -> str:
        return self.header["run_id"]


def check_records(header: dict, records: list, rendered: dict) -> None:
    """Every record is written by the engine of its run and quotes only programs of this run."""
    engine = header["engine"]["name"]
    if engine not in ENGINES:
        raise OriginError(f"engine {engine}")
    own = set(rendered.values())
    for r in records:
        if r["iteration"] == 0:
            if r["program_id"] not in INITIAL or r["engine"]:
                raise OriginError(f"{header['run_id']}: unknown initial program {r['program_id']}")
            continue
        if r["engine"] != engine or r["run_id"] != header["run_id"]:
            raise OriginError(f"{header['run_id']} {r['program_id']}: engine {r['engine']!r}")
        quoted = quoted_rules(r["messages"])
        if r["parent_ids"] and not quoted:
            raise OriginError(f"{header['run_id']} {r['program_id']}: the parent rule was not found in the prompt")
        for text in quoted:
            if normalized(text) not in own:
                raise OriginError(f"{header['run_id']} {r['program_id']}: a quoted rule is not a program of this run")


def load_run(folder: Path, root: Path) -> Run:
    from evoim.loop import read_calls
    from evoim.program import load_program
    header = json.loads((folder / "run.json").read_text())
    check_header(header, str(folder.relative_to(root)))
    records = read_calls(folder)
    rendered = {r["program_id"]: normalized(load_program(r["program_text"]).render(r["constants_after"]))
                for r in records if r["valid"] and r["stage3_cost"] is not None and not r["duplicate_of"]}
    check_records(header, records, rendered)
    return Run(str(folder.relative_to(root)), header, records, rendered)


def finished(folder: Path) -> bool:
    path = folder / "summary.json"
    return path.exists() and json.loads(path.read_text())["status"] == "finished"


def foreign_programs(root: Path) -> set[str]:
    """Hashes of all normalized programs of engines that are not allowed, from every run folder.

    Copies of the fixed initial programs are left out: they belong to the project and stand in the prompts of all engines.
    """
    from evoim.archive import structure_key
    from evoim.loop import read_calls
    out = set()
    for path in sorted((root / "runs").rglob("run.json")):
        header = json.loads(path.read_text())
        engine = header.get("engine")
        name = engine.get("name") if isinstance(engine, dict) else engine
        if name in (*ENGINES, *OWN_MODELS, "none", None) or not any((path.parent / f).exists() for f in ("calls.jsonl", "calls.jsonl.gz")):
            continue
        records = read_calls(path.parent)
        initial = {structure_key(r["program_text"]) for r in records if r["program_id"] in INITIAL}
        for r in records:
            if r.get("engine") and r.get("program_text") and structure_key(r["program_text"]) not in initial:
                out.add(text_hash(normalized(r["program_text"])))
                if r.get("valid") and r.get("constants_after"):
                    from evoim.program import load_program
                    out.add(text_hash(normalized(load_program(r["program_text"]).render(r["constants_after"]))))
    return out
