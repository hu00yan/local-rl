"""Four NEW task families for sequential-edit / forgetting tests (not used by any earlier training or eval).

  fixr  - a real fix family: a 3-function module where ONE function is buggy; the prompt does not say which, so the
          agent has to read the code (the old fix_* tasks name the function and the operator in the prompt).
  sortu - sort + de-duplicate lines of a file into another file
  jsonf - read one key from a JSON file into a text file
  repl  - replace every occurrence of a word in a file (sed)

Every verifier is an inline `python3 -c` with the expected values embedded (nothing in the workspace to tamper
with). Instances are procedural: `new_tasks(fam, seed, n)`; use disjoint seed ranges for demo pool / gate / held-out
(`SEEDS`). Reference solutions are real action lists that pass their own verifier (tested).
"""
from __future__ import annotations

import json
import random

from .tasks import Task

FAMILIES = ("fixr", "sortu", "jsonf", "repl")
SEEDS = {"demo": 1000, "gate": 2000, "heldout": 9000}   # seed = base + family_index * 100 + round_offset

_FUNCS = {  # name -> (correct body, [wrong bodies], test cases (args, expected))
    "area": ("w * h", ["w + h", "w * w"], [((3, 4), 12), ((5, 2), 10)]),
    "perim": ("2 * (w + h)", ["2 * w + h", "w + h"], [((3, 4), 14), ((5, 2), 14)]),
    "mean2": ("(w + h) / 2", ["(w + h) / 3", "w + h / 2"], [((3, 5), 4.0), ((10, 20), 15.0)]),
}


def _fixr(rng: random.Random, i: int, seed: int) -> Task:
    mod = rng.choice(["shapes", "geom", "calc2", "mathx"]) + str(i)
    bad = rng.choice(sorted(_FUNCS))
    wrong = rng.choice(_FUNCS[bad][1])

    def src(buggy: bool) -> str:
        out = []
        for name in sorted(_FUNCS):
            body = wrong if (buggy and name == bad) else _FUNCS[name][0]
            out.append(f"def {name}(w, h):\n    return {body}\n")
        return "\n".join(out)

    asserts = "; ".join(f"assert {n}{a} == {e!r}" for n in sorted(_FUNCS) for a, e in _FUNCS[n][2])
    test = f"from {mod} import *\n" + "\n".join(f"assert {n}{a} == {e!r}" for n in sorted(_FUNCS) for a, e in _FUNCS[n][2]) + "\nprint('ok')\n"
    return Task(
        id=f"new_fixr_{seed}_{i}",
        prompt=f"`python3 test_{mod}.py` fails because of a bug somewhere in {mod}.py. Find it and fix it.",
        files={f"{mod}.py": src(True), f"test_{mod}.py": test},
        verify_cmd=f"python3 -c \"from {mod} import *; {asserts}\"",
        max_steps=5,
        solution=[{"type": "read_file", "path": f"{mod}.py"},
                  {"type": "write_file", "path": f"{mod}.py", "content": src(False)},
                  {"type": "bash", "command": f"python3 test_{mod}.py"}, {"type": "submit"}])


def _sortu(rng: random.Random, i: int, seed: int) -> Task:
    words = rng.sample(["pear", "apple", "fig", "kiwi", "plum", "lime", "date", "nut", "yam", "oat"], 5)
    lines = [rng.choice(words) for _ in range(9)] + words[:2]
    rng.shuffle(lines)
    src, dst = f"in{i}.txt", f"sorted{i}.txt"
    want = sorted(set(lines))
    return Task(
        id=f"new_sortu_{seed}_{i}",
        prompt=f"{src} has one word per line, with repeats. Write the distinct words, sorted alphabetically, one per line, into {dst}.",
        files={src: "\n".join(lines) + "\n"},
        verify_cmd=f"python3 -c \"assert open('{dst}').read().split() == {want!r}\"",
        max_steps=3,
        solution=[{"type": "bash", "command": f"sort -u {src} > {dst}"}, {"type": "submit"}])


def _jsonf(rng: random.Random, i: int, seed: int) -> Task:
    key = rng.choice(["port", "host", "name", "mode", "level"])
    val = str(rng.randint(10, 9999)) if key in ("port", "level") else rng.choice(["alpha", "beta", "gamma", "delta"]) + str(rng.randint(1, 9))
    other = {k: f"v{rng.randint(1, 99)}" for k in ("a", "b", "c")}
    data = dict(other, **{key: val})
    src, dst = f"cfg{i}.json", f"{key}{i}.txt"
    return Task(
        id=f"new_jsonf_{seed}_{i}",
        prompt=f"{src} is a JSON object. Write the value of its \"{key}\" field (just the value) into {dst}.",
        files={src: json.dumps(data, indent=1) + "\n"},
        verify_cmd=f"python3 -c \"assert open('{dst}').read().strip() == {val!r}\"",
        max_steps=3,
        solution=[{"type": "bash", "command": f"python3 -c \"import json; print(json.load(open('{src}'))['{key}'])\" > {dst}"},
                  {"type": "submit"}])


def _repl(rng: random.Random, i: int, seed: int) -> Task:
    old = rng.choice(["foo", "todo", "draft", "beta"])
    new = rng.choice(["bar", "done", "final", "stable"])
    fn = f"note{i}.txt"
    text = "\n".join(f"{rng.choice(['x', 'the', 'a'])} {old} {rng.choice(['y', 'z', 'end'])}" for _ in range(4)) + "\n"
    return Task(
        id=f"new_repl_{seed}_{i}",
        prompt=f"In {fn}, replace every occurrence of '{old}' with '{new}' (edit the file in place).",
        files={fn: text},
        verify_cmd=f"python3 -c \"assert open('{fn}').read() == {text.replace(old, new)!r}\"",
        max_steps=3,
        solution=[{"type": "bash", "command": f"sed -i 's/{old}/{new}/g' {fn}"}, {"type": "submit"}])


_GEN = {"fixr": _fixr, "sortu": _sortu, "jsonf": _jsonf, "repl": _repl}


def new_tasks(fam: str, seed: int, n: int) -> dict[str, Task]:
    """n deterministic instances of one new family. Different `seed` -> different instances."""
    rng = random.Random(f"{fam}-{seed}")
    out = {}
    for i in range(n):
        t = _GEN[fam](rng, i, seed)
        out[t.id] = t
    return out


def seed_for(kind: str, fam: str, offset: int = 0) -> int:
    return SEEDS[kind] + FAMILIES.index(fam) * 100 + offset
