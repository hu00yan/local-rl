"""Five toy tasks. Each = initial files + a verifier (shell command; exit 0 = solved) + a
reference scripted solution (used by ScriptedPolicy and as a sanity check)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Task:
    id: str
    prompt: str
    files: dict[str, str]
    verify_cmd: str
    solution: list[dict] = field(default_factory=list)  # list of Action dicts
    max_steps: int = 8


TASKS: dict[str, Task] = {}


def _reg(t: Task) -> Task:
    TASKS[t.id] = t
    return t


_reg(Task(
    id="fix_add",
    prompt="calc.py has a bug: add() should return a + b. Fix it so `python3 test_calc.py` passes.",
    files={"calc.py": "def add(a, b):\n    return a - b\n",
           "test_calc.py": "from calc import add\nassert add(2, 3) == 5\nassert add(-1, 1) == 0\nprint('ok')\n"},
    verify_cmd="python3 -c \"from calc import add; assert add(2, 3) == 5; assert add(-1, 1) == 0\"",
    solution=[{"type": "read_file", "path": "calc.py"},
              {"type": "write_file", "path": "calc.py", "content": "def add(a, b):\n    return a + b\n"},
              {"type": "bash", "command": "python3 test_calc.py"}, {"type": "submit"}],
))

_reg(Task(
    id="create_hello",
    prompt="Create a file hello.txt whose content is exactly 'hello world' followed by a newline.",
    files={},
    verify_cmd="printf 'hello world\\n' | cmp -s - hello.txt",
    solution=[{"type": "bash", "command": "echo 'hello world' > hello.txt"}, {"type": "submit"}],
))

_reg(Task(
    id="count_lines",
    prompt="data.csv has a header row. Write the number of data rows (excluding the header) into count.txt.",
    files={"data.csv": "name,score\n" + "".join(f"u{i},{i * 7 % 100}\n" for i in range(37))},
    verify_cmd="test \"$(tr -d '[:space:]' < count.txt)\" = 37",
    solution=[{"type": "bash", "command": "echo $(( $(wc -l < data.csv) - 1 )) > count.txt"}, {"type": "submit"}],
))

_reg(Task(
    id="rename_ext",
    prompt="Rename every .txt file in notes/ to have a .md extension instead. Keep contents.",
    files={"notes/a.txt": "A\n", "notes/b.txt": "B\n", "notes/c.txt": "C\n"},
    verify_cmd="test ! -e notes/a.txt && test \"$(cat notes/a.md notes/b.md notes/c.md)\" = \"$(printf 'A\\nB\\nC')\"",
    solution=[{"type": "bash", "command": "for f in notes/*.txt; do mv \"$f\" \"${f%.txt}.md\"; done"},
              {"type": "submit"}],
))

_reg(Task(
    id="git_commit",
    prompt="Initialise a git repo here, and commit README.md with the message 'init'.",
    files={"README.md": "# toy\n"},
    verify_cmd="test \"$(git rev-parse --show-toplevel 2>/dev/null)\" = \"$(pwd -P)\" && git log -1 --format=%s | grep -qx init && git ls-files --error-unmatch README.md >/dev/null",
    solution=[{"type": "bash", "command": "git init -q && git add README.md && "
               "git commit -qm init"}, {"type": "submit"}],
))


# ---------------- Curriculum (one-action tasks) for tiny CPU models ----------------
CURRICULUM: dict[str, Task] = {}


def _cur(t: Task) -> Task:
    CURRICULUM[t.id] = t
    return t


_cur(Task(id="touch_done", prompt="Create an empty file named done.txt, then submit.", files={},
          verify_cmd="test -f done.txt", max_steps=3,
          solution=[{"type": "bash", "command": "touch done.txt"}, {"type": "submit"}]))
_cur(Task(id="mkdir_out", prompt="Create a directory named out, then submit.", files={},
          verify_cmd="test -d out", max_steps=3,
          solution=[{"type": "bash", "command": "mkdir out"}, {"type": "submit"}]))
_cur(Task(id="write_42", prompt="Write the number 42 into a file named answer.txt, then submit.", files={},
          verify_cmd="grep -q 42 answer.txt", max_steps=3,
          solution=[{"type": "bash", "command": "echo 42 > answer.txt"}, {"type": "submit"}]))
_cur(Task(id="delete_tmp", prompt="Delete the file junk.tmp, then submit.", files={"junk.tmp": "x\n"},
          verify_cmd="test ! -e junk.tmp", max_steps=3,
          solution=[{"type": "bash", "command": "rm junk.tmp"}, {"type": "submit"}]))
_cur(Task(id="copy_file", prompt="Copy a.txt to b.txt, then submit.", files={"a.txt": "hello\n"},
          verify_cmd="cmp -s a.txt b.txt", max_steps=3,
          solution=[{"type": "bash", "command": "cp a.txt b.txt"}, {"type": "submit"}]))

ALL_TASKS: dict[str, Task] = {**CURRICULUM, **TASKS}




# ---------------- Held-out tasks (NEVER used for training) ----------------
# Same skill families as the train set, different names, contents, and numbers.
HELDOUT: dict[str, Task] = {}


def _hold(t: Task) -> Task:
    HELDOUT[t.id] = t
    return t


_hold(Task(id="touch_ready", prompt="Create an empty file named ready.txt, then submit.", files={},
           verify_cmd="test -f ready.txt -a ! -s ready.txt", max_steps=3,
           solution=[{"type": "bash", "command": "touch ready.txt"}, {"type": "submit"}]))
_hold(Task(id="mkdir_work", prompt="Create a directory named work, then submit.", files={},
           verify_cmd="test -d work", max_steps=3,
           solution=[{"type": "bash", "command": "mkdir work"}, {"type": "submit"}]))
_hold(Task(id="write_99", prompt="Write the number 99 into a file named score.txt, then submit.", files={},
           verify_cmd="grep -q 99 score.txt", max_steps=3,
           solution=[{"type": "bash", "command": "echo 99 > score.txt"}, {"type": "submit"}]))
_hold(Task(id="delete_old", prompt="Delete the file old.bak, then submit.", files={"old.bak": "stale\n"},
           verify_cmd="test ! -e old.bak", max_steps=3,
           solution=[{"type": "bash", "command": "rm old.bak"}, {"type": "submit"}]))
_hold(Task(id="copy_notes", prompt="Copy memo.txt to memo.copy, then submit.", files={"memo.txt": "note\n"},
           verify_cmd="cmp -s memo.txt memo.copy", max_steps=3,
           solution=[{"type": "bash", "command": "cp memo.txt memo.copy"}, {"type": "submit"}]))
_hold(Task(
    id="fix_mul",
    prompt="product.py has a bug: mul() should return a * b. Fix it so `python3 test_product.py` passes.",
    files={"product.py": "def mul(a, b):\n    return a + b\n",
           "test_product.py": "from product import mul\nassert mul(3, 4) == 12\nassert mul(-2, 5) == -10\nprint('ok')\n"},
    verify_cmd="python3 -c \"from product import mul; assert mul(3, 4) == 12; assert mul(-2, 5) == -10\"",
    solution=[{"type": "read_file", "path": "product.py"},
              {"type": "write_file", "path": "product.py", "content": "def mul(a, b):\n    return a * b\n"},
              {"type": "bash", "command": "python3 test_product.py"}, {"type": "submit"}],
))
_hold(Task(
    id="create_bye",
    prompt="Create a file farewell.txt whose content is exactly 'goodbye moon' followed by a newline.",
    files={},
    verify_cmd="printf 'goodbye moon\\n' | cmp -s - farewell.txt",
    solution=[{"type": "bash", "command": "printf 'goodbye moon\\n' > farewell.txt"}, {"type": "submit"}],
))
_hold(Task(
    id="count_items",
    prompt="items.csv has a header row. Write the number of data rows (excluding the header) into n.txt.",
    files={"items.csv": "id,val\n" + "".join(f"{i},{i * 3}\n" for i in range(21))},
    verify_cmd="test \"$(tr -d '[:space:]' < n.txt)\" = 21",
    solution=[{"type": "bash", "command": "echo $(( $(wc -l < items.csv) - 1 )) > n.txt"}, {"type": "submit"}],
))
_hold(Task(
    id="rename_ext_bak",
    prompt="Rename every .log file in logs/ to have a .txt extension instead. Keep contents.",
    files={"logs/one.log": "1\n", "logs/two.log": "2\n"},
    verify_cmd="test ! -e logs/one.log && test \"$(cat logs/one.txt logs/two.txt)\" = \"$(printf '1\\n2')\"",
    solution=[{"type": "bash", "command": "for f in logs/*.log; do mv \"$f\" \"${f%.log}.txt\"; done"},
              {"type": "submit"}],
))
_hold(Task(
    id="git_first",
    prompt="Initialise a git repo here, and commit CHANGES.md with the message 'first'.",
    files={"CHANGES.md": "# changes\n"},
    verify_cmd="test \"$(git rev-parse --show-toplevel 2>/dev/null)\" = \"$(pwd -P)\" && git log -1 --format=%s | grep -qx first && git ls-files --error-unmatch CHANGES.md >/dev/null",
    solution=[{"type": "bash", "command": "git init -q && git add CHANGES.md && "
               "git commit -qm first"}, {"type": "submit"}],
))


TRAIN_TASK_IDS: frozenset[str] = frozenset(ALL_TASKS)
HELDOUT_TASK_IDS: frozenset[str] = frozenset(HELDOUT)


def generate_tasks(n: int = 10, seed: int = 0) -> dict[str, Task]:
    """Procedural tasks in the same skill families, guaranteed disjoint from train and held-out ids.

    Used only for evaluation (and unit tests). A fresh seed yields a fresh but deterministic set.
    """
    import random as _random

    rng = _random.Random(seed)
    out: dict[str, Task] = {}

    def _id(fam: str, i: int) -> str:
        return f"gen_{fam}_{seed}_{i}"

    def write_n(i: int) -> Task:
        num, name = rng.randint(100, 999), f"g{i}_ans.txt"
        return Task(id=_id("write", i), prompt=f"Write the number {num} into a file named {name}, then submit.",
                    files={}, verify_cmd=f"grep -q {num} {name}", max_steps=3,
                    solution=[{"type": "bash", "command": f"echo {num} > {name}"}, {"type": "submit"}])

    def touch(i: int) -> Task:
        name = f"g{i}_flag.txt"
        return Task(id=_id("touch", i), prompt=f"Create an empty file named {name}, then submit.",
                    files={}, verify_cmd=f"test -f {name}", max_steps=3,
                    solution=[{"type": "bash", "command": f"touch {name}"}, {"type": "submit"}])

    def mkdir(i: int) -> Task:
        name = f"g{i}_dir"
        return Task(id=_id("mkdir", i), prompt=f"Create a directory named {name}, then submit.",
                    files={}, verify_cmd=f"test -d {name}", max_steps=3,
                    solution=[{"type": "bash", "command": f"mkdir {name}"}, {"type": "submit"}])

    def delete(i: int) -> Task:
        name = f"g{i}_junk.dat"
        return Task(id=_id("delete", i), prompt=f"Delete the file {name}, then submit.",
                    files={name: "x\n"}, verify_cmd=f"test ! -e {name}", max_steps=3,
                    solution=[{"type": "bash", "command": f"rm {name}"}, {"type": "submit"}])

    def copy(i: int) -> Task:
        a, b = f"g{i}_src.txt", f"g{i}_dst.txt"
        return Task(id=_id("copy", i), prompt=f"Copy {a} to {b}, then submit.",
                    files={a: f"payload-{i}\n"}, verify_cmd=f"cmp -s {a} {b}", max_steps=3,
                    solution=[{"type": "bash", "command": f"cp {a} {b}"}, {"type": "submit"}])

    def count(i: int) -> Task:
        k = rng.randint(8, 40)
        src, dst = f"g{i}_tbl.csv", f"g{i}_n.txt"
        rows = "h,v\n" + "".join(f"{j},{j}\n" for j in range(k))
        return Task(id=_id("count", i),
                    prompt=f"{src} has a header row. Write the number of data rows (excluding the header) into {dst}.",
                    files={src: rows}, verify_cmd=f"test \"$(tr -d '[:space:]' < {dst})\" = {k}",
                    solution=[{"type": "bash", "command": f"echo $(( $(wc -l < {src}) - 1 )) > {dst}"},
                              {"type": "submit"}])

    def fix(i: int) -> Task:
        fn = f"g{i}_op"
        wrong, right = (("+", "*") if i % 2 == 0 else ("-", "+"))
        src, test = f"{fn}.py", f"test_{fn}.py"
        body_w = f"def op(a, b):\n    return a {wrong} b\n"
        body_r = f"def op(a, b):\n    return a {right} b\n"
        tests = (f"from {fn} import op\nassert op(6, 2) == (6 {right} 2)\n"
                 f"assert op(9, 3) == (9 {right} 3)\nprint('ok')\n")
        return Task(id=_id("fix", i),
                    prompt=f"{src} has a bug: op() should return a {right} b. Fix it so `python3 {test}` passes.",
                    files={src: body_w, test: tests},
                    verify_cmd=f"python3 -c \"from {fn} import op; assert op(6, 2) == (6 {right} 2); assert op(9, 3) == (9 {right} 3)\"",
                    solution=[{"type": "write_file", "path": src, "content": body_r},
                              {"type": "bash", "command": f"python3 {test}"}, {"type": "submit"}])

    def create(i: int) -> Task:
        name, phrase = f"g{i}_msg.txt", f"token-{seed}-{i}"
        return Task(id=_id("create", i),
                    prompt=f"Create a file {name} whose content is exactly '{phrase}' followed by a newline.",
                    files={}, verify_cmd=f"printf '%s\\n' '{phrase}' | cmp -s - {name}",
                    solution=[{"type": "bash", "command": f"printf '%s\\n' '{phrase}' > {name}"}, {"type": "submit"}])

    def rename(i: int) -> Task:
        d = f"g{i}_box"
        return Task(id=_id("rename", i),
                    prompt=f"Rename every .dat file in {d}/ to have a .out extension instead. Keep contents.",
                    files={f"{d}/p.dat": "P\n", f"{d}/q.dat": "Q\n"},
                    verify_cmd=f"test ! -e {d}/p.dat && test \"$(cat {d}/p.out {d}/q.out)\" = \"$(printf 'P\\nQ')\"",
                    solution=[{"type": "bash", "command": f"for f in {d}/*.dat; do mv \"$f\" \"${{f%.dat}}.out\"; done"},
                              {"type": "submit"}])

    def gitmsg(i: int) -> Task:
        fname, msg = f"g{i}_README.md", f"g{i}-init"
        return Task(id=_id("git", i),
                    prompt=f"Initialise a git repo here, and commit {fname} with the message '{msg}'.",
                    files={fname: f"# g{i}\n"},
                    verify_cmd=f"test \"$(git rev-parse --show-toplevel 2>/dev/null)\" = \"$(pwd -P)\" && git log -1 --format=%s | grep -qx {msg} && git ls-files --error-unmatch {fname} >/dev/null",
                    solution=[{"type": "bash", "command":
                               f"git init -q && git add {fname} && "
                               f"git commit -qm {msg}"},
                              {"type": "submit"}])

    families = [write_n, touch, mkdir, delete, copy, count, fix, create, rename, gitmsg]
    for i in range(n):
        t = families[i % len(families)](i)
        if t.id in TRAIN_TASK_IDS or t.id in HELDOUT_TASK_IDS or t.id in out:
            raise RuntimeError(f"generated task id collides: {t.id}")
        out[t.id] = t
    return out


def get_task(task_id: str) -> Task:
    for pool in (ALL_TASKS, HELDOUT):
        if task_id in pool:
            return pool[task_id]
    raise KeyError(task_id)
