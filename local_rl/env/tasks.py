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
    verify_cmd="python3 test_calc.py",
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
    verify_cmd="git log -1 --format=%s | grep -qx init && git ls-files --error-unmatch README.md >/dev/null",
    solution=[{"type": "bash", "command": "git init -q && git add README.md && "
               "git -c user.name=agent -c user.email=agent@localhost commit -qm init"}, {"type": "submit"}],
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


def get_task(task_id: str) -> Task:  # noqa: F811  (re-define to include curriculum)
    return ALL_TASKS[task_id]
