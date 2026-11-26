#!/usr/bin/env python3
"""Build a copy-to-Mac tarball/zip under dist-packages/ (not dist/)."""
from __future__ import annotations

import os
import shutil
import tarfile
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGING_NAME = f"localrl-macos-recorder-{date.today().isoformat()}"
OUT_DIR = ROOT / "dist-packages"
PYTHON_FILES = [
    "local_rl/__init__.py",
    "local_rl/schema.py",
    "local_rl/record_cli.py",
    "local_rl/cua_compat.py",
    "local_rl/privacy/__init__.py",
    "local_rl/privacy/consent.py",
    "local_rl/privacy/anonymize.py",
    "local_rl/privacy/secrets.py",
    "local_rl/privacy/pipeline.py",
]
README = """# local-rl macOS 录制器（复制到 M1 Pro 上用）

这个包只包含：Swift 录制器源码、编译说明，以及同意 / 启停 / 查看录音所需的 Python CLI。
没有训练代码，不依赖 torch。数据只写在你这台 Mac 的 `~/.local-rl/`，不会上传。

## 1. 解压

```bash
tar -xzf localrl-macos-recorder-*.tar.gz
cd localrl-macos-recorder-*/
```

需要：Python 3.10+（系统自带即可），以及 Swift（没有的话先 `xcode-select --install`）。

## 2. 编译录制器

```bash
cd recorder/macos
swift build -c release
# 产物：.build/release/localrl-recorder
cd ../..
```

若第一次编译报某个 AppKit / ApplicationServices API 签名不对：按编译器提示改即可（可选类型或枚举名），然后重新 `swift build -c release`。可移植核心（按键合并、脱敏、JSONL）已经在 Linux 上测过；类型检查和真机运行只能在 Mac 上做。

## 3. 授权（只做一次）

```bash
recorder/macos/.build/release/localrl-recorder --check-permissions
```

打开 **系统设置 → 隐私与安全性**，把下面两个都打开，并且加的是**这个二进制本身**以及你的终端（终端.app / iTerm / VS Code / Cursor）：

1. 辅助功能 Accessibility
2. 输入监控 Input Monitoring

然后 **彻底退出终端（Cmd-Q）再打开**。输入监控只对之后启动的进程生效，只关窗口不够。

## 4. 同意并开始录

在本包根目录：

```bash
export PYTHONPATH=.
python3 -m local_rl.record_cli consent init --grant macos_recorder
python3 -m local_rl.record_cli start
```

也可以直接跑二进制：`recorder/macos/.build/release/localrl-recorder`。

- 停止：`Ctrl-C`，或另开终端 `python3 -m local_rl.record_cli stop`
- 暂停 / 继续：`python3 -m local_rl.record_cli pause` / `resume`
- 状态 / 查看：`python3 -m local_rl.record_cli status` / `inspect`

输出在 `~/.local-rl/recordings/`（目录 0700，文件 0600）。不要在别人的登录会话里跑；若当前用户不是控制台用户，程序会退出。

更细的说明见 `recorder/macos/README.md`。

## 里面有什么

```
recorder/macos/     Swift 工程（不含 .build）
local_rl/           schema、隐私/同意、record_cli、cua_compat（inspect 会映射到 OpenCUA/pyautogui）
```

没有把完整的 local-rl 训练栈打进来。若你本机已经有一份完整仓库，也可以在仓库根目录用 `python -m local_rl consent ...` / `python -m local_rl record ...`。
"""


def _copy_macos(dst: Path) -> None:
    src = ROOT / "recorder" / "macos"
    for dirpath, dirnames, filenames in os.walk(src):
        rel = Path(dirpath).relative_to(src)
        parts = rel.parts
        if ".build" in parts or "__pycache__" in parts:
            dirnames.clear()
            continue
        dirnames[:] = [d for d in dirnames if d not in {".build", "__pycache__"}]
        target_dir = dst / "recorder" / "macos" / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in filenames:
            if name.endswith(".pyc"):
                continue
            shutil.copy2(Path(dirpath) / name, target_dir / name)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    staging = OUT_DIR / STAGING_NAME
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    (staging / "README.md").write_text(README, encoding="utf-8")
    _copy_macos(staging)
    for rel in PYTHON_FILES:
        dest = staging / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dest)
    (staging / "local_rl" / "py.typed").write_text("", encoding="utf-8") if False else None

    tar_path = OUT_DIR / f"{STAGING_NAME}.tar.gz"
    zip_path = OUT_DIR / f"{STAGING_NAME}.zip"
    if tar_path.exists():
        tar_path.unlink()
    if zip_path.exists():
        zip_path.unlink()
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(staging, arcname=STAGING_NAME)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in staging.rglob("*"):
            if f.is_file():
                zf.write(f, arcname=str(Path(STAGING_NAME) / f.relative_to(staging)))
    shutil.rmtree(staging)
    print(f"wrote {tar_path} ({tar_path.stat().st_size} bytes)")
    print(f"wrote {zip_path} ({zip_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
