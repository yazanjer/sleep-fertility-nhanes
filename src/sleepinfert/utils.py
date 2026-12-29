"""Small helpers: logging, JSON, git commit id."""
from __future__ import annotations

import json
import os
import subprocess
import time

import numpy as np


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class _Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return super().default(o)


def save_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, cls=_Enc)
    os.replace(tmp, path)


def load_json(path: str):
    with open(path) as fh:
        return json.load(fh)


def git_commit() -> str | None:
    c = os.environ.get("GIT_COMMIT")
    if c:
        return c
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True,
                              text=True).stdout.strip() or None
    except Exception:
        return None


def push_dir(branch: str, src_dir: str, max_mb: float = 45.0) -> bool:
    """Kept as a hook at the end of each stage: outputs stay in ``src_dir`` on the local disk."""
    return True
