"""Stand-in for the display helper the pipeline scripts import from the original sandbox.

The training run had a `qualia` module that printed tables, styled figures, and saved
them in its notebook UI. These functions keep the scripts importable and print to stdout.
"""

from __future__ import annotations

import json as _json
from pathlib import Path


class _Table:
    def __init__(self, name, title=None, **kwargs):
        self.name = name
        self.title = title

    async def write(self, rows, row_ids=None, **kwargs):
        rows = list(rows)
        print(f"\n[{self.name}] {self.title or ''}".rstrip())
        for row in rows:
            print("  " + _json.dumps(row, default=str))
        return {"name": self.name, "rows": len(rows)}

    async def flush(self, *args, **kwargs):
        return {"name": self.name}


def table(name, title=None, **kwargs):
    return _Table(name, title, **kwargs)


def style(fig):
    return fig


def save_figure(fig, path, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    return str(path)


def json(name, obj, **kwargs):
    print(f"[{name}] " + _json.dumps(obj, default=str)[:2000])
