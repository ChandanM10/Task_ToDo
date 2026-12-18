"""Shared loaders for the eval harness."""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"


def load_records(labels: str = "corrected") -> list[dict]:
    """The 60 labelled messages. labels='corrected' applies eval/label_corrections.json."""
    recs = [json.loads(l) for l in (ROOT / "conversations.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if labels == "original":
        return recs
    by_id = {r["id"]: r for r in recs}
    for fix in json.loads((ROOT / "eval" / "label_corrections.json").read_text(encoding="utf-8")):
        rec = by_id[fix["id"]]
        node, *path = fix["field"].split(".")
        if path:
            rec[node] = copy.deepcopy(rec[node])
            rec[node][path[0]] = fix["corrected"]
        else:
            rec[node] = fix["corrected"]
    return recs


def subset_ids() -> list[str]:
    lines = (ROOT / "eval" / "subset_ids.txt").read_text().splitlines()
    return [l.strip() for l in lines if l.strip() and not l.startswith("#")]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
