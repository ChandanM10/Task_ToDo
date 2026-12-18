"""Eval harness. One command:

    python -m eval.run --all            # every committed run, judge, reports, COMPARISON.md

Re-running is free: every provider response is cached in results/cache/ and replayed with its
original usage and latency (add --offline to guarantee no network call is made). A single run:

    python -m eval.run --system engine   --model openai/gpt-oss-120b
    python -m eval.run --system baseline --model openai/gpt-oss-20b --subset

Phases per run: generate -> judge -> report. Outputs in results/runs/<tag>/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from engine.llm import LLM, BudgetExhausted
from eval.common import RESULTS, load_records, read_jsonl, subset_ids, write_jsonl

# The runs committed in results/. Budget note: the free-tier key allows 100 requests/day per
# model, so the baseline (~4.5 calls/message) runs on the stratified 16-message subset only.
RUNS = [
    {"system": "baseline", "model": "openai/gpt-oss-20b", "subset": True},
    {"system": "engine", "model": "openai/gpt-oss-20b", "subset": True},
    {"system": "engine", "model": "openai/gpt-oss-120b", "subset": False},
]


def tag_of(system: str, model: str, subset: bool) -> str:
    return f"{system}__{model.split('/')[-1]}__{'subset16' if subset else 'all60'}"


def generate(system: str, model: str, subset: bool, offline: bool = False) -> list[dict]:
    from eval.systems import make_system

    records = load_records()
    if subset:
        keep = set(subset_ids())
        records = [r for r in records if r["id"] in keep]
    sys_ = make_system(system, model, LLM("gen", offline=offline))
    outs = []
    for i, rec in enumerate(records, 1):
        try:
            out = sys_.run(rec)
        except BudgetExhausted as e:
            print(f"  budget exhausted at {rec['id']}: {e}. Partial run saved; rerun later (cache resumes).")
            break
        outs.append({"id": rec["id"], "system": system, "model": model, **out})
        replay = all(s.get("replayed", True) for s in out["steps"] if s.get("calls"))
        print(f"  [{i}/{len(records)}] {rec['id']} calls={out['provider_calls']} "
              f"lat={out['latency_s']:.2f}s{' (replayed)' if replay and out['provider_calls'] else ''}")
    return outs


def run_one(system: str, model: str, subset: bool, offline: bool, judge: bool = True) -> dict:
    from eval import metrics

    tag = tag_of(system, model, subset)
    out_dir = RESULTS / "runs" / tag
    print(f"== {tag}")
    outs = generate(system, model, subset, offline)
    write_jsonl(out_dir / "outputs.jsonl", outs)
    judgments = {}
    if judge:
        from eval.judge import judge_outputs

        try:
            judgments = judge_outputs(outs, offline=offline)
        except BudgetExhausted as e:
            print(f"  judge budget exhausted: {e}")
        write_jsonl(out_dir / "judgments.jsonl", [{"id": k, **v} for k, v in sorted(judgments.items())])
    n_expected = len(subset_ids()) if subset else len(load_records())
    report = metrics.report(outs, judgments, tag=tag, n_expected=n_expected)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (out_dir / "report.md").write_text(metrics.to_markdown(report))
    print(metrics.to_markdown(report))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="run every committed configuration and write COMPARISON.md")
    ap.add_argument("--system", choices=["engine", "baseline"])
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--subset", action="store_true", help="only the 16 ids in eval/subset_ids.txt")
    ap.add_argument("--offline", action="store_true", help="replay cached responses only; never call the provider")
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    if args.all:
        from eval.compare import write_comparison

        for cfg in RUNS:
            run_one(cfg["system"], cfg["model"], cfg["subset"], args.offline, judge=not args.no_judge)
        write_comparison()
    elif args.system:
        run_one(args.system, args.model, args.subset, args.offline, judge=not args.no_judge)
    else:
        ap.error("pass --all or --system")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
