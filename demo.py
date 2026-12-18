"""Try the bot.

    python demo.py                      # 8 messages from the test set, replayed: no key needed
    python demo.py "your message" ...   # your own messages: one live call each, needs a key in .env
    python demo.py --offline ...        # never call the provider

Test-set messages replay the responses recorded during the eval (results/cache/gen.jsonl, read
only), so what you see is exactly what was measured. New live calls are saved to .demo_cache/,
which git ignores, so the demo never changes the committed results.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import engine.llm as llm_mod  # noqa: E402

llm_mod.CACHE_DIR = ROOT / ".demo_cache"  # live calls made by the demo go here

from engine.engine import Engine  # noqa: E402
from engine.llm import LLM  # noqa: E402
from eval.common import load_records  # noqa: E402

# Cover each language, a lead in number words, a prompt injection and a knowledge-base gap.
EXAMPLES = ["c002", "c023", "c046", "c056", "c050", "c057", "c013", "c054"]
LANG = {"en": "English", "ne_deva": "Nepali, Devanagari", "ne_latin": "Nepali, romanised"}
EXPECT = {True: "should answer", False: "should refuse: not in the knowledge base", None: "no question asked"}
TTY = sys.stdout.isatty()


def style(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if TTY else text


def show(i: int, msg: str, out: dict, label: str) -> tuple[int, float]:
    gen = [s for s in out["steps"] if s.get("calls")]
    cost = sum(s.get("cost_usd") or 0 for s in gen)
    how = "no model call" if not gen else ("replayed from the eval" if all(s.get("replayed") for s in gen) else "live call")
    lead = out["lead_fields"]
    status = out["status"]
    print(style("2", "─" * 78))
    lang = LANG.get(out["reply_target"], out["reply_target"])
    print(style("1", f"[{i}] Customer") + " " + style("2", f"({lang}; {label})"))
    print(f"    {style('36', msg)}")
    print(f"    {style('1', 'Bot:')} {style('32', out['reply'])}")
    print(f"    {style('2', 'lead:')} name={lead.get('name') or '-'}  phone={lead.get('phone') or '-'}  "
          f"branch={lead.get('preferred_branch') or '-'}")
    print(f"    {style('2', 'status:')} {style('33' if status == 'not_in_kb' else '32', status)}  "
          f"{style('2', '|')} calls: {out['provider_calls']} ({how})  {style('2', '|')} ${cost:.5f}  "
          f"{style('2', '|')} {out['latency_s']:.2f} s")
    return out["provider_calls"], cost


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--offline"]
    llm = LLM("demo", offline="--offline" in sys.argv)
    for line in (ROOT / "results" / "cache" / "gen.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():  # the eval's recordings, read only
            row = json.loads(line)
            llm.cache.data.setdefault(row["key"], row)
    bot = Engine(llm)

    if args:
        items = [(m, [], "your message") for m in args]
    else:
        recs = {r["id"]: r for r in load_records()}
        items = [(recs[i]["message"], recs[i].get("history") or [], f"test set {i}, {EXPECT[recs[i]['kb_answerable']]}")
                 for i in EXAMPLES]

    print(f"\n{style('1', 'Pulse Fitness Nepal support bot')}  {style('2', '(gpt-oss-120b, at most one model call per message)')}\n")
    calls = cost = 0.0
    done = 0
    for i, (msg, history, label) in enumerate(items, 1):
        try:
            out = bot.handle(msg, history)
        except Exception as e:  # no key, offline, or the provider's daily limit
            print(style("2", "─" * 78))
            print(f"[{i}] {msg}\n    {style('31', 'could not call the provider:')} {str(e)[:200]}")
            print("    Put a Groq key in .env (see .env.example), or run without arguments to replay the test set.")
            continue
        c, d = show(i, msg, out, label)
        calls, cost, done = calls + c, cost + d, done + 1
    print(style("2", "─" * 78))
    if done:
        plural = lambda n, w: f"{n} {w}" + ("" if n == 1 else "s")  # noqa: E731
        print(f"{style('1', 'Total:')} {plural(int(calls), 'model call')} for {plural(done, 'message')} ({calls / done:.2f} per message; "
              f"the budget is 2.0 and the baseline used 4.4). Cost ${cost:.5f}.\n")


if __name__ == "__main__":
    main()
