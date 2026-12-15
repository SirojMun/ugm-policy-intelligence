#!/usr/bin/env python3
"""Does the answer state the asked fact up front?

For each question in data/benchmark/direct_answer_probe.jsonl (answers checked by hand against the
corpus, with every acceptable variant listed), report whether the first answer line (the
"Jawaban singkat" line when present, else the first bullet) contains an accepted answer, whether
the answer contains it anywhere, and how many bullets the answer has.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
for p in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_abstention import build_runner  # noqa: E402
from src.eval_harness import load_jsonl_rows  # noqa: E402

SHORT_PREFIX = "Jawaban singkat:"


def first_line(answer: str) -> str:
    lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    for ln in lines:
        if ln.startswith(SHORT_PREFIX):
            return ln
    return next((ln for ln in lines if ln.startswith("•")), lines[0] if lines else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="B6")
    parser.add_argument("--probe", default="data/benchmark/direct_answer_probe.jsonl")
    parser.add_argument("--show", action="store_true", help="Print the first line of every answer")
    args = parser.parse_args()

    runner = build_runner()
    rows = load_jsonl_rows(args.probe)
    up_front = anywhere = 0
    bullets_total = 0
    head_chars = 0
    for row in rows:
        resp = runner.run(config_id=args.config, query=row["query"])
        pats = [re.compile(p, re.IGNORECASE) for p in row["accept"]]
        head = first_line(resp.answer)
        in_head = resp.verdict == "supported" and any(p.search(head) for p in pats)
        in_any = resp.verdict == "supported" and any(p.search(resp.answer) for p in pats)
        n_bullets = sum(1 for ln in resp.answer.splitlines() if ln.strip().startswith("•"))
        up_front += in_head
        anywhere += in_any
        bullets_total += n_bullets
        head_chars += len(head)
        mark = "OK " if in_head else ("ada" if in_any else "-- ")
        print(f"[{mark}] {row['query_id']} {resp.verdict:9s} bullets={n_bullets} :: {row['query']}")
        if args.show:
            print(f"        {head[:220]}")
    n = len(rows)
    print(
        f"\nJawaban di baris pertama: {up_front}/{n} | ada di jawaban: {anywhere}/{n} | "
        f"rata-rata bullet: {bullets_total / max(1, n):.1f} | panjang baris pertama: {head_chars // max(1, n)} karakter"
    )


if __name__ == "__main__":
    main()
