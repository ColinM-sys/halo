"""Count real Gemma tokens per row, to replace the chars/4 estimates and to see what max_length drops.

usage: python -I count_tokens.py <tokenizer.json> <file.jsonl> [<file.jsonl> ...]
tokenizer.json is the one from google/gemma-4-26B-A4B-it. Each message is counted on its own and 4 tokens are
added per message for the chat template's turn markers, so the totals are a slight under-count of what Halo
sees, not an over-count. Writes data/token_stats.json next to the first file.
"""
import json, os, sys
from tokenizers import Tokenizer

LIMITS = (8192, 16384)
PER_MESSAGE = 4


def main(tok_path, *files):
    tok = Tokenizer.from_file(tok_path)
    out = {}
    for f in files:
        rows = [json.loads(l)["messages"] for l in open(f, encoding="utf-8") if l.strip()]
        flat = [m["content"] for r in rows for m in r]
        lens = iter(len(e.ids) for e in tok.encode_batch_fast(flat, add_special_tokens=False))
        per_row = [sum(next(lens) + PER_MESSAGE for _ in r) for r in rows]
        chars = sum(len(c) for c in flat)
        s = sorted(per_row)
        out[os.path.basename(f)] = {
            "rows": len(rows), "tokens": sum(per_row), "chars_per_token": round(chars / max(1, sum(per_row)), 2),
            "median_row": s[len(s) // 2], "p95_row": s[int(len(s) * 0.95)], "max_row": s[-1],
            **{"rows_over_%d" % n: sum(x > n for x in per_row) for n in LIMITS},
            **{"tokens_kept_at_%d" % n: sum(x for x in per_row if x <= n) for n in LIMITS}}
        print(os.path.basename(f), json.dumps(out[os.path.basename(f)]), flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(files[0])), "token_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
