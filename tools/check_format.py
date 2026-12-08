"""Check every row of the training files for the shape Halo's SFT loader reads (conversation_field: messages).

usage: python -I check_format.py <file.jsonl> [...]
Exits non-zero if any row fails. Checks: one JSON object per line; only the key "messages"; a list of
{"role","content"} with string values; roles strictly user, assistant, user, ... starting with user and ending with
assistant; no empty content; no control characters; no model special tokens typed inside the text; no owner name.
"""
import os
PRIVATE_NAMES = os.environ.get("PRIVATE_NAMES", "a^")  # a regular expression for names and user folders that must not reach a row; the default matches nothing
import collections, json, re, sys

SPECIAL = re.compile(r"<\|turn>|<turn\|>|<start_of_turn>|<end_of_turn>|<bos>|<eos>|<pad>|<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>")
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
OWNER = re.compile(PRIVATE_NAMES, re.I)


def check(path):
    bad = collections.Counter()
    n = 0
    examples = {}
    with open(path, encoding="utf-8", newline="") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                bad["blank_line"] += 1
                continue
            n += 1
            why = None
            try:
                r = json.loads(line)
            except ValueError:
                why = "not_json"
            else:
                ms = r.get("messages") if isinstance(r, dict) else None
                if not isinstance(r, dict) or list(r) != ["messages"]:
                    why = "keys_not_just_messages"
                elif not isinstance(ms, list) or len(ms) < 2:
                    why = "messages_not_a_list_of_2plus"
                elif any(not isinstance(m, dict) or sorted(m) != ["content", "role"] for m in ms):
                    why = "message_keys"
                elif any(not isinstance(m["content"], str) for m in ms):
                    why = "content_not_string"
                elif [m["role"] for m in ms] != (["user", "assistant"] * len(ms))[:len(ms)] or len(ms) % 2:
                    why = "role_order"
                elif any(not m["content"].strip() for m in ms):
                    why = "empty_content"
                elif any(CTRL.search(m["content"]) for m in ms):
                    why = "control_char"
                elif any(SPECIAL.search(m["content"]) for m in ms):
                    why = "special_token_in_text"
                elif any(OWNER.search(m["content"]) for m in ms):
                    why = "owner_name"
            if why:
                bad[why] += 1
                examples.setdefault(why, i)
    return n, dict(bad), examples


if __name__ == "__main__":
    fail = False
    for p in sys.argv[1:]:
        n, bad, ex = check(p)
        print(p, "rows", n, "problems", bad or "none", ("first at line %s" % ex) if ex else "")
        fail = fail or bool(bad)
    sys.exit(1 if fail else 0)
