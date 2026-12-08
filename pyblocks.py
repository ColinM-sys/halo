"""Pull the Python code blocks out of a reply.

12-04: the old one-line regex paired a CLOSING fence with the next opening fence whenever a reply also held an
html or bash block, so it captured prose and called it broken Python (it cost untouched Gemma about 77 arena
replies). This walks the fences in order instead. A block counts when its fence is labelled python/py, or has no
label (models often leave it off); html, bash, json and other labelled blocks are skipped."""


def py_blocks(text):
    out, cur, lang = [], None, ""
    for line in (text or "").split(chr(10)):
        s = line.strip()
        if s.startswith("```"):
            if cur is None:
                cur, lang = [], s[3:].strip().lower()
            else:
                if lang in ("python", "py", "python3", ""):
                    out.append(chr(10).join(cur) + chr(10))
                cur = None
        elif cur is not None:
            cur.append(line)
    return out
