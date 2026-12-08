"""Does a one-shot program do its job, not merely start? Used by modal_eval.py::behave (runs in the container).

For four of the arena test's program types there is a checkable behaviour:
  bmi calculator        fed 70 kg and 1.75 m (or 175 cm) in several input layouts, it prints 22.8x / 22.9
  multiplication quiz   we read each "A x B" it asks, type the product, and it says we were right
  dice roller           it prints a roll result (a number on a line about the roll, or a die face)
  random quote picker   it prints a quotation (a line of five or more words in quotes or with an author dash)
Each check is a LOWER bound: a correct program with an input layout we did not try counts as unconfirmed.
The same checks run on every model, so the comparison is fair even though the absolute numbers are low.
"""
import os, re, subprocess, sys, tempfile, threading, time


def kind(question):
    q = question.lower()
    for k in ("bmi calculator", "multiplication quiz", "dice roller", "quote picker", "budget planner"):
        if k in q:
            return k
    return "other"


def run_fixed(code, stdin, timeout=6):
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "main.py"), "w", encoding="utf-8").write(code)
        try:
            p = subprocess.run([sys.executable, "-u", "main.py"], cwd=d, input=stdin, capture_output=True, text=True, timeout=timeout)
            return p.stdout or ""
        except subprocess.TimeoutExpired as e:
            out = e.stdout or ""
            return out.decode("utf-8", "replace") if isinstance(out, bytes) else out
        except Exception:
            return ""


def run_quiz(code, rounds=8, total=14):
    """Answer the questions the program asks. Returns everything it printed."""
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "main.py"), "w", encoding="utf-8").write(code)
        p = subprocess.Popen([sys.executable, "-u", "main.py"], cwd=d, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True, bufsize=0)
        buf, lock = [], threading.Lock()

        def reader():
            while True:
                ch = p.stdout.read(1)
                if not ch:
                    break
                with lock:
                    buf.append(ch)

        threading.Thread(target=reader, daemon=True).start()
        seen, t0, sent, setup = 0, time.time(), 0, 0
        pat = re.compile(r"(\d+)\s*(?:x|X|\*|×|times|multiplied by)\s*(\d+)")
        while time.time() - t0 < total and p.poll() is None and sent < rounds:
            time.sleep(0.35)
            with lock:
                text = "".join(buf)
            if len(text) == seen and sent + setup > 0 and time.time() - t0 < 1.0:
                continue
            new = text[seen:]
            ms = pat.findall(new)
            try:
                if ms:
                    a, b = ms[-1]
                    p.stdin.write(str(int(a) * int(b)) + "\n"); p.stdin.flush(); sent += 1
                    seen = len(text)
                elif len(text) == seen or new.strip():
                    if setup > 6:
                        break
                    p.stdin.write(("5", "3", "1", "y", "5", "", "2")[setup % 7] + "\n"); p.stdin.flush(); setup += 1
                    seen = len(text)
            except Exception:
                break
        try:
            p.stdin.close()
        except Exception:
            pass
        time.sleep(0.4)
        try:
            p.kill()
        except Exception:
            pass
        with lock:
            return "".join(buf), sent


BMI_IN = ["70\n1.75\n", "70\n175\n", "1.75\n70\n", "175\n70\n", "1\n70\n1.75\n", "1\n70\n175\n", "metric\n70\n1.75\n", "metric\n70\n175\n",
          "m\n70\n1.75\n", "kg\n70\nm\n1.75\n", "70 1.75\n", "1\n1.75\n70\n", "2\n70\n1.75\n", "70\nkg\n1.75\nm\n", "70\nkg\n175\ncm\n"]
TAIL = "n\nq\nexit\nquit\n0\n"
DICE_IN = ["", "\n\n\n", "1\n", "6\n", "1\n6\n", "2\n6\n", "6\n1\n", "r\n", "roll\n", "y\n", "1d6\n", "2d6\n", "d6\n", "roll 1d6\n", "1\n1\n"]
QUOTE_IN = ["", "\n", "1\n", "y\n", "\n\n\n", "r\n", "n\n"]


def check(question, code):
    """-> (kind, verdict) with verdict in confirmed / unconfirmed / not_checked."""
    k = kind(question)
    if k == "bmi calculator":
        for s in BMI_IN:
            if re.search(r"22\.(8[0-9]*|9)\b", run_fixed(code, s + TAIL)):
                return k, "confirmed"
        return k, "unconfirmed"
    if k == "multiplication quiz":
        out, sent = run_quiz(code)
        low = out.lower()
        good = len(re.findall(r"(?<!in)correct(?! answer| one)|\bright\b|well done|nice|great|good job|✓|✅|\bscore[^\n]*[1-9]", low))
        bad = len(re.findall(r"incorrect|wrong|✗|❌|not quite|try again", low))
        return k, "confirmed" if sent >= 2 and good >= 2 and bad <= good // 2 else "unconfirmed"
    if k == "dice roller":
        for s in DICE_IN:
            out = run_fixed(code, s + TAIL)
            if re.search(r"[⚀-⚅]", out) or re.search(r"(?i)(roll|result|got|landed|dice|die|total)[^\n]{0,40}?[:=\s\[]\s*([1-9]\d?)\b", out):
                return k, "confirmed"
        return k, "unconfirmed"
    if k == "quote picker":
        for s in QUOTE_IN:
            out = run_fixed(code, s + TAIL)
            for line in out.splitlines():
                if len(line.split()) >= 5 and (re.search(r"[\"“”'].{15,}[\"“”']", line) or re.search(r"\s[-–—~]\s*[A-Z][a-z]+", line)):
                    return k, "confirmed"
        return k, "unconfirmed"
    return k, "not_checked"
