"""Convert R2E-Gym's SFT agent runs into the same tool-use rows as build_swesmith.py.

usage: python build_r2e.py <r2e-traj_dir> <out_dir> [<max_chars> <out_name>]
Source: R2E-Gym/R2EGym-SFT-Trajectories, 3,231 runs the authors selected as successful for fine-tuning.
NO LICENCE IS STATED on the dataset page: check before publishing these rows. Model output, so the rows go
only into the wider mixes. Tool names are mapped to the SWE-smith ones (file_editor -> str_replace_editor,
execute_bash -> bash, finish -> submit); `search` is kept and added to the tool list.
"""
import os
PRIVATE_NAMES = os.environ.get("PRIVATE_NAMES", "a^")  # a regular expression for names and user folders that must not reach a row; the default matches nothing
import collections, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_swesmith as S  # noqa: E402

RENAME = {"file_editor": "str_replace_editor", "execute_bash": "bash", "finish": "submit"}
SEARCH_LINE = '- search {"search_term", "path"}: search files for a term\n- submit {}'
# The rows do not name their repository. Checked by hand on 2026-12-03 from the /testbed paths: numpy, pandas, scrapy,
# Orange, pyramid, aiohttp, tornado, datalad, coverage, Pillow. None is a SWE-bench test repository.


def main(src, out_dir, max_chars=None, out_name="r2e_agent.jsonl"):
    import pyarrow.parquet as pq
    limit = int(max_chars or S.MAX_CHARS)
    why, rows, seen = collections.Counter(), [], set()
    for b in pq.ParquetFile(os.path.join(src, "train.parquet")).iter_batches(batch_size=100):
        for raw in b.column("messages").to_pylist():
            why["runs"] += 1
            msgs = []
            for m in raw:
                c = m["content"] or ""
                if m["role"] == "assistant":
                    for old, new in RENAME.items():
                        c = c.replace("<function=" + old + ">", "<function=" + new + ">")
                elif m["role"] == "user":
                    c = re.sub(r"^Execution output of \[\w+\]:\n?", "", c)
                msgs.append({"role": m["role"], "content": c})
            first = next((m["content"] for m in msgs if m["role"] == "user"), "")
            ms = S.convert(msgs)
            if ms is None:
                why["skip_bad_shape"] += 1
                continue
            n = sum(len(m["content"]) for m in ms)
            if any("<function=" in m["content"] for m in ms if m["role"] == "assistant"):
                why["skip_malformed_call"] += 1   # a call the source left unclosed
            elif n > limit:
                why["skip_too_long"] += 1
            elif re.search(PRIVATE_NAMES, json.dumps(ms), re.I):
                why["skip_owner_word"] += 1
            elif first[:400] in seen:
                why["skip_same_task"] += 1
            else:
                seen.add(first[:400])
                ms[0]["content"] = ms[0]["content"].replace("- submit {}", SEARCH_LINE, 1)
                rows.append({"messages": ms, "source": "r2e_gym"})
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"counts": dict(why), "kept": len(rows), "licence": "not stated by the source",
             "approx_tokens": sum(len(m["content"]) for r in rows for m in r["messages"]) // 4}
    with open(os.path.join(out_dir, out_name.replace(".jsonl", "_stats.json")), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
