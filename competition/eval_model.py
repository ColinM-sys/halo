"""Score one model on the tests of this entry with ONE command. Runs in Halo's image on one GPU, with no tokens
and nothing to install; it downloads only public models and data.

    python competition/eval_model.py --model google/gemma-4-26B-A4B-it                      # the stock model
    python competition/eval_model.py --model google/gemma-4-26B-A4B-it --adapter REPO/PATH   # stock + our adapter
    python competition/eval_model.py --model PATH_OR_REPO_OF_A_MERGED_MODEL

Headline (printed last as RESULT osworld_g_percent): OSWorld-G screen grounding at 1,120 tokens per image, the share of
items where the predicted click falls inside the target. The guard tests, chosen with --sets:
    humaneval, mbpp   unit tests pass (problems and tests from the public sets)
    reasoning         our short reasoning test: the final line of the reply holds the expected answer
    requests          our program requests: the reply holds a Python program that starts and runs
Programs written by the model are run in subprocesses with a time limit; run this in a container.
Decoding is greedy (the same settings as the numbers in the writeup), so --seed does not change the scores.

--adapter takes a local folder or a Hub path "owner/repo/sub/folder"; it is merged with Halo's own script first
(scripts/after_training/merge_peft_adapters.py of $HALO_ROOT, else of the checkout this file is in, else of /workspace).
The merged copy, about 50 GB, is written under --workdir (default: the system's temporary folder) and removed at the
end unless --keep-merged is given.
--data takes a local folder or a Hub dataset repo that holds eval_public.jsonl, gauntlet_answers_val.jsonl and
arena2_val.jsonl. --limit N keeps the first N items of every set (a smoke test).
"""
import argparse, ast, collections, io, json, os, re, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

CLICK = ("Task: %s\nReply with only the point to click, as JSON {\"x\": <0-1000>, \"y\": <0-1000>}, where x runs "
         "left to right and y top to bottom across the screenshot.")
TEXT_SETS = {  # name: (file, cap on new tokens, value of the row's "set" field or None)
    "humaneval": ("eval_public.jsonl", 768, "humaneval"),
    "mbpp": ("eval_public.jsonl", 768, "mbpp"),
    "reasoning": ("gauntlet_answers_val.jsonl", 256, None),
    "requests": ("arena2_val.jsonl", 1536, None),
}
RANK = ["ok", "timeout", "bad_input", "missing_package", "code_error", "syntax_error", "no_code"]


# ---------- scoring rules (the same as hf_grade.py, hf_smoke.py and tools/score_eval.py) ----------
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


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def as_json(s):
    s = s.strip()
    m = re.search(r"```(?:json)?\n(.*?)```", s, re.S)
    if m:
        s = m.group(1).strip()
    try:
        return json.loads(s)
    except ValueError:
        return None


def final_line_ok(answer, expected):
    a, e = norm(answer), norm(expected)
    if a == e:
        return True
    lines = [l.strip() for l in answer.strip().splitlines() if l.strip()]
    tail = lines[-1] if lines else ""
    after = re.split(r"(?i)answer\s*:", answer)[-1]
    cands = {norm(tail), norm(after), norm(tail.strip("*`\"' .")), norm(after.strip().strip("*`\"' ."))}
    if e in cands or e.strip("*`\"' .") in cands:
        return True
    je = as_json(expected)
    if je is not None and not isinstance(je, (int, float, str)):
        ja = as_json(answer)
        if ja is not None and ja == je:
            return True
    return False


def unit_tests_pass(answer, meta):
    bs = py_blocks(answer)
    code = max(bs, key=len) if bs else answer
    if meta["set"] == "humaneval" and ("def " + meta["entry"]) not in code:
        code = meta["prompt"] + code
    with tempfile.TemporaryDirectory() as d:
        open(d + "/main.py", "w", encoding="utf-8").write(code + "\n\n" + meta["test"])
        try:
            p = subprocess.run([sys.executable, "main.py"], cwd=d, capture_output=True, text=True, timeout=10)
            return p.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def run_once(code, stdin):
    with tempfile.TemporaryDirectory() as d:
        open(d + "/main.py", "w", encoding="utf-8").write(code)
        try:
            p = subprocess.run([sys.executable, "main.py"], cwd=d, input=stdin, capture_output=True, text=True, timeout=8)
        except subprocess.TimeoutExpired:
            return "timeout"
    if p.returncode == 0:
        return "ok"
    last = [l for l in p.stderr.strip().splitlines() if l.strip()][-1:] or [""]
    exc = last[0].split(":")[0].strip()
    if exc in ("EOFError", "KeyboardInterrupt"):
        return "ok"
    if exc in ("ModuleNotFoundError", "ImportError") or "display" in last[0].lower():
        return "missing_package"
    if exc in ("ValueError", "KeyError", "IndexError"):
        return "bad_input"
    return "code_error"


def program_runs(answer):
    """ok or timeout (still waiting for input, or a loop that serves) count as running."""
    bs = py_blocks(answer or "")
    if not bs:
        return "no_code"
    code = max(bs, key=len)
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        return "syntax_error"
    return max((run_once(code, ""), run_once(code, ("5" + chr(10)) * 20)), key=RANK.index)


# The outlines of OSWorld-G's 40 polygon targets, in image pixels as x1, y1, x2, y2, ..., copied from
# benchmark/OSWorld-G.json of github.com/xlang-ai/OSWorld-G (Apache-2.0) at commit
# bc98cc515f055bda59080cd0d7474626cbf83728. The parquet file on the Hub that this scorer reads gives each of these
# targets only as the two corners of its bounding rectangle, so the outlines are kept here, keyed by item id.
# sha256 of the source file: 8d8f210461a16702b99410658b605708f963b70aa5fc03fca897b4bafd9e3962
POLYGONS = {
    "2ENZHM7E2X-0": [1197.26, 350.44, 1192.98, 357.56, 1192.98, 363.26, 1197.3, 369, 1208.7, 369, 1212.94, 363.26,
        1212.94, 356.14, 1207.2, 350.4],
    "3x9KMOC3hE-0": [966.37, 118.98, 967.27, 114.48, 969.07, 111.68, 972.37, 109.08, 976.17, 107.88, 981.37, 108.18,
        985.37, 110.48, 988.37, 112.88, 990.17, 116.68, 990.67, 121.48, 989.57, 125.18, 986.97, 128.28, 983.57,
        130.98, 979.97, 132.18, 975.17, 131.98, 970.57, 130.28, 967.97, 127.88, 966.57, 124.78, 966.07, 121.68],
    "4EDJ4LB61U-0": [937.2, 37.4, 945, 39, 949.5, 43.5, 950.9, 50.2, 949.2, 57.3, 944.36, 60.67, 938.06, 62.27, 931,
        60.7, 926.36, 57.87, 923.5, 50.7, 925.2, 42.9, 930.5, 38.9],
    "4EDJ4LB61U-3": [857.2, 39.7, 864.5, 41.1, 868.6, 45.5, 870.2, 51.7, 868.6, 58.2, 863.7, 63, 856.4, 64.4, 849.3,
        62.6, 844.7, 58.4, 843.63, 52.33, 845, 45.7, 849.5, 41.5],
    "624cPrSpKe-0": [410.4, 377.29, 411.34, 374.06, 413.93, 371.57, 416.64, 370.22, 419.65, 370.43, 422.98, 372.19,
        424.85, 375.31, 425.37, 378.32, 425.16, 381.13, 422.56, 383.94, 418.09, 385.6, 414.25, 385.18, 411.75,
        383.31, 410.4, 380.71],
    "8W1YGC8ZFK-2": [591.47, 558.54, 587.19, 564.24, 587.19, 572.8, 591.47, 579.92, 601.4, 579.9, 607.1, 574.2,
        607.15, 565.67, 600.02, 558.54],
    "AQZO503SQJ-0": [1348.35, 267.76, 1339.8, 274.89, 1341.22, 287.72, 1349.78, 296.27, 1379.7, 296.3, 1389.69,
        284.87, 1389.69, 274.89, 1379.71, 267.76],
    "AQZO503SQJ-2": [1346.93, 473.02, 1338.37, 480.15, 1338.37, 491.55, 1349.78, 500.1, 1382.56, 500.1, 1392.54,
        492.98, 1391.11, 481.57, 1379.71, 473.02],
    "Cf4yF5Buvk-1": [528.55, 595.3, 530.5, 592.21, 534.28, 588.78, 584.43, 588.66, 588.32, 591.98, 590.15, 595.42,
        590.61, 620.03, 587.98, 624.39, 584.2, 627.48, 535.31, 627.71, 531.3, 624.84, 528.44, 621.18],
    "F2qP3vDPSp-1": [1172, 236.3, 1170.52, 241.06, 1164.62, 240.96, 1168.9, 245, 1168.3, 248.7, 1172.1, 246, 1175.92,
        249.16, 1175.52, 244.06, 1179.1, 240.8, 1174.2, 240.8],
    "GDZVK92HHZ-0": [735.43, 501.53, 724.03, 514.36, 724.03, 531.46, 736.86, 545.71, 758.24, 545.71, 771.07, 531.46,
        771.07, 514.36, 756.81, 500.1],
    "IZ1KbKvlLg-1": [619.52, 84.18, 619.52, 115.88, 648.22, 115.78, 652.62, 111.78, 652.72, 88.48, 649.12, 84.38],
    "J7nmwdoXTR-1": [152.94, 86.93, 155.13, 82.83, 159.24, 80.13, 164.04, 78.63, 168.94, 79.63, 172.63, 82.33,
        175.54, 86.33, 176.24, 91.23, 174.74, 96.23, 171.54, 99.73, 166.33, 101.53, 159.13, 100.83, 154.24, 97.23,
        152.24, 92.23],
    "JAjmL17PpY-0": [653.29, 179.13, 657.49, 178.43, 660.19, 174.23, 662.59, 178.33, 666.39, 178.13, 663.39, 182.63,
        664.49, 187.33, 659.79, 185.03, 655.79, 187.73, 656.69, 182.33],
    "LdCkFpQ8JY-1": [961.99, 552.14, 957.93, 553.5, 955.22, 557.56, 955.22, 572.44, 957.93, 576.5, 961.99, 579.21,
        1021.52, 579.21, 1024.23, 576.5, 1025.58, 571.09, 1025.58, 557.56, 1022.88, 553.5, 1018.82, 550.79],
    "MSC2izlXwX-0": [496.98, 583.67, 496.36, 629.49, 498.22, 635.06, 503.17, 639.39, 1085.82, 639.39, 1093.25, 636.3,
        1096.34, 631.96, 1095.72, 584.29],
    "MSC2izlXwX-2": [497.7, 529.4, 496.98, 479.65, 500.08, 474.69, 504.41, 474.07, 1089.53, 473.45, 1093.87, 477.17,
        1095.1, 480.88, 1095.1, 529.18],
    "OOSqUm0DKi-0": [518.4, 163.7, 523.3, 158.5, 535.2, 158.8, 535.2, 169.3, 524.2, 169.4],
    "P0yzR5MgBS-0": [549.28, 434.11, 554, 440.8, 561.6, 442.7, 571.1, 441.7, 579.7, 438.9, 581.59, 431.26, 571.13,
        432.21, 560.68, 432.21],
    "SlpCYPr3qW-0": [327.64, 485.9, 317.4, 487.78, 309.53, 491.25, 301.03, 497.71, 294.57, 505.89, 290.63, 515.18,
        288.9, 525.89, 289.84, 538.18, 295.99, 550.14, 305.28, 560.38, 316.93, 566.84, 330, 568.72, 341.49, 567.62,
        352.2, 562.58, 360.71, 555.18, 367.95, 543.53, 371.89, 528.57, 368.74, 511.09, 359.45, 498.18, 345.75,
        488.73, 337.4, 486.68],
    "SlpCYPr3qW-1": [363.4, 294.4, 358.7, 296.6, 356, 300.5, 356, 306.2, 358.33, 309.58, 362.7, 312.09, 368.7, 310.9,
        372.11, 307.17, 372.9, 302.2, 370.8, 297.4, 367.73, 295.03],
    "TmPFYxFR9u-0": [905.49, 200.43, 937.69, 200.43, 940.39, 203.93, 940.29, 229.93, 935.49, 233.63, 905.39, 233.43,
        905.39, 233.43],
    "U0ppjHyHfi-0": [1157.04, 869.88, 1157.76, 862.57, 1162.39, 855.25, 1169.53, 849.72, 1175.95, 847.23, 1245.7,
        847.58, 1253.37, 851.15, 1259.43, 856.86, 1262.47, 861.68, 1264.07, 868.45, 1263.54, 876.3, 1261.04, 882.01,
        1256.76, 887.18, 1252.3, 890.75, 1244.81, 893.61, 1174.35, 893.96, 1167.39, 890.75, 1162.39, 885.94, 1158.47,
        881.12, 1157.22, 875.59],
    "U0ppjHyHfi-1": [1279.2, 797.1, 1258.8, 796.8, 1249.3, 791.8, 1245.9, 784.1, 1245.59, 694.93, 1250.89, 687.25,
        1257.5, 683.28, 1280.53, 683.81],
    "U4oYsSxsMu-0": [728.23, 170.42, 836.72, 170.42, 839.45, 171.91, 841.44, 174.4, 841.69, 198.79, 840.45, 201.77,
        838.46, 203.51, 728.23, 203.26, 726.48, 201.77, 725.24, 198.79, 725.49, 174.4, 726.23, 171.66],
    "UWWK2JG13A-3": [638.45, 75.02, 631.61, 80.15, 631.61, 92.13, 640.2, 99, 648.7, 97.3, 655.55, 92.13, 655.55,
        80.15, 650.4, 73.3],
    "XBQyRfME3f-1": [1139.24, 143.52, 1129.77, 151.64, 1127.06, 161.11, 1128.41, 167.87, 1135.18, 173.29, 1141.95,
        178.7, 1213.66, 178.7, 1224.48, 171.93, 1225.84, 163.81, 1224.48, 155.7, 1220.42, 147.58, 1210.95, 143.52],
    "bC5RG16JsK-0": [1196.8, 287.7, 1203.4, 281.1, 1212, 278.5, 1221.38, 280.48, 1227.78, 287.68, 1229, 295.1,
        1226.98, 303.88, 1219.98, 309.87, 1211, 310.9, 1202.2, 307.9, 1197.6, 302.1, 1195.4, 295.7],
    "bC5RG16JsK-1": [933.76, 292.04, 935.55, 287.56, 939.35, 284.33, 944.16, 282.2, 950.97, 282.1, 957.46, 284.44,
        961.26, 289.81, 962.48, 296.62, 961.14, 301.99, 956.34, 307.24, 949.3, 309.36, 941.92, 307.91, 935.55,
        304.56, 932.98, 299.75, 932.98, 295.27, 932.98, 295.27],
    "czdcH3bfyC-0": [485.45, 568.06, 631.46, 567.17, 633.85, 568.96, 635.64, 572.24, 635.64, 597.32, 634.15, 600.31,
        631.46, 601.8, 485.74, 602.4, 483.06, 601.21, 481.26, 597.32, 481.26, 574.03, 483.06, 569.55],
    "czdcH3bfyC-1": [485.76, 366.92, 631.78, 366.03, 634.17, 367.82, 635.96, 371.1, 635.96, 396.18, 634.47, 399.17,
        631.78, 400.66, 486.06, 401.26, 483.38, 400.07, 481.58, 396.18, 481.58, 372.89, 483.38, 368.42],
    "hBrUZN5ZUo-0": [549.47, 473.17, 550.24, 464.45, 553.58, 458.55, 558.97, 453.16, 568.47, 448.28, 780.2, 447.77,
        792.52, 453.16, 797.14, 459.32, 802.01, 469.84, 801.24, 478.56, 796.11, 488.83, 789.18, 494.22, 781.48,
        496.79, 570.52, 497.81, 557.69, 492.17, 551.01, 482.41],
    "i6SZmhHk3w-0": [926.74, 641.42, 1056.92, 641.42, 1063.3, 644.8, 1068.67, 649.58, 1072.05, 655.95, 1072.85,
        662.72, 1070.86, 669.09, 1067.48, 673.66, 1063.1, 677.45, 1056.33, 680.43, 927.13, 681.03, 919.37, 677.45,
        913.6, 671.28, 910.61, 664.71, 910.21, 657.74, 914.19, 649.78, 919.77, 644.4],
    "mMBNkv9deo-0": [510.73, 241.99, 604.61, 242.35, 611.41, 245.57, 617.1, 252.7, 617.2, 261.4, 613.2, 268.5,
        603.89, 272.45, 510.37, 272.45, 504.28, 269.22, 498.54, 262.77, 498.19, 253.45, 502.84, 245.21],
    "nqrmff6e0l-0": [1200.4, 503.8, 1203.2, 500.7, 1209, 498.8, 1215.2, 500.7, 1218.1, 504.2, 1219.1, 508.3, 1218.3,
        512.4, 1215.8, 516.5, 1209.3, 518.4, 1202.9, 516.4, 1199.9, 512.6, 1198.9, 508],
    "ohiYxEdwYz-1": [1817, 801.6, 1817.71, 737.13, 1887.94, 737.13, 1887.6, 800.2, 1910.2, 800.9, 1909.8, 824.2,
        1794.8, 824.6, 1794.42, 803.06, 1794.8, 801.3],
    "rf4N7456AI-0": [1095.09, 561.56, 1099.39, 555.78, 1102.79, 553.12, 1159.79, 552.67, 1163.2, 556.08, 1166.46,
        561.41, 1166.75, 616.78, 1164.09, 620.63, 1160.39, 624.18, 1105.01, 625.07, 1099.39, 622.7, 1095.09,
        617.23],
    "s8szzBS40r-0": [986.34, 445.14, 989.07, 439.5, 995.39, 435.4, 1000.69, 432.84, 1011.28, 433.35, 1063.38, 433.18,
        1072.94, 440.53, 1075.85, 448.56, 1075.51, 458.29, 1071.92, 465.13, 1065.43, 469.91, 1060.64, 471.62, 999.84,
        471.79, 990.95, 467.52, 987.2, 462.22, 984.8, 456.24],
    "wFt6OJ7KZU-0": [194.37, 164, 673.5, 163.5, 674.6, 200.3, 665.21, 209.66, 204.27, 209.66, 193.82, 200.86],
    "zU0WHpKAjl-1": [1140.1, 82.7, 1137.1, 83.5, 1135.4, 86.8, 1135.9, 90.4, 1138.3, 93.5, 1140, 96.9, 1142.4, 92.9,
        1144.7, 89.8, 1144.6, 85.6, 1142.7, 83.3],
}


def in_polygon(x, y, c):
    pts = list(zip(c[0::2], c[1::2]))
    hit, j = False, len(pts) - 1
    for i in range(len(pts)):
        (xi, yi), (xj, yj) = pts[i], pts[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi:
            hit = not hit
        j = i
    return hit


def inside(x, y, kind, c, item_id=None):
    """Is the pixel (x, y) on the target? A box is x, y, width, height. A polygon item of the benchmark is tested
    against the benchmark's outline; any other polygon given as four numbers is a rectangle by two corners."""
    if kind == "bbox":
        return c[0] <= x <= c[0] + c[2] and c[1] <= y <= c[1] + c[3]
    if item_id in POLYGONS:
        return in_polygon(x, y, POLYGONS[item_id])
    if len(c) == 4:
        return min(c[0], c[2]) <= x <= max(c[0], c[2]) and min(c[1], c[3]) <= y <= max(c[1], c[3])
    return in_polygon(x, y, c)


def click_ok(reply, r, w, h):
    """True when the first two numbers of the reply, read on a 0-1000 scale of a w x h image, hit the target of row r."""
    nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", reply or "")[:2]]
    c = [float(v) for v in r["box_coordinates"]]
    return len(nums) == 2 and inside(nums[0] / 1000 * w, nums[1] / 1000 * h, str(r["box_type"]), c, r.get("id"))


# ---------- data ----------
def fetch(source, name):
    if os.path.isdir(source):
        return os.path.join(source, name)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(source, name, repo_type="dataset")


def jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def osworld_items(source):
    """Rows of OSWorld-G with a box or polygon target. source: a parquet file, or a Hub dataset repo."""
    import pyarrow.parquet as pq
    if os.path.isfile(source):
        files = [source]
    else:
        from huggingface_hub import HfApi, hf_hub_download
        names = sorted(f for f in HfApi().list_repo_files(source, repo_type="dataset") if f.endswith(".parquet"))
        files = [hf_hub_download(source, f, repo_type="dataset") for f in names]
    rows = []
    for f in files:
        rows += pq.read_table(f).to_pylist()
    return [r for r in rows if str(r["box_type"]) in ("bbox", "polygon")]


# ---------- model ----------
MERGE_SCRIPT = os.path.join("scripts", "after_training", "merge_peft_adapters.py")


def halo_root():
    """The Halo checkout whose merge script is used: $HALO_ROOT, else the checkout this file is in, else /workspace."""
    named = os.environ.get("HALO_ROOT")
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for root in ([named] if named else [here, "/workspace"]):
        if os.path.isfile(os.path.join(root, MERGE_SCRIPT)):
            return root
    raise SystemExit("--adapter needs Halo's %s, which is not in %s. Run this file from a Halo checkout, or set "
                     "HALO_ROOT to one." % (MERGE_SCRIPT.replace(os.sep, "/"),
                                            "HALO_ROOT (%s)" % named if named else "%s or /workspace" % here))


def merged_from_adapter(model, adapter, workdir):
    """Merge a Halo adapter into the base model with Halo's script; returns the merged folder."""
    root = halo_root()  # looked for first: a missing script should not cost a 50 GB download
    if os.path.isdir(adapter):
        src = adapter
    else:
        from huggingface_hub import snapshot_download
        parts = adapter.strip("/").split("/")
        repo, sub = "/".join(parts[:2]), "/".join(parts[2:])
        got = snapshot_download(repo, allow_patterns=[sub + "/*"] if sub else None)
        src = os.path.join(got, sub) if sub else got
    local = os.path.join(workdir, "adapter")
    shutil.copytree(src, local)
    if not os.path.isdir(model):
        from huggingface_hub import snapshot_download
        model = snapshot_download(model)
    cfg_path = os.path.join(local, "adapter_config.json")
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    cfg["base_model_name_or_path"] = model  # the training job recorded a path of its own machine
    json.dump(cfg, open(cfg_path, "w", encoding="utf-8"), indent=2)
    out = os.path.join(workdir, "merged")
    env = dict(os.environ)  # the merge script is run the way our cloud jobs ran it: inside the checkout, which is importable
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.run([sys.executable, os.path.join(root, MERGE_SCRIPT), "--adapter_dir", local, "--output_dir", out],
                   check=True, cwd=root, env=env)
    return out


def load(model):
    import torch, transformers
    tok = transformers.AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = "<pad>"
    last = None
    for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
        try:
            mdl = getattr(transformers, cls).from_pretrained(model, dtype=torch.bfloat16, device_map="cuda")
            break
        except Exception as e:  # the next loader class may fit
            last = e
    else:
        raise last
    mdl.eval()
    return tok, mdl


def answer_all(tok, mdl, prompts, cap, batch):
    """Greedy answers, shortest prompts first, the batch halved on an out-of-memory error."""
    import torch
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outs = [""] * len(texts)

    def run(idx):
        try:
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                gen = mdl.generate(**enc, max_new_tokens=cap, do_sample=False)
        except RuntimeError:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            if len(idx) > 1:
                run(idx[:len(idx) // 2])
                run(idx[len(idx) // 2:])
            return
        for j, i in enumerate(idx):
            outs[i] = tok.decode(gen[j][enc["input_ids"].shape[1]:], skip_special_tokens=True)

    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        step = batch if b < 0.8 * len(order) else max(1, batch // 4)
        for c in range(0, len(idx), step):
            run(idx[c:c + step])
    return outs


def processor(model, fallback, tokens):
    """The processor of the scored model, with the image detail set. A merged folder may hold no processor files; the
    base model's processor is used then, as in our cloud jobs."""
    import transformers
    try:
        proc = transformers.AutoProcessor.from_pretrained(model)
    except Exception as e:
        if not fallback or fallback == model:
            raise
        print("no processor in %s (%s); using the one of %s" % (model, repr(e)[:160], fallback), flush=True)
        proc = transformers.AutoProcessor.from_pretrained(fallback)
    for obj in (proc, getattr(proc, "image_processor", None)):
        for name in ("max_soft_tokens", "image_seq_length"):
            if obj is not None and hasattr(obj, name):
                setattr(obj, name, tokens)
    return proc


def ground(model, mdl, items, tokens, fallback=""):
    import torch
    from PIL import Image
    proc = processor(model, fallback, tokens)
    hits, replies = 0, []
    for n, r in enumerate(items):
        img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        w, h = img.size
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": CLICK % r["instruction"]}]}]
        enc = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
        if n == 0:  # shows that the image-detail setting took effect: the prompt must hold about that many tokens
            print("osworld_g first prompt: %d tokens (image detail set to %d)" % (enc["input_ids"].shape[1], tokens), flush=True)
        with torch.no_grad():
            gen = mdl.generate(**enc, max_new_tokens=48, do_sample=False)
        reply = proc.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        ok = click_ok(reply, r, w, h)
        hits += bool(ok)
        replies.append({"id": r.get("id"), "reply": reply, "ok": bool(ok)})
        if (n + 1) % 50 == 0:  # a full run is silent for many minutes otherwise
            print("osworld_g: %d of %d answered, %d right" % (n + 1, len(items), hits), flush=True)
    return hits, replies


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--sets", default="osworld,humaneval,mbpp,reasoning,requests")
    ap.add_argument("--data", default=os.environ.get("EVAL_DATA", "data"))
    ap.add_argument("--osworld", default="MMInstruction/OSWorld-G")
    ap.add_argument("--image-tokens", type=int, default=1120)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="eval_result.json")
    ap.add_argument("--workdir", default="", help="where the merged copy of --adapter is written (about 50 GB)")
    ap.add_argument("--keep-merged", action="store_true", help="do not remove the merged copy at the end")
    a = ap.parse_args()
    sets = [s for s in a.sets.split(",") if s]
    unknown = [s for s in sets if s != "osworld" and s not in TEXT_SETS]
    if unknown:
        ap.error("unknown sets: %s" % unknown)
    import torch
    torch.manual_seed(a.seed)
    t0 = time.time()
    work = ""
    if a.adapter:
        if a.workdir:
            os.makedirs(a.workdir, exist_ok=True)
        work = tempfile.mkdtemp(prefix="eval_model_", dir=a.workdir or None)
    try:
        score(a, sets, merged_from_adapter(a.model, a.adapter, work) if a.adapter else a.model, t0)
    finally:
        if work and not a.keep_merged:
            shutil.rmtree(work, ignore_errors=True)


def score(a, sets, model, t0):
    tok, mdl = load(model)
    res = {"model": a.model, "adapter": a.adapter, "seed": a.seed, "image_tokens": a.image_tokens, "limit": a.limit, "scores": {}}
    saved = {}
    if "osworld" in sets:
        items = osworld_items(a.osworld)
        print("osworld_g items with a box or polygon target:", len(items), flush=True)
        items = items[:a.limit] if a.limit else items
        hits, saved["osworld"] = ground(model, mdl, items, a.image_tokens, a.model)
        res["scores"]["osworld_g"] = {"correct": hits, "items": len(items), "percent": round(100 * hits / max(1, len(items)), 1)}
        print("osworld_g", res["scores"]["osworld_g"], "%.0f s" % (time.time() - t0), flush=True)
    cache = {}
    for name in [s for s in sets if s in TEXT_SETS]:
        fname, cap, only = TEXT_SETS[name]
        if fname not in cache:
            cache[fname] = jsonl(fetch(a.data, fname))
        rows = [r for r in cache[fname] if only is None or r.get("set") == only]
        rows = rows[:a.limit] if a.limit else rows
        answers = answer_all(tok, mdl, [r["messages"][0]["content"] for r in rows], cap, a.batch)
        if name in ("humaneval", "mbpp"):
            with ThreadPoolExecutor(8) as ex:
                marks = list(ex.map(lambda p: unit_tests_pass(p[0], p[1]), [(x, {k: v for k, v in r.items() if k != "messages"}) for x, r in zip(answers, rows)]))
            good = sum(marks)
        elif name == "reasoning":
            marks = [final_line_ok(x, r["messages"][1]["content"]) for x, r in zip(answers, rows)]
            good = sum(marks)
        else:
            with ThreadPoolExecutor(8) as ex:
                marks = list(ex.map(program_runs, answers))
            good = sum(m in ("ok", "timeout") for m in marks)
            res["scores"][name + "_detail"] = dict(collections.Counter(marks))
        res["scores"][name] = {"correct": good, "items": len(rows), "percent": round(100 * good / max(1, len(rows)), 1)}
        saved[name] = [{"answer": x, "mark": m} for x, m in zip(answers, marks)]
        print(name, res["scores"][name], "%.0f s" % (time.time() - t0), flush=True)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2)
    json.dump(saved, open(os.path.splitext(a.out)[0] + "_replies.json", "w", encoding="utf-8"))
    print(json.dumps(res["scores"]))
    if "osworld_g" in res["scores"]:
        print("RESULT osworld_g_percent %.1f" % res["scores"]["osworld_g"]["percent"])


if __name__ == "__main__":
    main()
