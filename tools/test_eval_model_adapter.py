"""Checks the adapter path of competition/eval_model.py with no GPU, no model weights and no Halo checkout.

    python -I tools/test_eval_model_adapter.py [--scorer competition/eval_model.py]

A stand-in for Halo's scripts/after_training/merge_peft_adapters.py records how it was called; the Hub download, the
model and the processor are replaced by recorders. Covered:
  1. a local adapter folder with a local model folder: what the merge script is given, and that the source is not edited
  2. a Hub path "owner/repo/sub/folder": which repo and which files are asked for, and which folder is used
  3. a model named by its Hub id
  4. where Halo's checkout is looked for: $HALO_ROOT, else the checkout that holds the scorer
  5. a missing merge script: a plain message before anything is downloaded or written
  6. the processor: taken from the merged folder, or from the base model when the merged folder holds none
  7. main() with the model replaced: the adapter branch is taken, results are written, the merged copy is removed
Exit code 1 when a check fails.
"""
import argparse, contextlib, importlib.util, io, json, os, shutil, sys, tempfile, types

STANDIN = r'''
import argparse, json, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("--adapter_dir", required=True)
ap.add_argument("--output_dir", required=True)
a = ap.parse_args()
cfg = json.load(open(os.path.join(a.adapter_dir, "adapter_config.json"), encoding="utf-8"))
try:
    import halo_marker
    marker = halo_marker.NAME
except ImportError:
    marker = None
os.makedirs(a.output_dir)
json.dump({"argv": sys.argv[1:], "cwd": os.getcwd(), "config": cfg, "files": sorted(os.listdir(a.adapter_dir)),
           "weights": open(os.path.join(a.adapter_dir, "adapter_model.safetensors"), encoding="ascii").read(),
           "marker": marker}, open(os.path.join(a.output_dir, "call.json"), "w", encoding="utf-8"))
'''
FAILS, RAN = [], [0]


def check(name, cond, detail=""):
    RAN[0] += 1
    print(("ok    " if cond else "FAIL  ") + name + ("" if cond else "   <- " + str(detail)[:300]))
    if not cond:
        FAILS.append(name)


def attempt(name, fn):
    """Runs one case; an error inside it is a failed check, not the end of the test."""
    try:
        fn()
    except BaseException as e:  # SystemExit included
        check(name + ": ran to its end", False, "%s: %s" % (type(e).__name__, e))


def same(a, b):
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def checkout(root, name, with_script=True):
    os.makedirs(os.path.join(root, "scripts", "after_training"))
    open(os.path.join(root, "halo_marker.py"), "w", encoding="utf-8").write("NAME = %r\n" % name)
    if with_script:
        open(os.path.join(root, "scripts", "after_training", "merge_peft_adapters.py"), "w", encoding="utf-8").write(STANDIN)
    return root


def adapter(folder, tag):
    os.makedirs(folder)
    json.dump({"base_model_name_or_path": "/job/model", "r": 64, "tag": tag},
              open(os.path.join(folder, "adapter_config.json"), "w", encoding="utf-8"))
    open(os.path.join(folder, "adapter_model.safetensors"), "w", encoding="ascii").write("weights of " + tag)
    return folder


def load_scorer(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def called(out):
    return json.load(open(os.path.join(out, "call.json"), encoding="utf-8"))


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", default=os.path.join(here, "competition", "eval_model.py"))
    scorer = os.path.abspath(ap.parse_args().scorer)
    tmp = tempfile.mkdtemp(prefix="test_eval_model_")
    start_dir = os.getcwd()
    os.chdir(checkout(os.path.join(tmp, "empty_place"), "none", with_script=False))  # so that no Hub id is a local folder
    calls, answers = [], {}

    def snapshot_download(repo, allow_patterns=None, **kw):
        calls.append((repo, allow_patterns))
        return answers[repo]

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download
    sys.modules["huggingface_hub"] = hub
    mod = load_scorer(scorer, "scorer_under_test")
    halo1 = checkout(os.path.join(tmp, "halo1"), "halo1")
    model_dir = os.path.join(tmp, "stock_model")
    os.makedirs(model_dir)
    src = adapter(os.path.join(tmp, "given", "adapter"), "local")
    repo_root = os.path.join(tmp, "hub_repo")
    adapter(os.path.join(repo_root, "mix4-half", "checkpoint-1873"), "half")
    adapter(os.path.join(repo_root, "mix4", "checkpoint-1873"), "full")
    solo_root = adapter(os.path.join(tmp, "hub_solo"), "solo")
    answers.update({"owner/repo": repo_root, "owner/solo": solo_root, "google/gemma-4-26B-A4B-it": model_dir})

    def work(n):
        d = os.path.join(tmp, "work%s" % n)
        os.makedirs(d)
        return d

    # 1. local adapter folder, local model folder
    def case1():
        os.environ["HALO_ROOT"] = halo1
        w = work(1)
        out = mod.merged_from_adapter(model_dir, src, w)
        c = called(out)
        check("1 returns <work>/merged", same(out, os.path.join(w, "merged")), out)
        check("1 the merge script is given --adapter_dir <work>/adapter --output_dir <work>/merged",
              len(c["argv"]) == 4 and c["argv"][0] == "--adapter_dir" and same(c["argv"][1], os.path.join(w, "adapter"))
              and c["argv"][2] == "--output_dir" and same(c["argv"][3], out), c["argv"])
        check("1 the merge script runs inside the Halo checkout", same(c["cwd"], halo1), c["cwd"])
        check("1 the merge script can import the checkout's own modules", c["marker"] == "halo1", c["marker"])
        check("1 the copy names the local model folder as its base", same(c["config"]["base_model_name_or_path"], model_dir),
              c["config"]["base_model_name_or_path"])
        check("1 the adapter's other settings are kept", c["config"].get("r") == 64 and c["config"].get("tag") == "local", c["config"])
        check("1 the weights are those of the given folder", c["weights"] == "weights of local", c["weights"])
        check("1 the given folder is not edited",
              json.load(open(os.path.join(src, "adapter_config.json"), encoding="utf-8"))["base_model_name_or_path"] == "/job/model"
              and sorted(os.listdir(src)) == ["adapter_config.json", "adapter_model.safetensors"], os.listdir(src))
        check("1 nothing is asked of the Hub", calls == [], calls)

    attempt("1", case1)

    # 2. Hub path
    def case2():
        os.environ["HALO_ROOT"] = halo1
        del calls[:]
        c = called(mod.merged_from_adapter(model_dir, "owner/repo/mix4-half/checkpoint-1873", work(2)))
        check("2 the Hub is asked for the repo and only for the named folder", calls == [("owner/repo", ["mix4-half/checkpoint-1873/*"])], calls)
        check("2 the named folder is used, not its sibling", c["config"].get("tag") == "half" and c["weights"] == "weights of half", c["config"])
        del calls[:]
        c = called(mod.merged_from_adapter(model_dir, "owner/repo/mix4/checkpoint-1873/", work(3)))
        check("2 a trailing slash changes nothing", calls == [("owner/repo", ["mix4/checkpoint-1873/*"])] and c["config"].get("tag") == "full", calls)
        del calls[:]
        c = called(mod.merged_from_adapter(model_dir, "owner/solo", work(4)))
        check("2 a repo with the adapter at its top level", calls == [("owner/solo", None)] and c["config"].get("tag") == "solo", calls)

    attempt("2", case2)

    # 3. model named by its Hub id
    def case3():
        os.environ["HALO_ROOT"] = halo1
        del calls[:]
        c = called(mod.merged_from_adapter("google/gemma-4-26B-A4B-it", src, work(5)))
        check("3 the model is fetched whole from the Hub by its id", calls == [("google/gemma-4-26B-A4B-it", None)], calls)
        check("3 the copy names the downloaded model folder as its base", same(c["config"]["base_model_name_or_path"], model_dir),
              c["config"]["base_model_name_or_path"])

    attempt("3", case3)

    # 4. where Halo's checkout is looked for
    halo2 = checkout(os.path.join(tmp, "halo2"), "halo2")
    os.makedirs(os.path.join(halo2, "competition"))
    shutil.copy(scorer, os.path.join(halo2, "competition", "eval_model.py"))
    mod2 = load_scorer(os.path.join(halo2, "competition", "eval_model.py"), "scorer_in_checkout")

    def case4a():
        os.environ.pop("HALO_ROOT", None)
        c = called(mod2.merged_from_adapter(model_dir, src, work(6)))
        check("4 without HALO_ROOT the checkout that holds the scorer is used", same(c["cwd"], halo2) and c["marker"] == "halo2", c["cwd"])

    def case4b():
        os.environ["HALO_ROOT"] = halo1
        c = called(mod2.merged_from_adapter(model_dir, src, work(7)))
        check("4 HALO_ROOT, when set, is used instead", same(c["cwd"], halo1) and c["marker"] == "halo1", c["cwd"])

    attempt("4 (no HALO_ROOT)", case4a)
    attempt("4 (HALO_ROOT set)", case4b)

    # 5. a missing merge script
    def case5():
        os.environ["HALO_ROOT"] = checkout(os.path.join(tmp, "no_script"), "no_script", with_script=False)
        del calls[:]
        w, said = work(8), None
        try:
            mod.merged_from_adapter("google/gemma-4-26B-A4B-it", "owner/repo/mix4-half/checkpoint-1873", w)
        except SystemExit as e:
            said = str(e)
        check("5 a missing merge script ends the run with a message naming the script and HALO_ROOT",
              said is not None and "HALO_ROOT" in said and "merge_peft_adapters.py" in said, said)
        check("5 ... before anything is downloaded", calls == [], calls)
        check("5 ... and before anything is written", os.listdir(w) == [], os.listdir(w))

    attempt("5", case5)

    # 6. the processor
    def case6():
        seen = []

        class Proc:
            def __init__(self, source):
                self.source, self.max_soft_tokens = source, 280
                self.image_processor = types.SimpleNamespace(max_soft_tokens=280, image_seq_length=280)

        class AutoProcessor:
            @staticmethod
            def from_pretrained(source):
                seen.append(source)
                if source == "merged_without_processor":
                    raise OSError("no preprocessor_config.json in " + source)
                return Proc(source)

        tf = types.ModuleType("transformers")
        tf.AutoProcessor = AutoProcessor
        sys.modules["transformers"] = tf
        with contextlib.redirect_stdout(io.StringIO()) as said:
            p = mod.processor("merged_with_processor", "base", 1120)
        check("6 the merged folder's own processor is used when it has one", p.source == "merged_with_processor" and seen == ["merged_with_processor"], seen)
        check("6 the image detail is set on the processor and on its image part",
              (p.max_soft_tokens, p.image_processor.max_soft_tokens, p.image_processor.image_seq_length) == (1120, 1120, 1120),
              (p.max_soft_tokens, p.image_processor.max_soft_tokens, p.image_processor.image_seq_length))
        del seen[:]
        with contextlib.redirect_stdout(io.StringIO()) as said:
            p = mod.processor("merged_without_processor", "base", 1120)
        check("6 without one, the base model's processor is used and the run says so",
              p.source == "base" and seen == ["merged_without_processor", "base"] and "base" in said.getvalue(), (seen, said.getvalue()))
        check("6 ... with the image detail set on it too", p.image_processor.max_soft_tokens == 1120, p.image_processor.max_soft_tokens)
        try:
            mod.processor("merged_without_processor", "", 1120)
            raised = False
        except OSError:
            raised = True
        check("6 with nothing to fall back on, the error is not hidden", raised)

    attempt("6", case6)

    # 7. main() with the model replaced
    def run_main(mod_, argv):
        seen = []
        torch = types.ModuleType("torch")
        torch.manual_seed = lambda s: seen.append(("seed", s))
        sys.modules["torch"] = torch
        mod_.load = lambda m: (seen.append(("load", m, os.path.isfile(os.path.join(m, "call.json")))), ("tok", "mdl"))[1]
        mod_.osworld_items = lambda source: [{"id": 1}, {"id": 2}, {"id": 3}]
        mod_.ground = lambda model, mdl, items, tokens, *rest: (
            seen.append(("ground", model, len(items), tokens, rest)), (1, [{"id": i["id"], "reply": "", "ok": False} for i in items]))[1]
        old = sys.argv
        sys.argv = ["eval_model.py"] + argv
        try:
            with contextlib.redirect_stdout(io.StringIO()) as said:
                mod_.main()
        finally:
            sys.argv = old
        return seen, [l for l in said.getvalue().splitlines() if l.strip()]

    def case7():
        os.environ["HALO_ROOT"] = halo1
        wd, res = os.path.join(tmp, "main_work"), os.path.join(tmp, "main_out", "r.json")
        os.makedirs(os.path.dirname(res))
        seen, lines = run_main(mod, ["--model", model_dir, "--adapter", src, "--sets", "osworld", "--limit", "2", "--seed", "7",
                                     "--out", res, "--workdir", wd])
        loads = [s for s in seen if s[0] == "load"]
        grounds = [s for s in seen if s[0] == "ground"]
        check("7 the model that is loaded is the merged one, written under --workdir",
              len(loads) == 1 and os.path.basename(loads[0][1]) == "merged" and loads[0][2]
              and os.path.normcase(os.path.realpath(loads[0][1])).startswith(os.path.normcase(os.path.realpath(wd))), loads)
        check("7 --limit and the image detail reach the screen test", len(grounds) == 1 and grounds[0][2] == 2 and grounds[0][3] == 1120, grounds)
        check("7 the screen test is told the base model, for the processor", len(grounds) == 1 and model_dir in grounds[0][4], grounds)
        check("7 the last line printed is the headline", lines[-1:] == ["RESULT osworld_g_percent 50.0"], lines[-2:])
        r = json.load(open(res, encoding="utf-8")) if os.path.isfile(res) else {}
        check("7 the result file holds the score, the adapter and the seed",
              r.get("scores", {}).get("osworld_g") == {"correct": 1, "items": 2, "percent": 50.0} and r.get("adapter") == src and r.get("seed") == 7, r)
        check("7 the replies are saved beside it", os.path.isfile(os.path.join(tmp, "main_out", "r_replies.json")))
        check("7 the merged copy is removed afterwards", loads and not os.path.exists(loads[0][1]) and os.listdir(wd) == [], os.listdir(wd) if os.path.isdir(wd) else "no workdir")
        seen, lines = run_main(mod, ["--model", model_dir, "--adapter", src, "--sets", "osworld", "--out", res, "--workdir", wd, "--keep-merged"])
        loads = [s for s in seen if s[0] == "load"]
        check("7 --keep-merged keeps it", loads and os.path.isfile(os.path.join(loads[0][1], "call.json")), loads)
        check("7 without --limit every item is scored", [s[2] for s in seen if s[0] == "ground"] == [3], seen)
        before = sorted(os.listdir(wd))
        seen, lines = run_main(mod, ["--model", model_dir, "--sets", "osworld", "--out", res, "--workdir", wd])
        loads = [s for s in seen if s[0] == "load"]
        check("7 without --adapter the model is loaded as given and nothing is merged or removed",
              len(loads) == 1 and same(loads[0][1], model_dir) and not loads[0][2] and sorted(os.listdir(wd)) == before, loads)
        r = json.load(open(res, encoding="utf-8"))
        check("7 ... and the result file names no adapter", r.get("adapter") == "", r.get("adapter"))

    attempt("7", case7)

    # a failing run must not leave the merged copy behind either
    def case7b():
        os.environ["HALO_ROOT"] = halo1
        wd = os.path.join(tmp, "main_work_fail")

        def boom(m):
            raise RuntimeError("out of memory (made up)")

        torch = types.ModuleType("torch")
        torch.manual_seed = lambda s: None
        sys.modules["torch"] = torch
        mod.load = boom
        old, raised = sys.argv, False
        sys.argv = ["eval_model.py", "--model", model_dir, "--adapter", src, "--sets", "osworld", "--out", os.path.join(tmp, "x.json"), "--workdir", wd]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                mod.main()
        except RuntimeError:
            raised = True
        finally:
            sys.argv = old
        check("7 a run that fails after the merge still removes the merged copy, and the error is not hidden",
              raised and os.path.isdir(wd) and os.listdir(wd) == [], os.listdir(wd) if os.path.isdir(wd) else "no workdir")

    attempt("7 (failing run)", case7b)

    def case8():
        mod = load_scorer(scorer, "scorer_case8")
        row = lambda kind, c, i: {"id": i, "box_type": kind, "box_coordinates": c}
        ok = lambda reply, r, w=1000, h=1000: bool(mod.click_ok(reply, r, w, h))
        box = row("bbox", [100, 100, 50, 20], "made-up-box")
        check("8 a box target is x, y, width, height", ok('{"x": 120, "y": 110}', box) and not ok('{"x": 160, "y": 110}', box))
        # the released file gives a polygon target as the two corners of its bounding rectangle
        rect = row("polygon", [100, 100, 150, 120], "made-up-polygon")
        check("8 a polygon target of four numbers is a rectangle given by two corners",
              ok('{"x": 120, "y": 110}', rect) and not ok('{"x": 160, "y": 110}', rect) and not ok('{"x": 120, "y": 130}', rect))
        # for the benchmark's 40 polygon items the scorer uses the benchmark's own outline
        octa = row("polygon", [1192.98, 350.4, 1212.94, 369.0], "2ENZHM7E2X-0")
        mid = '{"x": %.2f, "y": %.2f}' % (1203 / 1920 * 1000, 360 / 1080 * 1000)
        corner = '{"x": %.2f, "y": %.2f}' % (1193.6 / 1920 * 1000, 350.9 / 1080 * 1000)
        check("8 a benchmark polygon item is scored against the benchmark's outline: the middle counts",
              ok(mid, octa, 1920, 1080))
        check("8 ... and a corner of its rectangle that the outline cuts off does not", not ok(corner, octa, 1920, 1080))
        check("8 the scorer holds the outlines of 40 items", len(getattr(mod, "POLYGONS", {})) == 40)
        check("8 a reply without two numbers is wrong", not ok("the Close button", box) and not ok('{"x": 120}', box))

    attempt("8 (click rule)", case8)

    os.chdir(start_dir)
    shutil.rmtree(tmp, ignore_errors=True)
    print("%d checks, %d failed" % (RAN[0], len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
