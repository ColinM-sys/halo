"""The verdict on one saved OSWorld-G reply, recomputed with the scorer's own rule (competition/eval_model.py).

The answer files in eval/ also store a verdict (the field "norm1000", or "ok" in the scorer's files). Those were written
with an earlier rule that read the released file's polygon targets wrongly, so that no reply to any of the 40 polygon
items could count. Every tool that reports OSWorld-G numbers therefore calls hit(record) here and ignores the stored
field. A record needs "id" and "reply".
"""
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PARQUET = os.environ.get("OSWORLD_G_PARQUET", "F:/halo-data/osworld-g/test.parquet")
_scorer, _rows = None, None


def scorer():
    global _scorer
    if _scorer is None:
        spec = importlib.util.spec_from_file_location("eval_model_rule", os.path.join(HERE, "..", "competition", "eval_model.py"))
        _scorer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_scorer)
    return _scorer


def rows():
    """id -> the target of that item: box_type, box_coordinates, and the image's width and height."""
    global _rows
    if _rows is None:
        import pyarrow.parquet as pq
        t = pq.read_table(PARQUET, columns=["id", "box_type", "box_coordinates", "image_size"]).to_pylist()
        _rows = {r["id"]: r for r in t}
    return _rows


def hit(rec):
    r = rows()[rec["id"]]
    return bool(scorer().click_ok(rec.get("reply"), r, int(r["image_size"][0]), int(r["image_size"][1])))


def kind(item_id):
    return str(rows()[item_id]["box_type"])
