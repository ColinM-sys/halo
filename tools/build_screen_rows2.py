"""Second screen-row generator, aimed at what the first one did not teach: icon-only toolbars, icon rails and
sidebars, sliders, steppers, dropdowns and spreadsheet-style tables, drawn small and dense like office and
editor applications.

usage: python tools/build_screen_rows2.py <n_pages> <out_dir> [seed]

Icons are Bootstrap Icons 1.11.3 (MIT licence), loaded from F:/halo-data/icons. Each icon used has a curated list
of what it does in an application ("floppy" -> Save), so instructions name the function, not the picture. As in
build_screen_rows.py the browser reports each control's box, and the answer is its centre on a 0-1000 scale.
Nothing comes from OSWorld-G or any benchmark. Output: <out_dir>/screens/*.png and <out_dir>/screen_rows.jsonl.
"""
import json, os, random, sys

from playwright.sync_api import sync_playwright

ICON_DIR = "F:/halo-data/icons"
ICONS = {  # icon name -> things an instruction can call it
    "floppy": ["Save", "Save the file"], "printer": ["Print"], "scissors": ["Cut"], "clipboard": ["Paste"], "files": ["Copy"],
    "arrow-counterclockwise": ["Undo"], "arrow-clockwise": ["Redo"], "type-bold": ["Bold"], "type-italic": ["Italic"],
    "type-underline": ["Underline"], "text-left": ["Align left"], "text-center": ["Center the text"], "text-right": ["Align right"],
    "justify": ["Justify"], "list-ul": ["Bulleted list"], "list-ol": ["Numbered list"], "search": ["Search", "Find"],
    "zoom-in": ["Zoom in"], "zoom-out": ["Zoom out"], "gear": ["Settings", "Preferences"], "trash": ["Delete", "Move to trash"],
    "pencil": ["Edit", "Rename"], "folder": ["New folder"], "folder2-open": ["Open a file"], "file-earmark-plus": ["New document"],
    "download": ["Download"], "upload": ["Upload"], "share": ["Share"], "link-45deg": ["Insert link"], "image": ["Insert image"],
    "table": ["Insert table"], "bar-chart": ["Insert chart"], "funnel": ["Filter"], "sort-down": ["Sort descending"],
    "sort-alpha-down": ["Sort A to Z"], "eye": ["Preview", "Show"], "lock": ["Lock"], "bell": ["Notifications"],
    "person": ["Account", "Profile"], "house": ["Home"], "envelope": ["Mail"], "star": ["Add to favorites"], "heart": ["Like"],
    "bookmark": ["Bookmark this page"], "plus-lg": ["Add", "New tab"], "dash-lg": ["Minimize"], "x-lg": ["Close"],
    "check-lg": ["Accept", "Confirm"], "play-fill": ["Play", "Run"], "pause-fill": ["Pause"], "stop-fill": ["Stop"],
    "skip-forward-fill": ["Next track"], "volume-up": ["Volume"], "mic": ["Microphone"], "camera": ["Take a screenshot"],
    "calendar": ["Calendar"], "clock": ["History"], "paperclip": ["Attach a file"], "send": ["Send"], "reply": ["Reply"],
    "code-slash": ["View source"], "terminal": ["Open the terminal"], "bug": ["Debug"], "git": ["Source control"],
    "palette": ["Colors"], "brush": ["Brush tool"], "eraser": ["Eraser tool"], "crop": ["Crop"], "paint-bucket": ["Fill color"],
    "eyedropper": ["Color picker"], "fonts": ["Font"], "highlighter": ["Highlight"], "grid": ["Show grid"], "layers": ["Layers"],
    "arrows-fullscreen": ["Full screen"], "question-circle": ["Help"], "info-circle": ["Information"], "three-dots": ["More options"],
    "three-dots-vertical": ["Open the menu"], "filter": ["Filter results"], "cloud-upload": ["Upload to cloud"],
    "cloud-download": ["Sync from cloud"], "wifi": ["Network"], "battery-full": ["Battery"], "moon": ["Dark mode"], "sun": ["Brightness"],
    "globe": ["Language"], "map": ["Map"], "pin-angle": ["Pin"], "tag": ["Add a tag"], "chat-dots": ["Comments"], "telephone": ["Call"],
    "cart": ["Shopping cart"], "credit-card": ["Payment"], "box-arrow-right": ["Sign out"], "box-arrow-in-right": ["Sign in"],
    "arrow-left": ["Back"], "arrow-right": ["Forward"], "arrow-up": ["Move up"], "arrow-down": ["Move down"], "columns": ["Split view"],
    "layout-sidebar": ["Toggle the sidebar"], "window-split": ["Split window"], "fullscreen-exit": ["Exit full screen"], "sliders": ["Adjustments"],
}
TREE = ["src", "docs", "tests", "assets", "build", "config", "scripts", "public", "lib", "data", "images", "notes", "reports",
        "Inbox", "Drafts", "Sent", "Archive", "Projects", "Downloads", "Desktop", "Documents", "Music", "Videos", "Shared with me"]
FILES = ["main.py", "utils.py", "README.md", "index.html", "styles.css", "app.js", "report.docx", "budget.xlsx", "notes.txt",
         "data.csv", "config.yaml", "logo.png", "slides.pptx", "invoice.pdf", "todo.md", "schema.sql", "Makefile", "test_api.py"]
SLIDERS = ["Volume", "Brightness", "Zoom", "Opacity", "Contrast", "Saturation", "Font size", "Speed", "Balance", "Hardness", "Line spacing"]
STEPS = ["Copies", "Width", "Height", "Rows", "Columns", "Indent", "Font size", "Margin", "Quantity", "Scale", "Rotation"]
DROPS = ["Font", "Font size", "Paragraph style", "Zoom level", "Language", "Sort by", "Line spacing", "Paper size", "Theme", "Encoding", "Branch"]
DROPV = ["Arial", "12", "Normal", "100%", "English", "Name", "1.5", "A4", "Light", "UTF-8", "main", "Heading 1", "Calibri", "11"]
MENUS = ["File", "Edit", "View", "Insert", "Format", "Tools", "Table", "Window", "Help", "Data", "Sheet", "Slide", "Run", "Go"]
NAMES = ["Anna", "Ben", "Chloe", "Dev", "Elena", "Farid", "Grace", "Hiro", "Ines", "Jonas", "Kira", "Leo", "Mona", "Nico"]
THEMES = [("#ffffff", "#1f1f1f", "#f3f3f3", "#d4d4d4", "#0b63ce"), ("#1e1e1e", "#d8d8d8", "#252526", "#3c3c3c", "#4da3ff"),
          ("#f6f6f4", "#222222", "#e7e7e2", "#c6c6bd", "#1a7f5a"), ("#20232a", "#dfe3ea", "#2a2e37", "#454b59", "#e0a03a"),
          ("#ffffff", "#000000", "#e9eef8", "#aebcda", "#c2255c"), ("#fbfaf7", "#2a2a2a", "#efece4", "#cfc8b8", "#6741d9")]
FONTS = ["Segoe UI", "Arial", "Tahoma", "Verdana", "Calibri", "Ubuntu", "Cantarell", "Helvetica"]


def page_html(r):
    bg, fg, panel, line, accent = r.choice(THEMES)
    fs = r.choice([11, 12, 12, 13, 13, 14])
    isz = r.choice([14, 16, 16, 18, 20, 24])          # icon size in px: small on purpose
    gap = r.choice([1, 2, 3, 4, 6])
    tid = [0]

    def t(kind, label):
        tid[0] += 1
        return 'data-t="%d" data-k="%s" data-l="%s"' % (tid[0], kind, label.replace('"', "&quot;"))

    def icon_btn(name, kind="toolbar icon", pad=3, text=None, size=None):
        label = r.choice(ICONS[name])
        inner = '<i class="bi bi-%s" style="font-size:%dpx"></i>' % (name, size or isz)
        if text:
            inner += '<span style="margin-left:5px">%s</span>' % label
        return '<span %s title="%s" style="display:inline-flex;align-items:center;padding:%dpx;margin:0 %dpx;border-radius:3px">%s</span>' % (
            t(kind, label), label, pad, gap, inner)

    pool = list(ICONS)
    r.shuffle(pool)
    used = iter(pool)
    menus = "".join('<span %s style="padding:3px 8px;display:inline-block">%s</span>' % (t("menu", m), m) for m in r.sample(MENUS, r.randint(5, 9)))
    rows_html = ""
    for _ in range(r.choice([1, 1, 2])):               # one or two ribbon rows of icon-only buttons
        row = ""
        for g in range(r.randint(3, 6)):
            row += "".join(icon_btn(next(used)) for _ in range(r.randint(2, 6)))
            row += '<span style="display:inline-block;width:1px;height:%dpx;background:%s;margin:0 5px;vertical-align:middle"></span>' % (isz + 4, line)
        if r.random() < 0.7:                           # a dropdown and a stepper inside the ribbon
            d = r.choice(DROPS)
            row += '<span %s style="display:inline-flex;align-items:center;border:1px solid %s;padding:1px 4px;margin:0 4px;min-width:%dpx;justify-content:space-between">%s <i class="bi bi-chevron-down" style="font-size:9px;margin-left:6px"></i></span>' % (
                t("dropdown", d), line, r.choice([60, 90, 120]), r.choice(DROPV))
            row = row.replace('data-l="%s"' % d, 'data-l="%s" title="%s"' % (d, d))
        rows_html += '<div style="padding:3px 4px;border-bottom:1px solid %s;white-space:nowrap;overflow:hidden">%s</div>' % (line, row)
    rail = "".join('<div style="padding:%dpx 0;text-align:center">%s</div>' % (r.choice([6, 8, 10]), icon_btn(next(used), "rail icon", size=r.choice([18, 20, 22, 24])))
                   for _ in range(r.randint(4, 8)))
    tree = ""
    for name in r.sample(TREE, r.randint(5, 10)):
        tree += '<div %s style="padding:2px 8px"><i class="bi bi-%s" style="font-size:%dpx;margin-right:5px"></i>%s</div>' % (
            t("sidebar item", name), r.choice(["folder", "folder2-open"]), fs, name)
        for f in r.sample(FILES, r.randint(0, 3)):
            tree += '<div %s style="padding:2px 8px 2px 26px">%s</div>' % (t("sidebar file", f), f)
    ncol, nrow = r.randint(5, 9), r.randint(8, 16)
    cw = r.choice([70, 90, 110])
    grid = "<tr><th style='width:26px'></th>" + "".join(
        "<th %s style='border:1px solid %s;font-weight:normal;width:%dpx'>%s</th>" % (t("column header", "column " + chr(65 + c)), line, cw, chr(65 + c)) for c in range(ncol)) + "</tr>"
    for rr in range(1, nrow + 1):
        cells = "<td %s style='border:1px solid %s;text-align:center;background:%s'>%d</td>" % (t("row header", "row %d" % rr), line, panel, rr)
        for c in range(ncol):
            v = r.choice(["", "", str(r.randint(1, 999)), r.choice(NAMES), "%.2f" % r.uniform(1, 500), r.choice(["Yes", "No", "Open", "Done"])])
            cells += "<td %s style='border:1px solid %s;padding:1px 4px;height:%dpx'>%s</td>" % (t("cell", "%s%d" % (chr(65 + c), rr)), line, fs + 6, v)
        grid += "<tr>" + cells + "</tr>"
    panel_html = ""
    for s in r.sample(SLIDERS, r.randint(2, 4)):
        pos = r.randint(8, 92)
        panel_html += ('<div style="margin:8px 0"><div>%s</div><div style="position:relative;height:14px;margin-top:3px">'
                       '<div style="position:absolute;top:6px;left:0;right:0;height:3px;background:%s"></div>'
                       '<div %s style="position:absolute;top:1px;left:calc(%d%% - 6px);width:12px;height:12px;border-radius:50%%;background:%s"></div></div></div>') % (
            s, line, t("slider handle", s), pos, accent)
    for s in r.sample(STEPS, r.randint(2, 3)):
        panel_html += ('<div style="margin:8px 0;display:flex;align-items:center;justify-content:space-between"><span>%s</span><span style="display:inline-flex;align-items:center">'
                       '<span style="border:1px solid %s;padding:1px 6px;min-width:34px">%d</span><span style="display:inline-flex;flex-direction:column;margin-left:1px">'
                       '<i %s class="bi bi-chevron-up" style="font-size:9px;border:1px solid %s;padding:0 3px"></i>'
                       '<i %s class="bi bi-chevron-down" style="font-size:9px;border:1px solid %s;padding:0 3px"></i></span></span></div>') % (
            s, line, r.randint(1, 99), t("stepper up", s), line, t("stepper down", s), line)
    for d in r.sample(DROPS, r.randint(1, 3)):
        panel_html += '<div style="margin:8px 0"><div>%s</div><div %s style="border:1px solid %s;padding:2px 6px;display:flex;justify-content:space-between;margin-top:2px">%s <i class="bi bi-chevron-down" style="font-size:9px"></i></div></div>' % (
            d, t("dropdown", d), line, r.choice(DROPV))
    top_right = "".join(icon_btn(n, "window icon", size=r.choice([12, 14, 16])) for n in r.sample(["search", "bell", "person", "gear", "question-circle", "dash-lg", "x-lg", "three-dots-vertical"], r.randint(3, 6)))
    railw, sidew, panelw = r.choice([40, 48, 56]), r.choice([170, 200, 240]), r.choice([200, 240, 280])
    return """<html><head><link rel="stylesheet" href="file:///%s/bootstrap-icons.min.css"></head>
<body style="margin:0;background:%s;color:%s;font:%dpx '%s',sans-serif;overflow:hidden">
<div style="background:%s;border-bottom:1px solid %s;display:flex;justify-content:space-between"><div>%s</div><div>%s</div></div>
<div style="background:%s">%s</div>
<div style="display:flex;height:calc(100vh - %dpx)">
<div style="width:%dpx;background:%s;border-right:1px solid %s">%s</div>
<div style="width:%dpx;background:%s;border-right:1px solid %s;overflow:hidden;padding-top:4px">%s</div>
<div style="flex:1;overflow:hidden;padding:6px"><table style="border-collapse:collapse;font-size:%dpx">%s</table></div>
<div style="width:%dpx;background:%s;border-left:1px solid %s;padding:6px 10px;overflow:hidden">%s</div></div>
</body></html>""" % (ICON_DIR, bg, fg, fs, r.choice(FONTS), panel, line, menus, top_right, panel, rows_html, 120, railw, panel, line, rail,
                     sidew, bg, line, tree, fs, grid, panelw, panel, line, panel_html)


PHRASES = {
    "menu": ["Open the {l} menu.", "Click {l} in the menu bar."],
    "toolbar icon": ["Click the {l} button in the toolbar.", "{l}.", "Use the toolbar to {l0}.", "Press the {l} icon."],
    "rail icon": ["Open {l} from the icon bar on the left.", "Click the {l} icon in the side rail.", "{l}."],
    "window icon": ["Click the {l} icon at the top right.", "{l}."],
    "sidebar item": ["Open the {l} folder in the sidebar.", "Select {l} in the tree.", "Expand {l}."],
    "sidebar file": ["Open {l} from the file tree.", "Click {l} in the sidebar."],
    "column header": ["Select {l}.", "Click the header of {l}."],
    "row header": ["Select {l}.", "Click the header of {l}."],
    "cell": ["Click cell {l}.", "Select cell {l} in the sheet.", "Put the cursor in {l}."],
    "slider handle": ["Drag the {l} slider.", "Grab the handle of the {l} slider.", "Adjust {l}."],
    "stepper up": ["Increase {l} by one.", "Click the up arrow next to {l}."],
    "stepper down": ["Decrease {l} by one.", "Click the down arrow next to {l}."],
    "dropdown": ["Open the {l} dropdown.", "Change the {l} setting.", "Click the {l} list."],
}
JS = """() => [...document.querySelectorAll('[data-t]')].map(e => { const b = e.getBoundingClientRect();
  return {k: e.dataset.k, l: e.dataset.l, x: b.x, y: b.y, w: b.width, h: b.height,
  vis: b.width > 3 && b.height > 3 && b.x >= 0 && b.y >= 0 && b.right <= innerWidth && b.bottom <= innerHeight,
  top: (() => { const el = document.elementFromPoint(b.x + b.width / 2, b.y + b.height / 2); return el === e || e.contains(el) || (el && el.contains(e)); })()}; })"""
QUOTA = {"toolbar icon": 5, "rail icon": 2, "window icon": 1, "sidebar item": 2, "sidebar file": 1, "cell": 2, "column header": 1,
         "row header": 1, "slider handle": 2, "stepper up": 1, "stepper down": 1, "dropdown": 2, "menu": 1}


def main(n_pages, out_dir, seed=20261205):
    r = random.Random(seed)
    os.makedirs(os.path.join(out_dir, "screens"), exist_ok=True)
    rows = 0
    with sync_playwright() as p, open(os.path.join(out_dir, "screen_rows.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        browser = p.chromium.launch()
        for i in range(n_pages):
            w, h = r.choice([(1920, 1080)] * 7 + [(1280, 720)] * 3)
            page = browser.new_page(viewport={"width": w, "height": h})
            html = os.path.join(out_dir, "_page.html")
            open(html, "w", encoding="utf-8").write(page_html(r))
            page.goto("file:///" + html.replace(os.sep, "/"))
            page.wait_for_timeout(120)
            els = [e for e in page.evaluate(JS) if e["vis"] and e["top"]]
            count = {}
            for e in els:
                count[(e["k"], e["l"])] = count.get((e["k"], e["l"]), 0) + 1
            els = [e for e in els if count[(e["k"], e["l"])] == 1]
            name = "t%05d.png" % i
            page.screenshot(path=os.path.join(out_dir, "screens", name))
            page.close()
            by = {}
            for e in els:
                by.setdefault(e["k"], []).append(e)
            for kind, k in QUOTA.items():
                for e in r.sample(by.get(kind, []), min(k, len(by.get(kind, [])))):
                    cx, cy = e["x"] + e["w"] / 2, e["y"] + e["h"] / 2
                    lab = e["l"]
                    ins = r.choice(PHRASES[kind]).format(l=lab, l0=lab[0].lower() + lab[1:])
                    f.write(json.dumps({"image": name, "size": [w, h], "kind": kind, "label": lab, "instruction": ins,
                                        "box": [round(e["x"], 1), round(e["y"], 1), round(e["w"], 1), round(e["h"], 1)],
                                        "answer": {"x": round(cx / w * 1000), "y": round(cy / h * 1000)}}, ensure_ascii=False) + "\n")
                    rows += 1
        browser.close()
    print("pages", n_pages, "rows", rows)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 20261205)
