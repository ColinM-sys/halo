"""Make screen-locating training rows with exact answers, with no model in the loop.

usage: python tools/build_screen_rows.py <n_pages> <out_dir> [seed]

Each page is a made-up application window (menu bar, toolbar, sidebar, tabs, a form, a table, dialog buttons, a
status bar) drawn by a real browser at a random window size, theme and font. The browser reports every control's
label and box, so each row is: the screenshot, an instruction naming one control, and the centre of that control
as {"x","y"} on a 0-1000 scale (the scale untouched Gemma already answers in). Nothing here comes from OSWorld-G
or any benchmark: the pages, labels and layouts are generated from the word lists below.

Writes <out_dir>/screens/<id>.png and <out_dir>/screen_rows.jsonl (one row per target, with the image file name,
size, instruction, kind, box in pixels and the answer). tools/pack_screen_rows.py turns that into the parquet
dataset Halo's image loader reads.
"""
import json, os, random, sys

from playwright.sync_api import sync_playwright

MENUS = ["File", "Edit", "View", "Insert", "Format", "Tools", "Table", "Window", "Help", "Selection", "Go", "Run",
         "Terminal", "Data", "Sheet", "Slide", "Image", "Layer", "Filters", "Bookmarks", "History", "Project", "Build"]
ACTIONS = ["Save", "Open", "New", "Print", "Undo", "Redo", "Cut", "Copy", "Paste", "Find", "Replace", "Export", "Import",
           "Share", "Refresh", "Delete", "Rename", "Duplicate", "Zoom in", "Zoom out", "Bold", "Italic", "Underline",
           "Align left", "Center", "Align right", "Insert table", "Insert image", "Add row", "Add column", "Sort",
           "Filter", "Merge cells", "Run", "Stop", "Debug", "Commit", "Sync", "Download", "Upload", "Settings",
           "Preferences", "Close", "Back", "Forward", "Home", "Reload", "Bookmark", "Pin", "Archive", "Reply", "Send"]
ICONS = ["⚙", "✎", "✖", "✔", "✚", "☰", "☆", "♥", "↻", "←", "→", "↑",
         "↓", "⌂", "✉", "☎", "♫", "⌘", "⌛", "✂", "▶", "■", "⬇", "⬆"]
NOUNS = ["Documents", "Downloads", "Pictures", "Music", "Projects", "Inbox", "Drafts", "Sent", "Trash", "Notes", "Tasks",
         "Calendar", "Contacts", "Reports", "Invoices", "Templates", "Recent", "Starred", "Shared", "Backups", "Library",
         "Extensions", "Search", "Source control", "Outline", "Timeline", "Layers", "Channels", "History", "Styles"]
FIELDS = ["Name", "Email", "Title", "Subject", "Search", "File name", "Width", "Height", "Font size", "Address", "City",
          "Phone", "Username", "Tags", "Start date", "End date", "Quantity", "Price", "Description", "Find what",
          "Replace with", "Page range", "Copies", "Margin", "URL", "Port", "Host", "Notes"]
CHECKS = ["Remember me", "Match case", "Whole words", "Wrap text", "Show grid", "Show ruler", "Auto save", "Word wrap",
          "Dark mode", "Notifications", "Include subfolders", "Read only", "Keep ratio", "Snap to grid", "Line numbers",
          "Spell check", "Track changes", "Show hidden files", "Compress", "Encrypt", "Send a copy", "Collate"]
DIALOG = ["OK", "Cancel", "Apply", "Next", "Previous", "Finish", "Browse...", "Reset", "Save as...", "Don't save",
          "Continue", "Retry", "Skip", "Yes", "No", "Submit", "Sign in", "Create", "Add", "Remove", "Details", "Done"]
TABS = ["General", "Advanced", "Appearance", "Privacy", "Security", "Network", "Fonts", "Layout", "Colors", "Shortcuts",
        "Accounts", "Updates", "Plugins", "Display", "Sound", "Storage", "Summary", "Preview", "Output", "Problems"]
COLS = ["Name", "Size", "Type", "Modified", "Owner", "Status", "Priority", "Due", "Amount", "Qty", "Region", "Score"]
WORDS = ["alpha", "report", "budget", "draft", "final", "notes", "plan", "q3", "summary", "invoice", "photo", "backup",
         "readme", "config", "index", "main", "utils", "test", "data", "chart", "memo", "list", "agenda", "log"]
EXTS = [".txt", ".docx", ".xlsx", ".png", ".pdf", ".py", ".csv", ".md", ".json", ".odt", ".zip"]
FONTS = ["Segoe UI", "Arial", "Verdana", "Tahoma", "Georgia", "Trebuchet MS", "Courier New", "Calibri", "Cantarell", "Ubuntu"]
SIZES = [(1920, 1080), (1920, 1080), (1920, 1080), (1366, 768), (1280, 720), (1600, 900), (2560, 1440), (1440, 900), (1280, 1024)]
THEMES = [("#ffffff", "#1f1f1f", "#f0f0f0", "#d0d0d0", "#0b63ce"), ("#1e1e1e", "#e6e6e6", "#2d2d2d", "#444444", "#4da3ff"),
          ("#fafafa", "#222222", "#e8e8ee", "#c4c4cc", "#7a3ef0"), ("#f4f1ea", "#2b2b2b", "#e6e0d2", "#bdb49e", "#b5502a"),
          ("#202430", "#dde3f0", "#2b3142", "#48506a", "#59c2a0"), ("#ffffff", "#000000", "#dfe6f5", "#9fb0d6", "#d1242f")]


def page_html(r):
    bg, fg, panel, line, accent = r.choice(THEMES)
    font, fs = r.choice(FONTS), r.choice([11, 12, 13, 13, 14, 15, 16])
    pad = r.choice([2, 3, 4, 6, 8])
    tid = [0]

    def el(tag, kind, label, inner=None, extra="", style=""):
        tid[0] += 1
        return '<%s data-t="%d" data-k="%s" data-l="%s" %s style="%s">%s</%s>' % (
            tag, tid[0], kind, label.replace('"', "&quot;"), extra, style, label if inner is None else inner, tag)

    btn = "padding:%dpx %dpx;margin:0 2px;border:1px solid %s;background:%s;color:%s;border-radius:%dpx;font:inherit;" % (
        pad, pad * 2 + 2, line, panel, fg, r.choice([0, 2, 4, 8]))
    menus = "".join(el("span", "menu", m, style="padding:%dpx 9px;display:inline-block" % pad) for m in r.sample(MENUS, r.randint(5, 9)))
    tools = ""
    for a in r.sample(ACTIONS, r.randint(6, 14)):
        if r.random() < 0.45:
            tools += el("button", "icon button", a, inner=r.choice(ICONS), extra='title="%s"' % a, style=btn + "min-width:%dpx" % r.choice([22, 26, 30]))
        else:
            tools += el("button", "button", a, style=btn)
    side = "".join(el("div", "sidebar item", n, style="padding:%dpx 10px" % (pad + 1)) for n in r.sample(NOUNS, r.randint(5, 12)))
    tabs = "".join(el("span", "tab", t, style="display:inline-block;padding:%dpx 12px;border:1px solid %s;border-bottom:none;margin-right:2px;background:%s" % (pad + 1, line, panel)) for t in r.sample(TABS, r.randint(3, 6)))
    form = ""
    for f in r.sample(FIELDS, r.randint(3, 7)):
        tid[0] += 1
        form += '<div style="margin:%dpx 0"><label style="display:inline-block;width:%dpx">%s</label><input data-t="%d" data-k="text field" data-l="%s" style="width:%dpx;padding:%dpx;border:1px solid %s;background:%s;color:%s;font:inherit"></div>' % (
            pad + 2, r.choice([90, 110, 130]), f, tid[0], f, r.choice([120, 180, 240, 320]), pad, line, bg, fg)
    for c in r.sample(CHECKS, r.randint(2, 5)):
        tid[0] += 1
        form += '<div style="margin:%dpx 0"><input type="checkbox" data-t="%d" data-k="checkbox" data-l="%s" %s> <span>%s</span></div>' % (
            pad, tid[0], c, "checked" if r.random() < 0.4 else "", c)
    cols = r.sample(COLS, r.randint(3, 5))
    rows = "<tr>" + "".join("<th style='text-align:left;padding:%dpx 8px;border-bottom:1px solid %s'>%s</th>" % (pad, line, el("span", "column header", c)) for c in cols) + "</tr>"
    for _ in range(r.randint(4, 12)):
        name = r.choice(WORDS) + "_" + r.choice(WORDS) + r.choice(EXTS)
        cells = "<td style='padding:%dpx 8px'>%s</td>" % (pad, el("span", "file", name))
        cells += "".join("<td style='padding:%dpx 8px;opacity:.75'>%s</td>" % (pad, r.choice(["12 KB", "3.4 MB", "Today", "Mon", "Open", "Done", "High", "Low", "88", "1,204", "EU", "A. Reed", "PDF", "Folder"])) for _ in cols[1:])
        rows += "<tr>" + cells + "</tr>"
    dialog = "".join(el("button", "button", d, style=btn + "min-width:70px") for d in r.sample(DIALOG, r.randint(2, 4)))
    link = "".join(el("a", "link", w, extra='href="#"', style="color:%s;margin-right:14px" % accent) for w in r.sample(["Learn more", "Privacy policy", "Sign out", "View all", "Help center", "Release notes", "Forgot password?", "Show details", "Open in new window", "Report a problem"], r.randint(1, 3)))
    status = "".join(el("span", "status item", s, style="margin-right:16px") for s in r.sample(["Ln 12, Col 4", "UTF-8", "100%", "English (US)", "Spaces: 4", "Ready", "3 items selected", "Page 2 of 9", "Words: 1,204", "Sheet 1 of 3", "Connected"], r.randint(2, 4)))
    sidew = r.choice([150, 180, 220, 260])
    order = r.random() < 0.5
    main = ('<div>%s</div><div style="border:1px solid %s;padding:%dpx">%s</div>' % (tabs, line, pad * 3, form),
            '<table style="border-collapse:collapse;width:100%%;margin-top:%dpx">%s</table>' % (pad * 3, rows))
    return """<html><body style="margin:0;background:%s;color:%s;font:%dpx '%s',sans-serif;overflow:hidden">
<div style="background:%s;border-bottom:1px solid %s">%s</div>
<div style="background:%s;border-bottom:1px solid %s;padding:%dpx">%s</div>
<div style="display:flex;height:calc(100vh - 110px)">
<div style="width:%dpx;background:%s;border-right:1px solid %s;%s">%s</div>
<div style="flex:1;padding:%dpx;overflow:hidden">%s%s<div style="margin-top:%dpx">%s</div><div style="margin-top:%dpx;text-align:%s">%s</div></div></div>
<div style="position:fixed;bottom:0;left:0;right:0;background:%s;border-top:1px solid %s;padding:3px 8px;font-size:%dpx">%s</div>
</body></html>""" % (bg, fg, fs, font, panel, line, menus, panel, line, pad, tools, sidew, panel, line,
                     "order:2;border-left:1px solid %s" % line if r.random() < 0.2 else "", side, pad * 3,
                     main[0] if order else main[1], main[1] if order else main[0], pad * 3, link, pad * 4,
                     r.choice(["right", "left", "center"]), dialog, panel, line, max(10, fs - 2), status)


PHRASES = {
    "menu": ["Open the {l} menu.", "Click {l} in the menu bar.", "Go to the {l} menu."],
    "button": ["Click the {l} button.", "Press {l}.", "Click \"{l}\"."],
    "icon button": ["Click the {l} icon in the toolbar.", "Press the {l} toolbar button.", "Use the {l} tool."],
    "sidebar item": ["Open {l} in the sidebar.", "Select {l} from the side panel.", "Go to {l}."],
    "tab": ["Switch to the {l} tab.", "Open the {l} tab.", "Click the tab named {l}."],
    "text field": ["Click the {l} field.", "Type into the {l} box.", "Put the cursor in the {l} input."],
    "checkbox": ["Tick the \"{l}\" checkbox.", "Toggle {l}.", "Click the box next to {l}."],
    "column header": ["Sort by the {l} column.", "Click the {l} column header."],
    "file": ["Select the file {l}.", "Click on {l} in the list.", "Open {l}."],
    "link": ["Click the \"{l}\" link.", "Follow the {l} link."],
    "status item": ["Click \"{l}\" in the status bar."],
}
JS = """() => [...document.querySelectorAll('[data-t]')].map(e => { const b = e.getBoundingClientRect();
  const s = getComputedStyle(e); return {t: e.dataset.t, k: e.dataset.k, l: e.dataset.l, x: b.x, y: b.y, w: b.width, h: b.height,
  vis: s.visibility !== 'hidden' && b.width > 3 && b.height > 3 && b.x >= 0 && b.y >= 0 && b.right <= innerWidth && b.bottom <= innerHeight,
  top: (() => { const el = document.elementFromPoint(b.x + b.width / 2, b.y + b.height / 2); return el === e || e.contains(el) || (el && el.contains(e)); })()}; })"""


def main(n_pages, out_dir, seed=20261204, per_page=8):
    r = random.Random(seed)
    os.makedirs(os.path.join(out_dir, "screens"), exist_ok=True)
    rows = 0
    with sync_playwright() as p, open(os.path.join(out_dir, "screen_rows.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        browser = p.chromium.launch()
        for i in range(n_pages):
            w, h = r.choice(SIZES)
            page = browser.new_page(viewport={"width": w, "height": h})
            page.set_content(page_html(r))
            els = [e for e in page.evaluate(JS) if e["vis"] and e["top"]]
            labels = {}
            for e in els:
                labels[(e["k"], e["l"])] = labels.get((e["k"], e["l"]), 0) + 1
            els = [e for e in els if labels[(e["k"], e["l"])] == 1]          # an instruction must name one control
            name = "s%05d.png" % i
            page.screenshot(path=os.path.join(out_dir, "screens", name))
            page.close()
            for e in r.sample(els, min(per_page, len(els))):
                cx, cy = e["x"] + e["w"] / 2, e["y"] + e["h"] / 2
                f.write(json.dumps({"image": name, "size": [w, h], "kind": e["k"], "label": e["l"],
                                    "instruction": r.choice(PHRASES[e["k"]]).format(l=e["l"]),
                                    "box": [round(e["x"], 1), round(e["y"], 1), round(e["w"], 1), round(e["h"], 1)],
                                    "answer": {"x": round(cx / w * 1000), "y": round(cy / h * 1000)}}, ensure_ascii=False) + "\n")
                rows += 1
        browser.close()
    print("pages", n_pages, "rows", rows)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 20261204)
