"""Lightweight browser-based YOLO bounding-box annotation server for Lion & Leopard."""

import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

DATASET_DIR = Path(r"c:\WildLife\dataset")
CLASSES = ["Lion", "Leopard"]
PORT = 8765

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>WildLife YOLO Annotator (Lion / Leopard)</title>
<style>
  :root { --bg:#0f1419; --panel:#171e26; --border:#2a3542; --text:#e6edf3; --muted:#8b9bb0; }
  * { box-sizing:border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  body { margin:0; background:var(--bg); color:var(--text); display:flex; flex-direction:column; height:100vh; overflow:hidden; }
  header { display:flex; align-items:center; justify-content:space-between; padding:10px 16px; background:var(--panel); border-bottom:1px solid var(--border); gap:12px; flex-wrap:wrap; }
  .brand { font-weight:700; font-size:15px; display:flex; align-items:center; gap:8px; }
  .stats { display:flex; gap:14px; font-size:13px; color:var(--muted); flex-wrap:wrap; }
  .stats b { color:var(--text); }
  .main { display:flex; flex:1; overflow:hidden; }
  .sidebar { width:270px; background:var(--panel); border-right:1px solid var(--border); display:flex; flex-direction:column; padding:12px; gap:10px; overflow-y:auto; }
  .controls { display:flex; flex-direction:column; gap:8px; }
  .row { display:flex; gap:6px; flex-wrap:wrap; }
  button, select { background:#222c38; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:7px 10px; font-size:13px; cursor:pointer; }
  button:hover { background:#2b3847; }
  button.active-lion { background:#7c4a03; border-color:#f59e0b; color:#fff; }
  button.active-leopard { background:#0e5869; border-color:#06b6d4; color:#fff; }
  button.primary { background:#1f6feb; border-color:#388bfd; color:#fff; font-weight:600; }
  button.danger { background:#6e2126; border-color:#f85149; }
  .filelist { flex:1; overflow-y:auto; border:1px solid var(--border); border-radius:6px; background:#11161d; }
  .fileitem { padding:6px 8px; font-size:12px; cursor:pointer; display:flex; justify-content:space-between; border-bottom:1px solid #1b222c; }
  .fileitem:hover { background:#1c2430; }
  .fileitem.selected { background:#1f3a5f; font-weight:600; }
  .badge { padding:1px 6px; border-radius:10px; font-size:11px; }
  .badge.done { background:#1a4731; color:#56d364; }
  .badge.empty { background:#3a3118; color:#e3b341; }
  .badge.draft { background:#3b2d14; color:#f0b429; }
  .badge.todo { background:#2c333d; color:#8b9bb0; }
  .stage { flex:1; display:flex; flex-direction:column; align-items:center; justify-content:center; position:relative; overflow:hidden; padding:12px; }
  canvas { border:1px solid var(--border); background:#000; cursor:crosshair; max-width:100%; max-height:100%; }
  .help { font-size:12px; color:var(--muted); line-height:1.5; background:#11161d; padding:8px; border-radius:6px; border:1px solid var(--border); }
  .help kbd { background:#222c38; padding:1px 5px; border-radius:4px; border:1px solid var(--border); color:var(--text); }
  .boxlist { max-height:150px; overflow-y:auto; border:1px solid var(--border); border-radius:6px; padding:4px; background:#11161d; font-size:12px; }
  .boxrow { display:flex; justify-content:space-between; align-items:center; padding:4px 6px; border-radius:4px; cursor:pointer; }
  .boxrow.selected { background:#253344; }
</style>
</head>
<body>
<header>
  <div class="brand">WildLife YOLO Annotator</div>
  <div class="stats" id="statsBar">Loading...</div>
  <div class="row">
    <button onclick="jumpNextUnlabeled()">Next Unlabeled (U)</button>
    <button class="primary" onclick="saveAndNext()">Save &amp; Next (D)</button>
  </div>
</header>
<div class="main">
  <div class="sidebar">
    <div class="controls">
      <div style="font-size:12px;color:var(--muted)">Active Class</div>
      <div class="row">
        <button id="btnLion" style="flex:1" onclick="setClass(0)">1: Lion</button>
        <button id="btnLeopard" style="flex:1" onclick="setClass(1)">2: Leopard</button>
      </div>
      <div class="row">
        <button style="flex:1" onclick="prevImg()">&larr; Prev (A)</button>
        <button style="flex:1" onclick="nextImg()">Next (D) &rarr;</button>
      </div>
      <div class="row">
        <button style="flex:1" onclick="copyPrevBoxes()">Copy Prev (C)</button>
        <button style="flex:1" onclick="markEmptyAndNext()">Empty BG (B)</button>
      </div>
      <div class="row">
        <button class="danger" style="flex:1" onclick="deleteSelected()">Del Box (Del)</button>
        <button class="danger" style="flex:1" onclick="clearAllBoxes()">Clear All</button>
      </div>
      <div style="font-size:12px;color:var(--muted)">Filter</div>
      <select id="filterSel" onchange="applyFilter()">
        <option value="all">All images</option>
        <option value="unlabeled">Unlabeled only</option>
        <option value="train">Split: train</option>
        <option value="val">Split: val</option>
        <option value="test">Split: test</option>
        <option value="empty">Empty (0 boxes)</option>
        <option value="empty_proposal">Empty w/ Proposal</option>
      </select>
    </div>
    <div style="font-size:12px;color:var(--muted)">Boxes in Frame (<span id="boxCount">0</span>)</div>
    <div class="boxlist" id="boxList"></div>
    <div style="font-size:12px;color:var(--muted)">Images (<span id="listCount">0</span>)</div>
    <div class="filelist" id="fileList"></div>
    <div class="help">
      <kbd>Drag</kbd> draw box &middot; <kbd>Click</kbd> select/move &middot;
      <kbd>1</kbd>/<kbd>2</kbd> set class &middot; <kbd>C</kbd> copy prev frame &middot;
      <kbd>B</kbd> empty frame &middot; <kbd>A</kbd>/<kbd>D</kbd> prev/save-next &middot;
      <kbd>U</kbd> next unlabeled &middot; <kbd>Del</kbd> delete box
    </div>
  </div>
  <div class="stage" id="stage">
    <canvas id="canvas"></canvas>
  </div>
</div>

<script>
const COLORS = { 0: '#f59e0b', 1: '#06b6d4' };
const NAMES = { 0: 'Lion', 1: 'Leopard' };

let allItems = [];
let filtered = [];
let curIdx = 0;
let activeClass = 0;
let boxes = []; // {cls, cx, cy, w, h}
let proposalBoxes = [];
let prevBoxes = [];
let selectedBox = -1;
let imgObj = new Image();
let scale = 1;
let canvas = document.getElementById('canvas');
let ctx = canvas.getContext('2d');

let dragMode = null; // 'draw' | 'move' | 'resize'
let dragStart = null;
let dragOrig = null;
let resizeCorner = null;
let mousePos = null;

async function init() {
  const res = await fetch('/api/list');
  const data = await res.json();
  allItems = data.items;
  updateStats();
  applyFilter(false);
  const firstTodo = filtered.findIndex(x => !x.reviewed);
  loadItem(firstTodo >= 0 ? firstTodo : 0);
}

function updateStats() {
  let reviewed = 0, lionImgs = 0, leoImgs = 0, emptyImgs = 0, lionBoxes = 0, leoBoxes = 0;
  for (const it of allItems) {
    if (it.reviewed) reviewed++;
    if (it.reviewed && it.lion === 0 && it.leopard === 0) emptyImgs++;
    if (it.lion > 0) lionImgs++;
    if (it.leopard > 0) leoImgs++;
    lionBoxes += it.lion;
    leoBoxes += it.leopard;
  }
  document.getElementById('statsBar').innerHTML =
    `<span>Images: <b>${allItems.length}</b> (&lt;1000)</span>` +
    `<span>Reviewed: <b>${reviewed}/${allItems.length}</b></span>` +
    `<span>Lion boxes: <b style="color:#f59e0b">${lionBoxes}</b> (${lionImgs} imgs)</span>` +
    `<span>Leopard boxes: <b style="color:#06b6d4">${leoBoxes}</b> (${leoImgs} imgs)</span>` +
    `<span>Empty BG: <b>${emptyImgs}</b></span>`;
}

function applyFilter(reload=true) {
  const f = document.getElementById('filterSel').value;
  filtered = allItems.filter(it => {
    if (f === 'unlabeled') return !it.reviewed;
    if (f === 'train' || f === 'val' || f === 'test') return it.split === f;
    if (f === 'empty') return it.reviewed && it.lion === 0 && it.leopard === 0;
    if (f === 'empty_proposal') return it.reviewed && it.lion === 0 && it.leopard === 0 && it.has_proposal;
    return true;
  });
  document.getElementById('listCount').textContent = filtered.length;
  renderFileList();
  if (reload && filtered.length > 0) loadItem(0);
}

function renderFileList() {
  const el = document.getElementById('fileList');
  el.innerHTML = '';
  filtered.forEach((it, idx) => {
    const div = document.createElement('div');
    div.className = 'fileitem' + (idx === curIdx ? ' selected' : '');
    let badge = '<span class="badge todo">todo</span>';
    if (it.reviewed) {
      const cnt = it.lion + it.leopard;
      badge = cnt > 0
        ? `<span class="badge done">${it.lion}L/${it.leopard}P</span>`
        : '<span class="badge empty">empty</span>';
    } else if (it.has_draft) {
      badge = '<span class="badge draft">draft</span>';
    }
    div.innerHTML = `<span>${it.split}/${it.stem}</span>${badge}`;
    div.onclick = () => saveCurrent().then(() => loadItem(idx));
    el.appendChild(div);
  });
}

function setClass(c) {
  activeClass = c;
  document.getElementById('btnLion').className = c === 0 ? 'active-lion' : '';
  document.getElementById('btnLeopard').className = c === 1 ? 'active-leopard' : '';
  if (selectedBox >= 0 && boxes[selectedBox]) {
    boxes[selectedBox].cls = c;
    renderBoxList();
    draw();
  }
}

async function loadItem(idx) {
  if (filtered.length === 0) return;
  curIdx = Math.max(0, Math.min(idx, filtered.length - 1));
  const it = filtered[curIdx];
  selectedBox = -1;
  const res = await fetch(`/api/labels?split=${encodeURIComponent(it.split)}&stem=${encodeURIComponent(it.stem)}`);
  const data = await res.json();
  boxes = data.boxes || [];
  proposalBoxes = data.proposal_boxes || [];
  if (document.getElementById('filterSel').value === 'empty_proposal' && boxes.length === 0 && proposalBoxes.length > 0) {
    boxes = proposalBoxes.map(b => ({...b}));
  }
  imgObj = new Image();
  imgObj.onload = () => {
    fitCanvas();
    draw();
  };
  imgObj.src = `/api/image?split=${encodeURIComponent(it.split)}&file=${encodeURIComponent(it.image_file)}`;
  renderFileList();
  renderBoxList();
  setClass(activeClass);
  const selEl = document.querySelector('.fileitem.selected');
  if (selEl) selEl.scrollIntoView({ block: 'nearest' });
}

function fitCanvas() {
  const stage = document.getElementById('stage');
  const maxW = stage.clientWidth - 24;
  const maxH = stage.clientHeight - 24;
  scale = Math.min(maxW / imgObj.width, maxH / imgObj.height, 1.5);
  canvas.width = Math.round(imgObj.width * scale);
  canvas.height = Math.round(imgObj.height * scale);
}
window.addEventListener('resize', () => { if (imgObj.width) { fitCanvas(); draw(); } });

function toPx(b) {
  const x = (b.cx - b.w / 2) * canvas.width;
  const y = (b.cy - b.h / 2) * canvas.height;
  const w = b.w * canvas.width;
  const h = b.h * canvas.height;
  return { x, y, w, h };
}

function fromPx(x, y, w, h, cls) {
  const x1 = Math.max(0, Math.min(x, x + w));
  const y1 = Math.max(0, Math.min(y, y + h));
  const x2 = Math.min(canvas.width, Math.max(x, x + w));
  const y2 = Math.min(canvas.height, Math.max(y, y + h));
  const bw = (x2 - x1) / canvas.width;
  const bh = (y2 - y1) / canvas.height;
  return { cls, cx: (x1 / canvas.width) + bw / 2, cy: (y1 / canvas.height) + bh / 2, w: bw, h: bh };
}

function draw() {
  if (!imgObj.width) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(imgObj, 0, 0, canvas.width, canvas.height);

  boxes.forEach((b, i) => {
    const p = toPx(b);
    const col = COLORS[b.cls];
    ctx.strokeStyle = col;
    ctx.lineWidth = i === selectedBox ? 3 : 2;
    ctx.strokeRect(p.x, p.y, p.w, p.h);
    ctx.fillStyle = col + '28';
    ctx.fillRect(p.x, p.y, p.w, p.h);

    ctx.fillStyle = col;
    const label = `${NAMES[b.cls]}`;
    ctx.font = 'bold 12px sans-serif';
    const tw = ctx.measureText(label).width + 8;
    ctx.fillRect(p.x, Math.max(0, p.y - 18), tw, 18);
    ctx.fillStyle = '#000';
    ctx.fillText(label, p.x + 4, Math.max(13, p.y - 5));

    if (i === selectedBox) {
      ctx.fillStyle = '#fff';
      for (const [hx, hy] of [[p.x,p.y],[p.x+p.w,p.y],[p.x,p.y+p.h],[p.x+p.w,p.y+p.h]]) {
        ctx.fillRect(hx - 4, hy - 4, 8, 8);
      }
    }
  });

  if (mousePos && !dragMode) {
    ctx.strokeStyle = 'rgba(255,255,255,0.28)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(mousePos.x, 0); ctx.lineTo(mousePos.x, canvas.height);
    ctx.moveTo(0, mousePos.y); ctx.lineTo(canvas.width, mousePos.y);
    ctx.stroke();
  }
}

function renderBoxList() {
  document.getElementById('boxCount').textContent = boxes.length;
  const el = document.getElementById('boxList');
  el.innerHTML = '';
  boxes.forEach((b, i) => {
    const row = document.createElement('div');
    row.className = 'boxrow' + (i === selectedBox ? ' selected' : '');
    row.innerHTML = `<span style="color:${COLORS[b.cls]}">#${i+1} ${NAMES[b.cls]}</span>` +
      `<span>${(b.w*100).toFixed(0)}x${(b.h*100).toFixed(0)}%</span>`;
    row.onclick = () => { selectedBox = i; renderBoxList(); draw(); };
    el.appendChild(row);
  });
}

function getMouse(e) {
  const r = canvas.getBoundingClientRect();
  return { x: (e.clientX - r.left) * (canvas.width / r.width), y: (e.clientY - r.top) * (canvas.height / r.height) };
}

function hitHandle(p, m) {
  const pts = { nw:[p.x,p.y], ne:[p.x+p.w,p.y], sw:[p.x,p.y+p.h], se:[p.x+p.w,p.y+p.h] };
  for (const [k, [hx, hy]] of Object.entries(pts)) {
    if (Math.abs(m.x - hx) <= 7 && Math.abs(m.y - hy) <= 7) return k;
  }
  return null;
}

canvas.addEventListener('mousedown', e => {
  const m = getMouse(e);
  if (selectedBox >= 0) {
    const h = hitHandle(toPx(boxes[selectedBox]), m);
    if (h) {
      dragMode = 'resize';
      resizeCorner = h;
      dragStart = m;
      dragOrig = toPx(boxes[selectedBox]);
      return;
    }
  }
  for (let i = boxes.length - 1; i >= 0; i--) {
    const p = toPx(boxes[i]);
    if (m.x >= p.x && m.x <= p.x + p.w && m.y >= p.y && m.y <= p.y + p.h) {
      selectedBox = i;
      dragMode = 'move';
      dragStart = m;
      dragOrig = p;
      renderBoxList();
      draw();
      return;
    }
  }
  selectedBox = -1;
  dragMode = 'draw';
  dragStart = m;
  boxes.push(fromPx(m.x, m.y, 1, 1, activeClass));
  selectedBox = boxes.length - 1;
});

canvas.addEventListener('mousemove', e => {
  const m = getMouse(e);
  mousePos = m;
  if (!dragMode) { draw(); return; }
  if (dragMode === 'draw') {
    boxes[selectedBox] = fromPx(dragStart.x, dragStart.y, m.x - dragStart.x, m.y - dragStart.y, activeClass);
  } else if (dragMode === 'move') {
    const dx = m.x - dragStart.x, dy = m.y - dragStart.y;
    const nx = Math.max(0, Math.min(canvas.width - dragOrig.w, dragOrig.x + dx));
    const ny = Math.max(0, Math.min(canvas.height - dragOrig.h, dragOrig.y + dy));
    boxes[selectedBox] = fromPx(nx, ny, dragOrig.w, dragOrig.h, boxes[selectedBox].cls);
  } else if (dragMode === 'resize') {
    let x1 = dragOrig.x, y1 = dragOrig.y, x2 = dragOrig.x + dragOrig.w, y2 = dragOrig.y + dragOrig.h;
    if (resizeCorner.includes('w')) x1 = m.x;
    if (resizeCorner.includes('e')) x2 = m.x;
    if (resizeCorner.includes('n')) y1 = m.y;
    if (resizeCorner.includes('s')) y2 = m.y;
    boxes[selectedBox] = fromPx(x1, y1, x2 - x1, y2 - y1, boxes[selectedBox].cls);
  }
  renderBoxList();
  draw();
});

window.addEventListener('mouseup', () => {
  if (dragMode === 'draw' && selectedBox >= 0) {
    const b = boxes[selectedBox];
    if (b.w * canvas.width < 6 || b.h * canvas.height < 6) {
      boxes.splice(selectedBox, 1);
      selectedBox = -1;
    }
    renderBoxList();
  }
  dragMode = null;
  draw();
});

async function saveCurrent() {
  if (filtered.length === 0) return;
  const it = filtered[curIdx];
  prevBoxes = boxes.map(b => ({...b}));
  await fetch('/api/labels', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ split: it.split, stem: it.stem, boxes })
  });
  it.reviewed = true;
  it.lion = boxes.filter(b => b.cls === 0).length;
  it.leopard = boxes.filter(b => b.cls === 1).length;
  updateStats();
  renderFileList();
}

async function saveAndNext() { await saveCurrent(); if (curIdx + 1 < filtered.length) loadItem(curIdx + 1); }
async function prevImg() { await saveCurrent(); if (curIdx - 1 >= 0) loadItem(curIdx - 1); }
async function nextImg() { await saveAndNext(); }
async function markEmptyAndNext() { boxes = []; selectedBox = -1; await saveAndNext(); }
function copyPrevBoxes() { if (prevBoxes.length) { boxes = prevBoxes.map(b => ({...b})); selectedBox = 0; renderBoxList(); draw(); } }
function loadProposal() { if (proposalBoxes.length) { boxes = proposalBoxes.map(b => ({...b})); selectedBox = 0; renderBoxList(); draw(); } }
function deleteSelected() { if (selectedBox >= 0) { boxes.splice(selectedBox, 1); selectedBox = -1; renderBoxList(); draw(); } }
function clearAllBoxes() { boxes = []; selectedBox = -1; renderBoxList(); draw(); }
async function jumpNextUnlabeled() {
  await saveCurrent();
  const idx = filtered.findIndex((x, i) => i > curIdx && !x.reviewed);
  const wrap = idx >= 0 ? idx : filtered.findIndex(x => !x.reviewed);
  if (wrap >= 0) loadItem(wrap);
}

window.addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  if (e.key === '1') setClass(0);
  else if (e.key === '2') setClass(1);
  else if (e.key === 'd' || e.key === 'D' || e.key === 'ArrowRight') saveAndNext();
  else if (e.key === 'a' || e.key === 'A' || e.key === 'ArrowLeft') prevImg();
  else if (e.key === 'c' || e.key === 'C') copyPrevBoxes();
  else if (e.key === 'p' || e.key === 'P') loadProposal();
  else if (e.key === 'b' || e.key === 'B') markEmptyAndNext();
  else if (e.key === 'u' || e.key === 'U') jumpNextUnlabeled();
  else if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); deleteSelected(); }
});

init();
</script>
</body>
</html>
"""


def scan_items():
    items = []
    for split in ("train", "val", "test"):
        img_dir = DATASET_DIR / "images" / split
        lbl_dir = DATASET_DIR / "labels" / split
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("*.jpg")):
            stem = img_path.stem
            lbl_path = lbl_dir / f"{stem}.txt"
            draft_path = DATASET_DIR / "draft_labels" / split / f"{stem}.txt"
            reviewed = lbl_path.exists()
            lion = 0
            leopard = 0
            if reviewed:
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls = int(parts[0])
                        if cls == 0:
                            lion += 1
                        elif cls == 1:
                            leopard += 1
            draft_text = draft_path.read_text(encoding="utf-8") if draft_path.exists() else ""
            has_proposal = any(len(ln.strip().split()) == 5 for ln in draft_text.splitlines())
            items.append(
                {
                    "split": split,
                    "stem": stem,
                    "image_file": img_path.name,
                    "reviewed": reviewed,
                    "has_draft": draft_path.exists(),
                    "has_proposal": has_proposal,
                    "lion": lion,
                    "leopard": leopard,
                }
            )
    return items


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, obj, status=200):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/list":
            self._send_json({"items": scan_items()})
            return

        if parsed.path == "/api/image":
            qs = parse_qs(parsed.query)
            split = qs.get("split", [""])[0]
            fname = qs.get("file", [""])[0]
            target = (DATASET_DIR / "images" / split / fname).resolve()
            if split not in ("train", "val", "test") or not target.exists():
                self.send_error(404)
                return
            data = target.read_bytes()
            ctype = mimetypes.guess_type(str(target))[0] or "image/jpeg"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path == "/api/labels":
            qs = parse_qs(parsed.query)
            split = qs.get("split", [""])[0]
            stem = qs.get("stem", [""])[0]
            lbl_path = DATASET_DIR / "labels" / split / f"{stem}.txt"
            draft_path = DATASET_DIR / "draft_labels" / split / f"{stem}.txt"
            src_path = lbl_path if lbl_path.exists() else draft_path
            def parse_txt(path: Path):
                out = []
                if path.exists():
                    for line in path.read_text(encoding="utf-8").splitlines():
                        p = line.strip().split()
                        if len(p) == 5:
                            out.append(
                                {
                                    "cls": int(p[0]),
                                    "cx": float(p[1]),
                                    "cy": float(p[2]),
                                    "w": float(p[3]),
                                    "h": float(p[4]),
                                }
                            )
                return out

            src_path = lbl_path if lbl_path.exists() else draft_path
            boxes = parse_txt(src_path)
            proposal_boxes = parse_txt(draft_path)
            self._send_json(
                {
                    "boxes": boxes,
                    "proposal_boxes": proposal_boxes,
                    "is_draft": (not lbl_path.exists() and draft_path.exists()),
                }
            )
            return

        self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/labels":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            split = body["split"]
            stem = body["stem"]
            if split not in ("train", "val", "test"):
                self.send_error(400)
                return
            lbl_dir = DATASET_DIR / "labels" / split
            lbl_dir.mkdir(parents=True, exist_ok=True)
            lbl_path = lbl_dir / f"{stem}.txt"
            lines = []
            for b in body.get("boxes", []):
                cls = int(b["cls"])
                cx = max(0.0, min(1.0, float(b["cx"])))
                cy = max(0.0, min(1.0, float(b["cy"])))
                w = max(0.001, min(1.0, float(b["w"])))
                h = max(0.001, min(1.0, float(b["h"])))
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            self._send_json({"ok": True, "count": len(lines)})
            return

        self.send_error(404)


if __name__ == "__main__":
    print(f"YOLO Annotator running at http://127.0.0.1:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
