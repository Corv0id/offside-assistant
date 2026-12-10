"""Draggable landmark editor for the Gradio app (a gr.HTML custom component).

Every landmark is a handle on the frame. Drag one to move it; shift-drag moves all of them together; double-click
removes one; clicking empty space places the landmark chosen in the list (then the list advances to the next unused
one); arrow keys nudge the last handle by 0.5 px (shift: all). The pitch lines are re-projected live in the browser
from a least-squares homography of the current handles, so alignment is visual. On release the browser sends the
handles to Python (`input` event, `evt.points`), which runs the real calibration and the painted-line check.
"""

import base64

import cv2
import numpy as np

from pipeline.landmarks import LANDMARK_NAMES
from pipeline.pitch import CONFIG, VERTICES_M
from pipeline.types import Keypoints

KP_SHOW_THRESHOLD = 0.5


def editor_value(frame: np.ndarray | None, kps: Keypoints | None, outliers: list[int] | None = None) -> dict:
    """Editor state: the frame (JPEG data URI), its size, the handles {index: [x, y]}, the pitch model and the
    handles the last calibration rejected as outliers (drawn red)."""
    if frame is None:
        return {}
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    points = {}
    if kps is not None:
        points = {str(i): [round(float(x), 2), round(float(y), 2)]
                  for i, (x, y) in enumerate(kps.xy) if kps.conf[i] >= KP_SHOW_THRESHOLD}
    return {
        "img": "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode(),
        "w": int(frame.shape[1]),
        "h": int(frame.shape[0]),
        "points": points,
        "verts": VERTICES_M.round(3).tolist(),
        "edges": [[int(i) - 1, int(j) - 1] for i, j in CONFIG.edges],
        "names": list(LANDMARK_NAMES),
        "outliers": [str(i) for i in (outliers or [])],
    }


TEMPLATE = """
<div class="lm" tabindex="0">
  <div class="lm-bar">
    <label>click empty space to place: <select class="lm-sel"></select></label>
    <span class="lm-help">drag = move · shift+drag = move all · double-click = remove · arrows = nudge</span>
  </div>
  <div class="lm-stage"><img class="lm-img" draggable="false"/><svg class="lm-svg"></svg></div>
  <div class="lm-empty">Load a clip or an image first.</div>
</div>
"""

CSS = """
.lm { outline: none; }
.lm-bar { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 6px; font-size: 14px; }
.lm-help { opacity: 0.7; }
.lm-stage { position: relative; width: 100%; line-height: 0; user-select: none; touch-action: none; }
.lm-img { width: 100%; height: auto; display: block; }
.lm-svg { position: absolute; inset: 0; width: 100%; height: 100%; cursor: crosshair; overflow: hidden; }
.lm-svg .h { cursor: grab; }
.lm-svg line { stroke: #ff00ff; stroke-opacity: 0.85; pointer-events: none; }
.lm-svg circle { fill: #ffd400; stroke: #000; }
.lm-svg circle.active { fill: #00e5ff; }
.lm-svg circle.out { fill: #ff3030; }
.lm-sel { color: #111; background: #fff; padding: 2px 4px; border-radius: 4px; }
.lm-svg text { fill: #ffd400; stroke: #000; paint-order: stroke; pointer-events: none; font-family: sans-serif; font-weight: 700; }
"""

JS = r"""
const SVGNS = 'http://www.w3.org/2000/svg';
let st = null, pts = {}, drag = null, active = null;
const q = (s) => element.querySelector(s);

function solve(A, b) {               // Gaussian elimination with partial pivoting, A n x n
  const n = b.length;
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    if (Math.abs(A[p][c]) < 1e-12) return null;
    [A[c], A[p]] = [A[p], A[c]]; [b[c], b[p]] = [b[p], b[c]];
    for (let r = c + 1; r < n; r++) {
      const f = A[r][c] / A[c][c];
      for (let k = c; k < n; k++) A[r][k] -= f * A[c][k];
      b[r] -= f * b[c];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = b[r];
    for (let k = r + 1; k < n; k++) s -= A[r][k] * x[k];
    x[r] = s / A[r][r];
  }
  return x;
}

function homography() {             // pitch metres -> image pixels, least squares with h33 = 1
  const ids = Object.keys(pts);
  if (ids.length < 4) return null;
  const sp = 1 / 100, si = 1 / st.w;  // scale both sides to ~[0, 1] for conditioning
  const AtA = Array.from({length: 8}, () => new Array(8).fill(0)), Atb = new Array(8).fill(0);
  for (const i of ids) {
    const X = st.verts[i][0] * sp, Y = st.verts[i][1] * sp, u = pts[i][0] * si, v = pts[i][1] * si;
    for (const [row, rhs] of [[[X, Y, 1, 0, 0, 0, -u * X, -u * Y], u], [[0, 0, 0, X, Y, 1, -v * X, -v * Y], v]]) {
      for (let a = 0; a < 8; a++) { Atb[a] += row[a] * rhs; for (let c = 0; c < 8; c++) AtA[a][c] += row[a] * row[c]; }
    }
  }
  const h = solve(AtA, Atb);
  if (!h) return null;
  return {h, sp, si};
}

function project(H, p) {
  const X = p[0] * H.sp, Y = p[1] * H.sp, h = H.h;
  const w = h[6] * X + h[7] * Y + 1;
  if (w <= 1e-6) return null;
  return [(h[0] * X + h[1] * Y + h[2]) / w / H.si, (h[3] * X + h[4] * Y + h[5]) / w / H.si];
}

function el(tag, attrs) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  return e;
}

function draw() {
  const svg = q('.lm-svg');
  if (!svg || !st) return;
  svg.setAttribute('viewBox', `0 0 ${st.w} ${st.h}`);
  svg.setAttribute('preserveAspectRatio', 'none');
  svg.replaceChildren();
  const r = Math.max(4, st.w / 160), lw = Math.max(1.5, st.w / 600);
  const H = homography();
  if (H) for (const [a, b] of st.edges) {
    const p = project(H, st.verts[a]), q2 = project(H, st.verts[b]);
    if (p && q2) svg.appendChild(el('line', {x1: p[0], y1: p[1], x2: q2[0], y2: q2[1], 'stroke-width': lw}));
  }
  for (const i of Object.keys(pts)) {
    const [x, y] = pts[i];
    const g = el('g', {class: 'h', 'data-i': i});
    const cls = (st.outliers || []).includes(i) ? 'out' : i === active ? 'active' : '';
    g.appendChild(el('circle', {cx: x, cy: y, r: r, 'stroke-width': lw, class: cls}));
    const t = el('text', {x: x + r * 1.2, y: y - r * 1.2, 'font-size': r * 2.6, 'stroke-width': lw * 1.5});
    t.textContent = i;
    g.appendChild(t);
    svg.appendChild(g);
  }
}

function fillSelect() {
  const sel = q('.lm-sel');
  if (!sel || !st) return;
  const keep = sel.value;
  sel.replaceChildren(...st.names.map((n, i) => new Option(`${i} · ${n}`, String(i))));
  sel.value = keep && st.names[keep] ? keep : nextFree(8);
}

function nextFree(from) {
  for (let k = 0; k < st.names.length; k++) {
    const i = String((Number(from) + k) % st.names.length);
    if (!(i in pts)) return i;
  }
  return String(from);
}

let pending = false;
function load() {
  if (drag) { pending = true; return; }   // never reset the handles under the pointer; reload on release
  st = props.value && props.value.img ? props.value : null;
  q('.lm-empty').style.display = st ? 'none' : '';
  q('.lm-stage').style.display = st ? '' : 'none';
  q('.lm-bar').style.display = st ? '' : 'none';
  if (!st) return;
  pts = JSON.parse(JSON.stringify(st.points || {}));
  const img = q('.lm-img');
  if (img.getAttribute('src') !== st.img) img.src = st.img;
  fillSelect();
  draw();
}

function toImg(e) {
  const svg = q('.lm-svg');
  const pt = svg.createSVGPoint();
  pt.x = e.clientX; pt.y = e.clientY;
  const p = pt.matrixTransform(svg.getScreenCTM().inverse());
  return [Math.min(Math.max(p.x, 0), st.w - 1), Math.min(Math.max(p.y, 0), st.h - 1)];
}

function send() { trigger('input', {points: pts}); }

element.addEventListener('pointerdown', (e) => {
  if (!st || !e.target.closest('.lm-svg') || e.button !== 0) return;
  const p = toImg(e);
  const g = e.target.closest('[data-i]');
  if (g) {
    active = g.dataset.i;
    drag = {i: active, all: e.shiftKey, last: p, moved: false};
    q('.lm-svg').setPointerCapture(e.pointerId);
  } else {
    const sel = q('.lm-sel');
    active = sel.value;
    pts[active] = p;
    sel.value = nextFree(Number(active) + 1);
    send();
  }
  e.preventDefault();
  element.focus();
  draw();
});

element.addEventListener('pointermove', (e) => {
  if (!drag) return;
  const p = toImg(e), dx = p[0] - drag.last[0], dy = p[1] - drag.last[1];
  drag.last = p; drag.moved = true;
  for (const i of drag.all ? Object.keys(pts) : [drag.i]) pts[i] = [pts[i][0] + dx, pts[i][1] + dy];
  draw();
});

element.addEventListener('pointerup', () => {
  const moved = drag && drag.moved;
  drag = null;
  if (pending) { pending = false; load(); }
  if (moved) send();
});

element.addEventListener('dblclick', (e) => {
  const g = e.target.closest('[data-i]');
  if (!g) return;
  delete pts[g.dataset.i];
  active = null;
  draw();
  send();
});

element.addEventListener('keydown', (e) => {
  const d = {ArrowLeft: [-0.5, 0], ArrowRight: [0.5, 0], ArrowUp: [0, -0.5], ArrowDown: [0, 0.5]}[e.key];
  if (!d || !st || active === null || !(active in pts)) return;
  for (const i of e.shiftKey ? Object.keys(pts) : [active]) pts[i] = [pts[i][0] + d[0], pts[i][1] + d[1]];
  e.preventDefault();
  draw();
  clearTimeout(element._nudge);
  element._nudge = setTimeout(send, 400);
});

watch('value', load);
load();
"""
