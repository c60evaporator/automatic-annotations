// BEV の点群・3D ボックス表示と選択（Streamlit Components v2）.
//
// data:
//   view_key   : 表示範囲を保つ単位（変わったら Fit し直す）
//   height     : キャンバスの高さ [px]
//   groups     : [{color, xy: [x0, y0, x1, y1, ...]}]（基準 ego 座標 [m]）
//   boxes      : [{id, cx, cy, w, l, yaw, color, text}]
//   fit_range  : [xmin, xmax, ymin, ymax]（Fit の範囲）
//   mode       : "select" | "view" | "edit"
//   selected_id / merge_id : 強調表示するボックス
//   edit_id / edit_box     : 編集中のボックス（edit_box の値で描き、他は薄くする）
//
// Python へ返す値: trigger select … クリックしたボックスの id（何もない場所は ""）
//
// 画面座標: sx = (x - ox) * s, sy = (oy - y) * s（x が右、y が上）

const CLICK_SLOP_PX = 4;
const MIN_SCALE = 0.5, MAX_SCALE = 200;   // [px/m]
const BG = "#ffffff", GRID = "#e6e6e6", AXIS_TEXT = "#999";

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;

  let root = parentElement.querySelector(".bev-root");
  if (!root) {
    root = document.createElement("div");
    root.className = "bev-root";
    root.innerHTML = `
      <canvas class="bev-canvas" tabindex="0"></canvas>
      <div class="bev-toolbar">
        <span class="bev-scale"></span>
        <button type="button" class="bev-fit" title="全体表示に戻す">Fit</button>
      </div>`;
    parentElement.appendChild(root);
  }
  const S = root.__bev || (root.__bev = { view: null, viewKey: null, drag: null, bound: false });
  S.data = data;
  S.setTriggerValue = setTriggerValue;
  const canvas = root.querySelector(".bev-canvas");

  if (S.viewKey !== data.view_key || !S.view) {
    S.viewKey = data.view_key;
    S.view = null;  // 描画時にキャンバスの大きさで Fit する
  }
  if (!S.bound) {
    S.bound = true;
    bindEvents(S, canvas, root);
  }
  draw(S, canvas, root);
}

// ── 座標変換 ──────────────────────────────────────────────────────────────

function cssSize(S, root) {
  return [Math.max(100, root.clientWidth || 600), S.data.height || 420];
}

function fitView(S, root) {
  const [w, h] = cssSize(S, root);
  const r = S.data.fit_range || [-30, 30, -20, 20];
  const xr = Math.max(1, r[1] - r[0]), yr = Math.max(1, r[3] - r[2]);
  const s = Math.min(MAX_SCALE, Math.max(MIN_SCALE, Math.min(w / xr, h / yr)));
  const cx = (r[0] + r[1]) / 2, cy = (r[2] + r[3]) / 2;
  S.view = { s, ox: cx - w / 2 / s, oy: cy + h / 2 / s };
}

function toScreen(S, x, y) {
  return [(x - S.view.ox) * S.view.s, (S.view.oy - y) * S.view.s];
}

function toWorld(S, px, py) {
  return [px / S.view.s + S.view.ox, S.view.oy - py / S.view.s];
}

function pointerPos(canvas, e) {
  const r = canvas.getBoundingClientRect();
  return [e.clientX - r.left, e.clientY - r.top];
}

function corners(b) {
  const c = Math.cos(b.yaw), s = Math.sin(b.yaw);
  const hl = b.l / 2, hw = b.w / 2;
  // 前左・前右・後右・後左（前面は 0-1）
  return [[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]].map(([u, v]) => [
    b.cx + u * c - v * s, b.cy + u * s + v * c,
  ]);
}

function insideBox(b, x, y) {
  const dx = x - b.cx, dy = y - b.cy;
  const c = Math.cos(b.yaw), s = Math.sin(b.yaw);
  const u = dx * c + dy * s, v = -dx * s + dy * c;
  return Math.abs(u) <= b.l / 2 && Math.abs(v) <= b.w / 2;
}

// クリック位置を含むボックスのうち面積が最小のもの（大きい箱に重なった小物体を選べるように）
function pickAt(S, x, y) {
  let best = null, bestArea = Infinity;
  for (const b of S.data.boxes || []) {
    if (!insideBox(b, x, y)) continue;
    const area = b.w * b.l;
    if (area < bestArea) { best = b; bestArea = area; }
  }
  return best;
}

// ── イベント ──────────────────────────────────────────────────────────────

function bindEvents(S, canvas, root) {
  root.querySelector(".bev-fit").addEventListener("click", () => {
    fitView(S, root);
    draw(S, canvas, root);
  });
  new ResizeObserver(() => draw(S, canvas, root)).observe(root);
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const [px, py] = pointerPos(canvas, e);
    const [wx, wy] = toWorld(S, px, py);
    S.view.s = Math.min(MAX_SCALE, Math.max(MIN_SCALE, S.view.s * Math.exp(-e.deltaY * 0.0015)));
    S.view.ox = wx - px / S.view.s;
    S.view.oy = wy + py / S.view.s;
    draw(S, canvas, root);
  }, { passive: false });

  canvas.addEventListener("pointerdown", (e) => {
    canvas.focus({ preventScroll: true });
    const [px, py] = pointerPos(canvas, e);
    S.drag = { sx: px, sy: py, view: { ...S.view }, moved: false, button: e.button };
    canvas.setPointerCapture(e.pointerId);
  });

  canvas.addEventListener("pointermove", (e) => {
    const [px, py] = pointerPos(canvas, e);
    const d = S.drag;
    if (!d) {
      const [wx, wy] = toWorld(S, px, py);
      canvas.style.cursor = S.data.mode === "select" && pickAt(S, wx, wy) ? "pointer" : "grab";
      return;
    }
    if (Math.hypot(px - d.sx, py - d.sy) >= CLICK_SLOP_PX) d.moved = true;
    if (d.moved) {
      S.view.ox = d.view.ox - (px - d.sx) / S.view.s;
      S.view.oy = d.view.oy + (py - d.sy) / S.view.s;
      canvas.style.cursor = "grabbing";
      draw(S, canvas, root);
    }
  });

  const endDrag = (e) => {
    const d = S.drag;
    S.drag = null;
    if (!d) return;
    try { canvas.releasePointerCapture(e.pointerId); } catch (_) { /* 解放済み */ }
    if (!d.moved && d.button === 0 && S.data.mode === "select") {
      const [px, py] = pointerPos(canvas, e);
      const [wx, wy] = toWorld(S, px, py);
      const hit = pickAt(S, wx, wy);
      // 選択解除は "" で送る（null は「イベントなし」と区別できないため）
      const id = hit ? hit.id : "";
      if (id !== (S.data.selected_id || "")) S.setTriggerValue("select", id);
    }
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
}

// ── 描画 ──────────────────────────────────────────────────────────────────

function gridStep(s) {
  // 目盛りの間隔が 60px 前後になるように 1, 2, 5 × 10^n から選ぶ
  const raw = 60 / s;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  for (const m of [1, 2, 5, 10]) if (m * p >= raw) return m * p;
  return 10 * p;
}

function draw(S, canvas, root) {
  const [w, h] = cssSize(S, root);
  if (!S.view) fitView(S, root);
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = w + "px";
    canvas.style.height = h + "px";
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = BG;
  ctx.fillRect(0, 0, w, h);

  // グリッド
  const step = gridStep(S.view.s);
  const [x0, y1] = toWorld(S, 0, 0), [x1, y0] = toWorld(S, w, h);
  ctx.strokeStyle = GRID;
  ctx.lineWidth = 1;
  ctx.fillStyle = AXIS_TEXT;
  ctx.font = "10px sans-serif";
  ctx.beginPath();
  for (let x = Math.ceil(x0 / step) * step; x <= x1; x += step) {
    const [sx] = toScreen(S, x, 0);
    ctx.moveTo(sx, 0); ctx.lineTo(sx, h);
    ctx.fillText(`${+x.toFixed(1)}`, sx + 2, h - 4);
  }
  for (let y = Math.ceil(y0 / step) * step; y <= y1; y += step) {
    const [, sy] = toScreen(S, 0, y);
    ctx.moveTo(0, sy); ctx.lineTo(w, sy);
    ctx.fillText(`${+y.toFixed(1)}`, 2, sy - 2);
  }
  ctx.stroke();

  // 点群
  const r = Math.max(1, Math.min(2.5, S.view.s / 12));
  for (const g of S.data.groups || []) {
    ctx.fillStyle = g.color;
    ctx.globalAlpha = 0.6;
    const xy = g.xy || [];
    for (let i = 0; i + 1 < xy.length; i += 2) {
      const [sx, sy] = toScreen(S, xy[i], xy[i + 1]);
      if (sx < -2 || sy < -2 || sx > w + 2 || sy > h + 2) continue;
      ctx.fillRect(sx - r / 2, sy - r / 2, r, r);
    }
  }
  ctx.globalAlpha = 1;

  // 自車（原点、前方へ短い矢印）
  const [ex, ey] = toScreen(S, 0, 0);
  ctx.strokeStyle = "#000";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(ex - 5, ey - 5); ctx.lineTo(ex + 5, ey + 5);
  ctx.moveTo(ex - 5, ey + 5); ctx.lineTo(ex + 5, ey - 5);
  ctx.moveTo(ex, ey); ctx.lineTo(ex + 16, ey);
  ctx.stroke();

  // ボックス（強調するものを最後に重ねる）
  const d = S.data;
  const editing = !!d.edit_box;
  const boxes = (d.boxes || []).filter((b) => !(editing && b.id === d.edit_id));
  const rank = (b) => (b.id === d.selected_id ? 2 : b.id === d.merge_id ? 1 : 0);
  boxes.sort((a, b) => rank(a) - rank(b));
  for (const b of boxes) {
    const sel = !editing && b.id === d.selected_id;
    const merge = !editing && b.id === d.merge_id;
    ctx.globalAlpha = editing ? 0.3 : 1;
    drawBox(S, ctx, b, { width: sel ? 3.5 : 2, fill: sel ? 0.25 : merge ? 0.12 : 0, dashed: merge, outline: sel || merge });
  }
  ctx.globalAlpha = 1;
  if (editing) drawBox(S, ctx, d.edit_box, { width: 3.5, fill: 0.25, dashed: false, outline: true });

  const scale = root.querySelector(".bev-scale");
  if (scale) scale.textContent = `grid ${+step.toFixed(2)} m`;
}

function drawBox(S, ctx, b, opt) {
  const pts = corners(b).map(([x, y]) => toScreen(S, x, y));
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
  if (opt.fill) {
    ctx.fillStyle = hexAlpha(b.color, opt.fill);
    ctx.fill();
  }
  if (opt.outline) {
    ctx.save();
    ctx.strokeStyle = "#000";
    ctx.lineWidth = opt.width + 2.5;
    if (opt.dashed) ctx.setLineDash([6, 4]);
    ctx.stroke();
    ctx.restore();
  }
  ctx.strokeStyle = b.color;
  ctx.lineWidth = opt.width;
  ctx.save();
  if (opt.dashed) ctx.setLineDash([6, 4]);
  ctx.stroke();
  ctx.restore();
  // 前方向（中心から前面の中点へ）
  const [cx, cy] = toScreen(S, b.cx, b.cy);
  const fx = (pts[0][0] + pts[1][0]) / 2, fy = (pts[0][1] + pts[1][1]) / 2;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(cx, cy); ctx.lineTo(fx, fy);
  ctx.stroke();
  if (b.text) {
    const top = pts.reduce((a, c) => (c[1] < a[1] ? c : a));
    ctx.font = "bold 11px sans-serif";
    ctx.fillStyle = b.color;
    ctx.fillText(b.text, top[0] + 2, top[1] - 3);
  }
}

function hexAlpha(hex, a) {
  const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex || "");
  if (!m) return `rgba(128,128,128,${a})`;
  return `rgba(${parseInt(m[1], 16)},${parseInt(m[2], 16)},${parseInt(m[3], 16)},${a})`;
}
