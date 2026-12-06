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
//   edit_nonce             : 編集の識別子（trigger edit に付けて返す）
//
// Python へ返す値:
//   trigger select … クリックしたボックスの id（何もない場所は ""）
//   trigger edit   … edit モードでドラッグを離したときの {nonce, cx, cy, l, w, yaw}
//
// edit モードの操作: 内側ドラッグ: 移動 / 回転ハンドル（前方の丸）: 回転（Shift: 5 度刻み）/
//   辺のハンドル: 反対側の辺を固定して長さ・幅を変える / Esc: ドラッグ中の変更を取り消す
//
// 画面座標: sx = (x - ox) * s, sy = (oy - y) * s（x が右、y が上）

const CLICK_SLOP_PX = 4;
const MIN_SCALE = 0.5, MAX_SCALE = 200;   // [px/m]
const BG = "#ffffff", GRID = "#e6e6e6", AXIS_TEXT = "#999";
const HANDLE_PX = 9;          // 辺のハンドル（正方形）の一辺
const HANDLE_HIT_PX = 9;      // ハンドルの当たり判定の半径
const ROT_OFFSET_PX = 26;     // 回転ハンドルを前面の中点からどれだけ離すか
const MIN_SIZE_M = 0.05;
const YAW_SNAP_RAD = Math.PI / 36;  // Shift で 5 度刻み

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

  // ドロップ後は、Python から新しい edit_box が届くまで手元の値で描く（元の位置へ一瞬戻さない）
  if (S.dropped && (S.dropped.nonce !== data.edit_nonce
                    || S.dropped.base !== JSON.stringify(data.edit_box))) {
    S.dropped = null;
  }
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

// 描画・操作に使う編集中のボックス（ドラッグ中・ドロップ直後は手元の値）
function editBox(S) {
  if (!S.data.edit_box) return null;
  if (S.drag && S.drag.box) return S.drag.box;
  if (S.dropped) return S.dropped.box;
  return S.data.edit_box;
}

// 編集中のボックスのハンドル（画面座標）。辺: axis 0=長さ(u) / 1=幅(v)、sign=+1 は前・左
function handles(S, b) {
  const c = Math.cos(b.yaw), s = Math.sin(b.yaw);
  const at = (u, v) => toScreen(S, b.cx + u * c - v * s, b.cy + u * s + v * c);
  const edges = [
    { axis: 0, sign: 1, p: at(b.l / 2, 0) }, { axis: 0, sign: -1, p: at(-b.l / 2, 0) },
    { axis: 1, sign: 1, p: at(0, b.w / 2) }, { axis: 1, sign: -1, p: at(0, -b.w / 2) },
  ];
  // 回転ハンドルは前面の中点から、画面上で前方へ一定距離離す（拡大率によらず掴める）
  const front = edges[0].p;
  const rot = [front[0] + ROT_OFFSET_PX * c, front[1] - ROT_OFFSET_PX * s];
  return { edges, rot, front };
}

// 押した位置で始める操作: rotate / edge / move（ボックスの外は null = パン）
function editHit(S, b, px, py) {
  const h = handles(S, b);
  if (Math.hypot(px - h.rot[0], py - h.rot[1]) <= HANDLE_HIT_PX) return { kind: "rotate" };
  for (const e of h.edges) {
    if (Math.hypot(px - e.p[0], py - e.p[1]) <= HANDLE_HIT_PX) {
      return { kind: "edge", axis: e.axis, sign: e.sign };
    }
  }
  const [wx, wy] = toWorld(S, px, py);
  return insideBox(b, wx, wy) ? { kind: "move" } : null;
}

// ドラッグ開始時のボックス b0 と、開始・現在のポインタ（ワールド座標）から新しいボックスを作る
function applyEdit(op, b0, start, cur, shift) {
  const b = { ...b0 };
  if (op.kind === "move") {
    b.cx = b0.cx + (cur[0] - start[0]);
    b.cy = b0.cy + (cur[1] - start[1]);
  } else if (op.kind === "rotate") {
    const a0 = Math.atan2(start[1] - b0.cy, start[0] - b0.cx);
    const a1 = Math.atan2(cur[1] - b0.cy, cur[0] - b0.cx);
    let yaw = b0.yaw + (a1 - a0);
    if (shift) yaw = Math.round(yaw / YAW_SNAP_RAD) * YAW_SNAP_RAD;
    b.yaw = Math.atan2(Math.sin(yaw), Math.cos(yaw));
  } else if (op.kind === "edge") {
    // 反対側の辺を固定し、掴んだ辺をポインタの位置（その軸への射影）まで動かす
    const c = Math.cos(b0.yaw), s = Math.sin(b0.yaw);
    const axis = op.axis === 0 ? [c, s] : [-s, c];
    const half = (op.axis === 0 ? b0.l : b0.w) / 2;
    const proj = (cur[0] - b0.cx) * axis[0] + (cur[1] - b0.cy) * axis[1];
    const fixed = -op.sign * half;
    const len = Math.max(MIN_SIZE_M, op.sign * (proj - fixed));
    const mid = fixed + op.sign * len / 2;
    b.cx = b0.cx + mid * axis[0];
    b.cy = b0.cy + mid * axis[1];
    if (op.axis === 0) b.l = len; else b.w = len;
  }
  return b;
}

function sameBox(a, b) {
  return ["cx", "cy", "l", "w", "yaw"].every((k) => Math.abs(a[k] - b[k]) < 1e-9);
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
    const b = editBox(S);
    if (S.data.mode === "edit" && b && e.button === 0) {
      const op = editHit(S, b, px, py);
      if (op) {
        S.drag.op = op;
        S.drag.box0 = { ...b };
        S.drag.start = toWorld(S, px, py);
      }
    }
    canvas.setPointerCapture(e.pointerId);
  });

  canvas.addEventListener("pointermove", (e) => {
    const [px, py] = pointerPos(canvas, e);
    const d = S.drag;
    if (!d) {
      canvas.style.cursor = hoverCursor(S, px, py);
      return;
    }
    if (Math.hypot(px - d.sx, py - d.sy) >= CLICK_SLOP_PX) d.moved = true;
    if (d.op) {
      if (d.moved && !d.cancelled) {
        d.box = applyEdit(d.op, d.box0, d.start, toWorld(S, px, py), e.shiftKey);
        draw(S, canvas, root);
      }
      return;
    }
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
    if (d.op) {
      // 離した時点の値だけを Python へ返す（ドラッグ中は BEV だけを動かす）
      if (d.box && !d.cancelled && !sameBox(d.box, d.box0) && e.type === "pointerup") {
        S.dropped = { box: d.box, nonce: S.data.edit_nonce, base: JSON.stringify(S.data.edit_box) };
        S.setTriggerValue("edit", {
          nonce: S.data.edit_nonce, cx: d.box.cx, cy: d.box.cy,
          l: d.box.l, w: d.box.w, yaw: d.box.yaw,
        });
      }
      draw(S, canvas, root);
      return;
    }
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

  canvas.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && S.drag && S.drag.op) {
      e.preventDefault();
      S.drag.cancelled = true;
      S.drag.box = null;
      draw(S, canvas, root);
    }
  });
}

function hoverCursor(S, px, py) {
  const [wx, wy] = toWorld(S, px, py);
  if (S.data.mode === "select") return pickAt(S, wx, wy) ? "pointer" : "grab";
  const b = editBox(S);
  if (S.data.mode !== "edit" || !b) return "grab";
  const op = editHit(S, b, px, py);
  if (!op) return "grab";
  if (op.kind === "move") return "move";
  if (op.kind === "rotate") return "alias";
  // 辺の向き（画面上）に近い方のリサイズカーソル
  const yaw = b.yaw + (op.axis === 0 ? 0 : Math.PI / 2);
  const deg = ((-yaw * 180 / Math.PI) % 180 + 180) % 180;
  if (deg < 22.5 || deg >= 157.5) return "ew-resize";
  if (deg < 67.5) return "nwse-resize";
  if (deg < 112.5) return "ns-resize";
  return "nesw-resize";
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
  if (editing) {
    const eb = editBox(S);
    drawBox(S, ctx, eb, { width: 3.5, fill: 0.25, dashed: false, outline: true });
    if (d.mode === "edit") drawHandles(S, ctx, eb);
  }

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

function drawHandles(S, ctx, b) {
  const h = handles(S, b);
  ctx.save();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = "#000";
  ctx.beginPath();
  ctx.moveTo(h.front[0], h.front[1]);
  ctx.lineTo(h.rot[0], h.rot[1]);
  ctx.stroke();
  ctx.fillStyle = "#fff";
  ctx.beginPath();
  ctx.arc(h.rot[0], h.rot[1], 6, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  for (const e of h.edges) {
    ctx.fillRect(e.p[0] - HANDLE_PX / 2, e.p[1] - HANDLE_PX / 2, HANDLE_PX, HANDLE_PX);
    ctx.strokeRect(e.p[0] - HANDLE_PX / 2, e.p[1] - HANDLE_PX / 2, HANDLE_PX, HANDLE_PX);
  }
  ctx.restore();
}

function hexAlpha(hex, a) {
  const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex || "");
  if (!m) return `rgba(128,128,128,${a})`;
  return `rgba(${parseInt(m[1], 16)},${parseInt(m[2], 16)},${parseInt(m[3], 16)},${a})`;
}
