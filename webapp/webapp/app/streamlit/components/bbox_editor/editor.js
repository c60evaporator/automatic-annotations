// 2D バウンディングボックス編集コンポーネント（Streamlit Components v2）.
//
// data:
//   image / image_key : 画像の data URL と、その識別子（変わったときだけ読み直す）
//   width / height    : 元画像のピクセルサイズ（座標はすべてこの単位）
//   boxes             : [{id, xmin, ymin, xmax, ymax, label, color}]
//   mode              : "view"（操作なし）| "select"（クリックで選択）| "edit"
//   selected_id       : 選択中のボックス
//   edit_box          : edit モードで編集するボックス {xmin, ymin, xmax, ymax, label, color}
//   edit_id           : 編集中の既存ボックスの id（新規なら null。他のボックスと区別して描かないため）
//   nonce             : 編集セッションの識別子。変わったら edit_box で編集状態を作り直す
//   allow_redraw      : 何もない場所のドラッグでボックスを描き直せるか（Add 直後）
//
// Python へ返す値:
//   state  edit_box : 編集後の座標 {xmin, ymin, xmax, ymax, nonce}（マウスを離したときなど）
//   trigger select  : クリックで選んだボックスの id（何もない場所なら ""）
//   trigger action  : {type: "save" | "cancel", box, nonce}（Enter / Esc）
//
// ドラッグ中は Python に送らない。送るたびに再実行が走って操作にならないため。

const HANDLE_PX = 9;        // ハンドルの大きさ（画面ピクセル）
const HIT_PX = 8;           // ハンドルの当たり判定の半径
const MIN_BOX_PX = 4;       // ボックスの最小サイズ（画像ピクセル）
const MAX_ZOOM = 12;
const CLICK_SLOP_PX = 4;    // これ未満の移動はクリックとみなす
const COMMIT_DELAY_MS = 300; // キー操作の確定を送るまでの待ち

export default function (component) {
  const { data, parentElement, setStateValue, setTriggerValue } = component;

  let root = parentElement.querySelector(".bbe-root");
  if (!root) {
    root = document.createElement("div");
    root.className = "bbe-root";
    root.innerHTML = `
      <canvas class="bbe-canvas" tabindex="0"></canvas>
      <div class="bbe-toolbar">
        <span class="bbe-zoom">100%</span>
        <button type="button" class="bbe-fit" title="全体表示に戻す">Fit</button>
      </div>`;
    parentElement.appendChild(root);
  }
  const S = root.__bbe || (root.__bbe = {
    view: { z: 1, ox: 0, oy: 0 },
    img: null, imgKey: null,
    nonce: null, edit: null,
    drag: null, pointer: null, space: false,
    commitTimer: null, bound: false,
  });
  S.data = data;
  S.setStateValue = setStateValue;
  S.setTriggerValue = setTriggerValue;

  const canvas = root.querySelector(".bbe-canvas");

  // 画像の読み込み（変わったときだけ）。ズームも戻す
  if (S.imgKey !== data.image_key) {
    S.imgKey = data.image_key;
    S.view = { z: 1, ox: 0, oy: 0 };
    S.img = null;
    if (data.image) {
      const im = new Image();
      im.onload = () => { if (S.imgKey === data.image_key) { S.img = im; draw(S, canvas, root); } };
      im.src = data.image;
    }
  }

  // 編集状態。nonce が同じ間は手元の座標を保つ（再実行のたびに戻らないように）
  if (data.mode === "edit" && data.edit_box) {
    if (S.nonce !== data.nonce) {
      S.nonce = data.nonce;
      S.edit = pickBox(data.edit_box);
    }
    S.edit.label = data.edit_box.label;
    S.edit.color = data.edit_box.color;
  } else {
    S.nonce = null;
    S.edit = null;
  }

  if (!S.bound) {
    S.bound = true;
    bindEvents(S, canvas, root);
  }
  draw(S, canvas, root);
}

// ── 座標変換 ──────────────────────────────────────────────────────────────

function pickBox(b) {
  return { xmin: b.xmin, ymin: b.ymin, xmax: b.xmax, ymax: b.ymax, label: b.label, color: b.color };
}

function cssSize(S, root) {
  const w = Math.max(100, root.clientWidth || 800);
  const h = Math.round(w * S.data.height / S.data.width);
  return [w, h];
}

function scale(S, root) {
  const [w] = cssSize(S, root);
  return (w / S.data.width) * S.view.z;
}

function toScreen(S, root, x, y) {
  const s = scale(S, root);
  return [(x - S.view.ox) * s, (y - S.view.oy) * s];
}

function toImage(S, root, px, py) {
  const s = scale(S, root);
  return [px / s + S.view.ox, py / s + S.view.oy];
}

function clampView(S) {
  const W = S.data.width, H = S.data.height, z = S.view.z;
  S.view.ox = Math.min(Math.max(0, S.view.ox), W - W / z);
  S.view.oy = Math.min(Math.max(0, S.view.oy), H - H / z);
}

function clampBox(S, b) {
  const W = S.data.width, H = S.data.height;
  const xmin = Math.max(0, Math.min(b.xmin, b.xmax));
  const xmax = Math.min(W, Math.max(b.xmin, b.xmax));
  const ymin = Math.max(0, Math.min(b.ymin, b.ymax));
  const ymax = Math.min(H, Math.max(b.ymin, b.ymax));
  return { ...b, xmin: Math.round(xmin), ymin: Math.round(ymin), xmax: Math.round(xmax), ymax: Math.round(ymax) };
}

function pointerPos(canvas, e) {
  const r = canvas.getBoundingClientRect();
  return [e.clientX - r.left, e.clientY - r.top];
}

// ── 当たり判定 ────────────────────────────────────────────────────────────

function handlePoints(S, root, b) {
  const [x0, y0] = toScreen(S, root, b.xmin, b.ymin);
  const [x1, y1] = toScreen(S, root, b.xmax, b.ymax);
  const xm = (x0 + x1) / 2, ym = (y0 + y1) / 2;
  return {
    nw: [x0, y0], n: [xm, y0], ne: [x1, y0], e: [x1, ym],
    se: [x1, y1], s: [xm, y1], sw: [x0, y1], w: [x0, ym],
  };
}

function hitHandle(S, root, px, py) {
  if (!S.edit) return null;
  const pts = handlePoints(S, root, S.edit);
  for (const [name, [hx, hy]] of Object.entries(pts)) {
    if (Math.abs(px - hx) <= HIT_PX && Math.abs(py - hy) <= HIT_PX) return name;
  }
  return null;
}

function inside(b, x, y) {
  return x >= b.xmin && x <= b.xmax && y >= b.ymin && y <= b.ymax;
}

// クリック位置を含むボックスのうち面積が最小のもの（大きい箱に埋もれた小物体を選べるように）
function pickAt(S, x, y) {
  let best = null, bestArea = Infinity;
  for (const b of S.data.boxes || []) {
    if (!inside(b, x, y)) continue;
    const area = (b.xmax - b.xmin) * (b.ymax - b.ymin);
    if (area < bestArea) { best = b; bestArea = area; }
  }
  return best;
}

const CURSORS = {
  nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize",
  n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize",
};

// ── 確定値の送信 ──────────────────────────────────────────────────────────

function editPayload(S) {
  const b = clampBox(S, S.edit);
  return { xmin: b.xmin, ymin: b.ymin, xmax: b.xmax, ymax: b.ymax, nonce: S.nonce };
}

function commitEdit(S) {
  if (!S.edit) return;
  clearTimeout(S.commitTimer);
  S.commitTimer = null;
  S.setStateValue("edit_box", editPayload(S));
}

function scheduleCommit(S) {
  clearTimeout(S.commitTimer);
  S.commitTimer = setTimeout(() => commitEdit(S), COMMIT_DELAY_MS);
}

// ── イベント ──────────────────────────────────────────────────────────────

function bindEvents(S, canvas, root) {
  const fitBtn = root.querySelector(".bbe-fit");
  fitBtn.addEventListener("click", () => {
    S.view = { z: 1, ox: 0, oy: 0 };
    draw(S, canvas, root);
  });

  new ResizeObserver(() => draw(S, canvas, root)).observe(root);

  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("mouseenter", () => canvas.focus({ preventScroll: true }));

  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const [px, py] = pointerPos(canvas, e);
    const [ix, iy] = toImage(S, root, px, py);
    const z = Math.min(MAX_ZOOM, Math.max(1, S.view.z * Math.exp(-e.deltaY * 0.0015)));
    S.view.z = z;
    const s = scale(S, root);
    S.view.ox = ix - px / s;
    S.view.oy = iy - py / s;
    clampView(S);
    draw(S, canvas, root);
  }, { passive: false });

  canvas.addEventListener("pointerdown", (e) => {
    canvas.focus({ preventScroll: true });
    const [px, py] = pointerPos(canvas, e);
    const [ix, iy] = toImage(S, root, px, py);
    const mode = S.data.mode;
    let type;
    if (e.button === 2 || e.button === 1 || S.space) {
      type = "pan";
    } else if (mode === "edit" && S.edit) {
      const h = hitHandle(S, root, px, py);
      if (h) type = "resize:" + h;
      else if (inside(S.edit, ix, iy)) type = "move";
      else if (S.data.allow_redraw) type = "draw";
      else type = "pan";
    } else {
      type = "click";
    }
    S.drag = {
      type, sx: px, sy: py, ix, iy, moved: false,
      view: { ...S.view }, box: S.edit ? { ...S.edit } : null,
    };
    canvas.setPointerCapture(e.pointerId);
  });

  canvas.addEventListener("pointermove", (e) => {
    const [px, py] = pointerPos(canvas, e);
    S.pointer = [px, py];
    const d = S.drag;
    if (!d) {
      updateCursor(S, canvas, root, px, py);
      if (S.data.mode === "edit") draw(S, canvas, root);
      return;
    }
    if (Math.hypot(px - d.sx, py - d.sy) >= CLICK_SLOP_PX) d.moved = true;
    const [ix, iy] = toImage(S, root, px, py);
    const W = S.data.width, H = S.data.height;
    const cx = Math.min(W, Math.max(0, ix)), cy = Math.min(H, Math.max(0, iy));

    if (d.type === "pan" || (d.type === "click" && d.moved)) {
      d.type = "pan";
      const s = scale(S, root);
      S.view.ox = d.view.ox - (px - d.sx) / s;
      S.view.oy = d.view.oy - (py - d.sy) / s;
      clampView(S);
    } else if (d.type === "move") {
      const b = d.box;
      const w = b.xmax - b.xmin, h = b.ymax - b.ymin;
      let x0 = b.xmin + (ix - d.ix), y0 = b.ymin + (iy - d.iy);
      x0 = Math.min(Math.max(0, x0), W - w);
      y0 = Math.min(Math.max(0, y0), H - h);
      Object.assign(S.edit, { xmin: x0, ymin: y0, xmax: x0 + w, ymax: y0 + h });
    } else if (d.type.startsWith("resize:")) {
      const h = d.type.slice(7), b = { ...d.box };
      if (h.includes("w")) b.xmin = cx;
      if (h.includes("e")) b.xmax = cx;
      if (h.includes("n")) b.ymin = cy;
      if (h.includes("s")) b.ymax = cy;
      Object.assign(S.edit, b);
    } else if (d.type === "draw" && d.moved) {
      const x0 = Math.min(Math.max(0, d.ix), W), y0 = Math.min(Math.max(0, d.iy), H);
      Object.assign(S.edit, { xmin: x0, ymin: y0, xmax: cx, ymax: cy });
    }
    draw(S, canvas, root);
  });

  const endDrag = (e) => {
    const d = S.drag;
    S.drag = null;
    if (!d) return;
    try { canvas.releasePointerCapture(e.pointerId); } catch (_) { /* 既に解放済み */ }
    if (d.type === "click" && !d.moved && S.data.mode === "select") {
      const [px, py] = pointerPos(canvas, e);
      const [ix, iy] = toImage(S, root, px, py);
      const hit = pickAt(S, ix, iy);
      // 選択解除は "" で送る（null は「イベントなし」と区別できないため）
      const id = hit ? hit.id : "";
      if (id !== (S.data.selected_id || "")) S.setTriggerValue("select", id);
      return;
    }
    if (S.edit && (d.type === "move" || d.type.startsWith("resize:") || d.type === "draw")) {
      const b = clampBox(S, S.edit);
      if (b.xmax - b.xmin < MIN_BOX_PX || b.ymax - b.ymin < MIN_BOX_PX) {
        // 小さすぎる（クリックだけ・潰した）場合はドラッグ前に戻す
        Object.assign(S.edit, d.box);
      } else {
        Object.assign(S.edit, b);
        commitEdit(S);
      }
    }
    draw(S, canvas, root);
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("pointerleave", () => { S.pointer = null; if (!S.drag) draw(S, canvas, root); });

  canvas.addEventListener("keydown", (e) => {
    if (e.key === " ") { S.space = true; e.preventDefault(); return; }
    if (S.data.mode !== "edit" || !S.edit) return;
    const step = e.shiftKey ? 10 : 1;
    const moves = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
    if (moves[e.key]) {
      e.preventDefault();
      const [dx, dy] = moves[e.key];
      const W = S.data.width, H = S.data.height, b = S.edit;
      const w = b.xmax - b.xmin, h = b.ymax - b.ymin;
      const x0 = Math.min(Math.max(0, b.xmin + dx), W - w);
      const y0 = Math.min(Math.max(0, b.ymin + dy), H - h);
      Object.assign(b, { xmin: x0, ymin: y0, xmax: x0 + w, ymax: y0 + h });
      draw(S, canvas, root);
      scheduleCommit(S);
    } else if (e.key === "Enter") {
      e.preventDefault();
      clearTimeout(S.commitTimer);
      S.setTriggerValue("action", { type: "save", box: editPayload(S), nonce: S.nonce });
    } else if (e.key === "Escape") {
      e.preventDefault();
      clearTimeout(S.commitTimer);
      S.setTriggerValue("action", { type: "cancel", box: null, nonce: S.nonce });
    }
  });
  canvas.addEventListener("keyup", (e) => { if (e.key === " ") S.space = false; });
  canvas.addEventListener("blur", () => { S.space = false; });
}

function updateCursor(S, canvas, root, px, py) {
  let cursor = S.data.mode === "select" ? "pointer" : "grab";
  if (S.space) cursor = "grab";
  else if (S.data.mode === "edit" && S.edit) {
    const h = hitHandle(S, root, px, py);
    const [ix, iy] = toImage(S, root, px, py);
    if (h) cursor = CURSORS[h];
    else if (inside(S.edit, ix, iy)) cursor = "move";
    else cursor = S.data.allow_redraw ? "crosshair" : "grab";
  } else if (S.data.mode === "select") {
    const [ix, iy] = toImage(S, root, px, py);
    cursor = pickAt(S, ix, iy) ? "pointer" : "default";
  }
  canvas.style.cursor = cursor;
}

// ── 描画 ──────────────────────────────────────────────────────────────────

function draw(S, canvas, root) {
  const [w, h] = cssSize(S, root);
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = w + "px";
    canvas.style.height = h + "px";
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const W = S.data.width, H = S.data.height, z = S.view.z;
  if (S.img) {
    ctx.drawImage(S.img, S.view.ox, S.view.oy, W / z, H / z, 0, 0, w, h);
  } else {
    ctx.fillStyle = "#222";
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#aaa";
    ctx.font = "14px sans-serif";
    ctx.fillText(S.data.image ? "loading..." : "画像がありません", 12, 24);
  }

  const editing = S.data.mode === "edit" && S.edit;
  for (const b of S.data.boxes || []) {
    if (editing && S.data.edit_id && b.id === S.data.edit_id) continue;
    const selected = b.id && b.id === S.data.selected_id;
    ctx.globalAlpha = editing ? 0.35 : 1;
    strokeBox(S, root, ctx, b, b.color, selected ? 4 : 2);
    if (selected) labelText(S, root, ctx, b, b.color);
  }
  ctx.globalAlpha = 1;

  if (editing) {
    const b = S.edit;
    const [x0, y0] = toScreen(S, root, b.xmin, b.ymin);
    const [x1, y1] = toScreen(S, root, b.xmax, b.ymax);
    ctx.fillStyle = hexAlpha(b.color, 0.12);
    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    strokeBox(S, root, ctx, b, b.color, 2.5);
    labelText(S, root, ctx, b, b.color);
    for (const [hx, hy] of Object.values(handlePoints(S, root, b))) {
      ctx.fillStyle = "#fff";
      ctx.strokeStyle = b.color;
      ctx.lineWidth = 2;
      ctx.fillRect(hx - HANDLE_PX / 2, hy - HANDLE_PX / 2, HANDLE_PX, HANDLE_PX);
      ctx.strokeRect(hx - HANDLE_PX / 2, hy - HANDLE_PX / 2, HANDLE_PX, HANDLE_PX);
    }
    // 幅・高さ（画像ピクセル）
    const cb = clampBox(S, b);
    const size = `${cb.xmax - cb.xmin} × ${cb.ymax - cb.ymin}`;
    ctx.font = "12px sans-serif";
    const tw = ctx.measureText(size).width;
    ctx.fillStyle = "rgba(0,0,0,0.65)";
    ctx.fillRect(x1 - tw - 8, y1 + 4, tw + 8, 18);
    ctx.fillStyle = "#fff";
    ctx.fillText(size, x1 - tw - 4, y1 + 17);
    // 十字のガイド線（物体の端に合わせやすくする）
    if (S.pointer) {
      const [px, py] = S.pointer;
      ctx.save();
      ctx.strokeStyle = "rgba(255,255,255,0.7)";
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, py); ctx.lineTo(w, py);
      ctx.moveTo(px, 0); ctx.lineTo(px, h);
      ctx.stroke();
      ctx.restore();
    }
  }

  const zoom = root.querySelector(".bbe-zoom");
  if (zoom) zoom.textContent = `${Math.round(z * 100)}%`;
}

function strokeBox(S, root, ctx, b, color, width) {
  const [x0, y0] = toScreen(S, root, b.xmin, b.ymin);
  const [x1, y1] = toScreen(S, root, b.xmax, b.ymax);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
}

function labelText(S, root, ctx, b, color) {
  const [x0, y0] = toScreen(S, root, b.xmin, b.ymin);
  ctx.font = "bold 12px sans-serif";
  const tw = ctx.measureText(b.label).width;
  const y = y0 - 18 >= 0 ? y0 - 18 : y0 + 2;
  ctx.fillStyle = color;
  ctx.fillRect(x0, y, tw + 8, 16);
  ctx.fillStyle = "#fff";
  ctx.fillText(b.label, x0 + 4, y + 12);
}

function hexAlpha(hex, a) {
  const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex || "");
  if (!m) return `rgba(255,255,255,${a})`;
  return `rgba(${parseInt(m[1], 16)},${parseInt(m[2], 16)},${parseInt(m[3], 16)},${a})`;
}
