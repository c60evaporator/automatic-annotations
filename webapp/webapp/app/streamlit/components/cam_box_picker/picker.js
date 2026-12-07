// カメラ画像上の 3D ボックスの選択コンポーネント（Streamlit Components v2）.
//
// data:
//   image / image_key : 画像の data URL と識別子（変わったときだけ読み直す）
//   width / height    : 元画像のピクセルサイズ（頂点の座標はこの単位）
//   boxes             : [{id, corners: [[u,v]|null x8], depth, color, text}]
//   edges             : [[i, j] x12]
//   mode              : "select"（クリックで選択）| "view"
//   selected_id / merge_id / edit_id : 強調表示するボックス
//
// Python へ返す値: trigger select … クリックしたボックスの id（何もない場所は ""）
//
// 表示操作（Python には返さず、再実行や Sample 移動をまたいで保つ）:
//   ホイールでカーソル位置を中心に拡縮（等倍〜MAX_ZOOM 倍）、ドラッグでパン、ダブルクリックで等倍に戻す。
//   線の太さと文字の大きさは拡大しても画面上で変えない

const CLICK_SLOP_PX = 4;
const MAX_ZOOM = 8;
const WHEEL_ZOOM_RATE = 0.0015;

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;

  let root = parentElement.querySelector(".cbp-root");
  if (!root) {
    root = document.createElement("div");
    root.className = "cbp-root";
    root.innerHTML = `<canvas class="cbp-canvas"></canvas><div class="cbp-caption"></div>`;
    parentElement.appendChild(root);
  }
  const S = root.__cbp || (root.__cbp = { img: null, imgKey: null, bound: false, down: null, view: { z: 1, fx: 0, fy: 0 } });
  S.data = data;
  S.setTriggerValue = setTriggerValue;
  const canvas = root.querySelector(".cbp-canvas");
  root.querySelector(".cbp-caption").textContent = data.caption || "";

  if (S.imgKey !== data.image_key) {
    S.imgKey = data.image_key;
    S.img = null;
    if (data.image) {
      const im = new Image();
      im.onload = () => { if (S.imgKey === data.image_key) { S.img = im; draw(S, canvas, root); } };
      im.src = data.image;
    }
  }
  // 凸包は描画と当たり判定の両方で使う
  for (const b of data.boxes || []) b._hull = hull((b.corners || []).filter(Boolean));

  if (!S.bound) {
    S.bound = true;
    bindEvents(S, canvas, root);
  }
  draw(S, canvas, root);
}

// ── 幾何 ──────────────────────────────────────────────────────────────────

function hull(points) {
  const pts = points.map((p) => [p[0], p[1]]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (pts.length < 3) return pts;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [], upper = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

function insidePolygon(poly, x, y) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function cssSize(S, root) {
  const w = Math.max(100, root.clientWidth || 400);
  return [w, Math.round(w * S.data.height / S.data.width)];
}

// 表示の変換: 画面座標 = 画像座標 × scale + (ox, oy)。オフセットは表示幅・高さに対する比で持つ
// （列幅が変わっても同じ範囲を写すため）
function viewTransform(S, root) {
  const [w, h] = cssSize(S, root);
  const v = S.view;
  return { w, h, scale: (w / S.data.width) * v.z, ox: v.fx * w, oy: v.fy * h };
}

// 画像の外が見えないように、オフセットを [表示 − 拡大後の大きさ, 0] に収める
function clampView(v) {
  v.z = Math.min(MAX_ZOOM, Math.max(1, v.z));
  v.fx = Math.min(0, Math.max(1 - v.z, v.fx));
  v.fy = Math.min(0, Math.max(1 - v.z, v.fy));
}

function pointerToCanvas(canvas, e) {
  const r = canvas.getBoundingClientRect();
  return [e.clientX - r.left, e.clientY - r.top];
}

function pointerToImage(S, canvas, root, e) {
  const [cx, cy] = pointerToCanvas(canvas, e);
  const t = viewTransform(S, root);
  return [(cx - t.ox) / t.scale, (cy - t.oy) / t.scale];
}

// クリック位置を含むボックスのうち、カメラに最も近いもの
function pickAt(S, x, y) {
  let best = null;
  for (const b of S.data.boxes || []) {
    if (b._hull.length < 3 || !insidePolygon(b._hull, x, y)) continue;
    if (!best || b.depth < best.depth) best = b;
  }
  return best;
}

// ── イベント ──────────────────────────────────────────────────────────────

function bindEvents(S, canvas, root) {
  new ResizeObserver(() => draw(S, canvas, root)).observe(root);
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const [cx, cy] = pointerToCanvas(canvas, e);
    const [w, h] = cssSize(S, root);
    const v = S.view;
    const z = Math.min(MAX_ZOOM, Math.max(1, v.z * Math.exp(-e.deltaY * WHEEL_ZOOM_RATE)));
    if (z === v.z) return;
    // カーソルの下の画像の点が動かないようにオフセットを合わせる
    v.fx = cx / w - (cx / w - v.fx) * (z / v.z);
    v.fy = cy / h - (cy / h - v.fy) * (z / v.z);
    v.z = z;
    clampView(v);
    draw(S, canvas, root);
  }, { passive: false });
  canvas.addEventListener("dblclick", (e) => {
    e.preventDefault();
    S.view = { z: 1, fx: 0, fy: 0 };
    draw(S, canvas, root);
  });
  canvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    S.down = { x: e.clientX, y: e.clientY, fx: S.view.fx, fy: S.view.fy, dragging: false };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointerup", (e) => {
    const d = S.down;
    S.down = null;
    if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    if (!d || d.dragging || S.data.mode !== "select") { updateCursor(S, canvas, root, e); return; }
    if (Math.hypot(e.clientX - d.x, e.clientY - d.y) >= CLICK_SLOP_PX) return;
    const [x, y] = pointerToImage(S, canvas, root, e);
    const hit = pickAt(S, x, y);
    // 選択解除は "" で送る（null は「イベントなし」と区別できないため）
    const id = hit ? hit.id : "";
    if (id !== (S.data.selected_id || "")) S.setTriggerValue("select", id);
  });
  canvas.addEventListener("pointermove", (e) => {
    const d = S.down;
    if (d && S.view.z > 1) {
      if (!d.dragging && Math.hypot(e.clientX - d.x, e.clientY - d.y) >= CLICK_SLOP_PX) d.dragging = true;
      if (d.dragging) {
        const [w, h] = cssSize(S, root);
        S.view.fx = d.fx + (e.clientX - d.x) / w;
        S.view.fy = d.fy + (e.clientY - d.y) / h;
        clampView(S.view);
        canvas.style.cursor = "grabbing";
        draw(S, canvas, root);
        return;
      }
    }
    updateCursor(S, canvas, root, e);
  });
}

function updateCursor(S, canvas, root, e) {
  const [x, y] = pointerToImage(S, canvas, root, e);
  if (S.data.mode === "select" && pickAt(S, x, y)) canvas.style.cursor = "pointer";
  else canvas.style.cursor = S.view.z > 1 ? "grab" : "default";
}

// ── 描画 ──────────────────────────────────────────────────────────────────

function draw(S, canvas, root) {
  const t = viewTransform(S, root);
  const { w, h } = t;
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
  if (S.img) {
    ctx.drawImage(S.img, t.ox, t.oy, w * S.view.z, h * S.view.z);
  } else {
    ctx.fillStyle = "#222";
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#aaa";
    ctx.font = "13px sans-serif";
    ctx.fillText(S.data.image ? "loading..." : "画像がありません", 10, 20);
  }
  // 画像座標 → 画面座標（線と文字は画面座標で描くので、拡大しても太さが変わらない）
  const P = (p) => [p[0] * t.scale + t.ox, p[1] * t.scale + t.oy];
  const d = S.data;
  const editing = !!d.edit_id;
  const lw = d.line_width || 2.5;

  // 強調するものを最後に描いて上に重ねる
  const rank = (b) => (b.id === d.edit_id ? 3 : b.id === d.selected_id ? 2 : b.id === d.merge_id ? 1 : 0);
  const boxes = [...(d.boxes || [])].sort((a, b) => rank(a) - rank(b));
  for (const b of boxes) {
    const isEdit = editing && b.id === d.edit_id;
    const isSel = !editing && b.id === d.selected_id;
    const isMerge = !editing && b.id === d.merge_id;
    ctx.globalAlpha = editing && !isEdit ? 0.3 : 1;
    if ((isSel || isMerge || isEdit) && b._hull.length >= 3) {
      ctx.beginPath();
      b._hull.forEach((p, i) => (i ? ctx.lineTo(...P(p)) : ctx.moveTo(...P(p))));
      ctx.closePath();
      ctx.fillStyle = hexAlpha(b.color, isMerge ? 0.12 : 0.22);
      ctx.fill();
      ctx.save();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.5;
      if (isMerge) ctx.setLineDash([6, 4]);
      ctx.stroke();
      ctx.restore();
    }
    ctx.strokeStyle = b.color;
    ctx.lineWidth = isSel || isEdit ? lw * 1.8 : lw;
    ctx.beginPath();
    for (const [i, j] of d.edges) {
      const p = b.corners[i], q = b.corners[j];
      if (!p || !q) continue;
      ctx.moveTo(...P(p));
      ctx.lineTo(...P(q));
    }
    ctx.stroke();
    if (b.text) {
      const vis = b.corners.filter(Boolean);
      if (vis.length) {
        const [tx, ty] = P(vis.reduce((a, c) => (c[1] < a[1] ? c : a)));
        ctx.font = "bold 12px sans-serif";
        ctx.lineWidth = 3;
        ctx.strokeStyle = "rgba(0,0,0,0.8)";
        const y = ty - 4 < 12 ? ty + 14 : ty - 4;
        ctx.strokeText(b.text, tx, y);
        ctx.fillStyle = b.color;
        ctx.fillText(b.text, tx, y);
      }
    }
  }
  ctx.globalAlpha = 1;
  if (S.view.z > 1.001) {
    const label = `×${S.view.z.toFixed(1)}`;
    ctx.font = "bold 12px sans-serif";
    const tw = ctx.measureText(label).width;
    ctx.fillStyle = "rgba(0,0,0,0.6)";
    ctx.fillRect(w - tw - 14, 4, tw + 10, 18);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, w - tw - 9, 17);
  }
}

function hexAlpha(hex, a) {
  const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex || "");
  if (!m) return `rgba(255,255,255,${a})`;
  return `rgba(${parseInt(m[1], 16)},${parseInt(m[2], 16)},${parseInt(m[3], 16)},${a})`;
}
