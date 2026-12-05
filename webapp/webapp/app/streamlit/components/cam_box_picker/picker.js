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

const CLICK_SLOP_PX = 4;

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;

  let root = parentElement.querySelector(".cbp-root");
  if (!root) {
    root = document.createElement("div");
    root.className = "cbp-root";
    root.innerHTML = `<canvas class="cbp-canvas"></canvas><div class="cbp-caption"></div>`;
    parentElement.appendChild(root);
  }
  const S = root.__cbp || (root.__cbp = { img: null, imgKey: null, bound: false, down: null });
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

function pointerToImage(S, canvas, root, e) {
  const r = canvas.getBoundingClientRect();
  const [w] = cssSize(S, root);
  const s = w / S.data.width;
  return [(e.clientX - r.left) / s, (e.clientY - r.top) / s];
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
  canvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    S.down = [e.clientX, e.clientY];
  });
  canvas.addEventListener("pointerup", (e) => {
    const d = S.down;
    S.down = null;
    if (!d || S.data.mode !== "select") return;
    if (Math.hypot(e.clientX - d[0], e.clientY - d[1]) >= CLICK_SLOP_PX) return;
    const [x, y] = pointerToImage(S, canvas, root, e);
    const hit = pickAt(S, x, y);
    // 選択解除は "" で送る（null は「イベントなし」と区別できないため）
    const id = hit ? hit.id : "";
    if (id !== (S.data.selected_id || "")) S.setTriggerValue("select", id);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (S.data.mode !== "select") { canvas.style.cursor = "default"; return; }
    const [x, y] = pointerToImage(S, canvas, root, e);
    canvas.style.cursor = pickAt(S, x, y) ? "pointer" : "default";
  });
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
  if (S.img) {
    ctx.drawImage(S.img, 0, 0, w, h);
  } else {
    ctx.fillStyle = "#222";
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#aaa";
    ctx.font = "13px sans-serif";
    ctx.fillText(S.data.image ? "loading..." : "画像がありません", 10, 20);
  }
  const s = w / S.data.width;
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
      b._hull.forEach(([u, v], i) => (i ? ctx.lineTo(u * s, v * s) : ctx.moveTo(u * s, v * s)));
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
      ctx.moveTo(p[0] * s, p[1] * s);
      ctx.lineTo(q[0] * s, q[1] * s);
    }
    ctx.stroke();
    if (b.text) {
      const vis = b.corners.filter(Boolean);
      if (vis.length) {
        const top = vis.reduce((a, c) => (c[1] < a[1] ? c : a));
        ctx.font = "bold 12px sans-serif";
        ctx.lineWidth = 3;
        ctx.strokeStyle = "rgba(0,0,0,0.8)";
        const y = top[1] * s - 4 < 12 ? top[1] * s + 14 : top[1] * s - 4;
        ctx.strokeText(b.text, top[0] * s, y);
        ctx.fillStyle = b.color;
        ctx.fillText(b.text, top[0] * s, y);
      }
    }
  }
  ctx.globalAlpha = 1;
}

function hexAlpha(hex, a) {
  const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex || "");
  if (!m) return `rgba(255,255,255,${a})`;
  return `rgba(${parseInt(m[1], 16)},${parseInt(m[2], 16)},${parseInt(m[3], 16)},${a})`;
}
