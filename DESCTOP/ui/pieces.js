const SET = "maestro";
const CODES = ["w", "b"].flatMap((c) => ["K", "Q", "R", "B", "N", "P"].map((k) => c + k));
const sources = new Map();
const bitmaps = new Map();
let size = 0;

const codeOf = (p) => (p === p.toUpperCase() ? "w" : "b") + p.toUpperCase();
const svgUrl = (code) => `pieces/${SET}/${code}.svg`;

export function pieceImg(p) {
  const code = codeOf(p);
  return `<img class="piece" data-code="${code}" src="${bitmaps.get(code) || svgUrl(code)}" alt="" draggable="false">`;
}

async function source(code) {
  if (!sources.has(code)) sources.set(code, fetch(svgUrl(code)).then((r) => r.text()));
  return sources.get(code);
}

async function bitmap(code, px) {
  const text = (await source(code)).replace("<svg ", `<svg width="${px}" height="${px}" `);
  const img = new Image();
  img.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(text)}`;
  await img.decode();
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = px;
  canvas.getContext("2d").drawImage(img, 0, 0, px, px);
  return canvas.toDataURL("image/png");
}

export async function rasterize(cssPx) {
  const px = Math.max(32, Math.ceil((cssPx * devicePixelRatio) / 16) * 16);
  if (px === size) return;
  size = px;
  const made = await Promise.all(CODES.map(async (code) => [code, await bitmap(code, px)]));
  if (px !== size) return;
  made.forEach(([code, url]) => bitmaps.set(code, url));
  document.querySelectorAll("img.piece[data-code]").forEach((el) => { el.src = bitmaps.get(el.dataset.code); });
}
