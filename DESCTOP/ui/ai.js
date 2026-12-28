import { legalMoves, apply, attacked, inCheck, material, toFen, uci, VALUE } from "./chess.js";

const tauri = () => window.__TAURI__?.core;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

function wdlFor(pos) {
  const diff = material(pos, "w") - material(pos, "b");
  const edge = 1 / (1 + Math.exp(-diff / 2.2));
  const draw = Math.max(0.08, 0.42 - Math.abs(edge - 0.5) * 0.7);
  return { w: edge * (1 - draw), d: draw, l: (1 - edge) * (1 - draw) };
}

function score(pos, m) {
  const next = apply(pos, m);
  let s = (m.captured ? VALUE[m.captured.toLowerCase()] : 0) + (m.promo ? 8 : 0);
  if (attacked(next, m.to, next.turn)) s -= VALUE[m.piece.toLowerCase()] * 0.9;
  if (inCheck(next)) s += legalMoves(next).length ? 0.4 : 100;
  return s + Math.random() * 0.6;
}

export async function think(pos) {
  const api = tauri();
  if (api) return api.invoke("think", { fen: toFen(pos) });
  await wait(600 + Math.random() * 500);
  const best = legalMoves(pos).map((m) => ({ m, s: score(pos, m) })).sort((a, b) => b.s - a.s)[0].m;
  return { move: uci(best), wdl: wdlFor(apply(pos, best)) };
}
