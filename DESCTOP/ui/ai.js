import { toFen } from "./chess.js";

export async function think(start, moves, pos) {
  const r = await window.__TAURI__.core.invoke("think", { fen: toFen(start), moves });
  return { move: r.move, edge: pos.turn === "w" ? r.value : -r.value };
}
