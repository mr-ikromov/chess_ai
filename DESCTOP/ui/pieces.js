const SET = "maestro";

export function pieceImg(p) {
  const color = p === p.toUpperCase() ? "w" : "b";
  return `<img class="piece" src="pieces/${SET}/${color}${p.toUpperCase()}.svg" alt="" draggable="false">`;
}
