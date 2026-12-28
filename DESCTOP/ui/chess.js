const FILES = "abcdefgh";
const START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const KNIGHT = [[1, 2], [2, 1], [2, -1], [1, -2], [-1, -2], [-2, -1], [-2, 1], [-1, 2]];
const KING = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
const ROOK = [[1, 0], [-1, 0], [0, 1], [0, -1]];
const BISHOP = [[1, 1], [1, -1], [-1, 1], [-1, -1]];

export const sq = (f, r) => r * 8 + f;
export const fileOf = (s) => s % 8;
export const rankOf = (s) => s >> 3;
export const name = (s) => FILES[fileOf(s)] + (rankOf(s) + 1);
export const colorOf = (p) => (p ? (p === p.toUpperCase() ? "w" : "b") : null);
const kind = (p) => p.toLowerCase();
const onBoard = (f, r) => f >= 0 && f < 8 && r >= 0 && r < 8;
const other = (c) => (c === "w" ? "b" : "w");

export function fromFen(fen = START) {
  const [placement, turn, castle, ep, half, full] = fen.split(" ");
  const board = new Array(64).fill(null);
  placement.split("/").forEach((row, i) => {
    let f = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) f += Number(ch);
      else board[sq(f++, 7 - i)] = ch;
    }
  });
  return {
    board,
    turn,
    castle: castle === "-" ? "" : castle,
    ep: ep === "-" ? null : sq(FILES.indexOf(ep[0]), Number(ep[1]) - 1),
    half: Number(half),
    full: Number(full),
  };
}

export function toFen(pos, withClocks = true) {
  const rows = [];
  for (let r = 7; r >= 0; r--) {
    let row = "";
    let empty = 0;
    for (let f = 0; f < 8; f++) {
      const p = pos.board[sq(f, r)];
      if (!p) empty++;
      else {
        if (empty) row += empty;
        empty = 0;
        row += p;
      }
    }
    rows.push(row + (empty || ""));
  }
  const base = `${rows.join("/")} ${pos.turn} ${pos.castle || "-"} ${pos.ep === null ? "-" : name(pos.ep)}`;
  return withClocks ? `${base} ${pos.half} ${pos.full}` : base;
}

export function attacked(pos, s, by) {
  const f0 = fileOf(s);
  const r0 = rankOf(s);
  const at = (f, r) => (onBoard(f, r) ? pos.board[sq(f, r)] : undefined);
  const pawnDir = by === "w" ? -1 : 1;
  for (const df of [-1, 1]) {
    const p = at(f0 + df, r0 + pawnDir);
    if (p && colorOf(p) === by && kind(p) === "p") return true;
  }
  for (const [df, dr] of KNIGHT) {
    const p = at(f0 + df, r0 + dr);
    if (p && colorOf(p) === by && kind(p) === "n") return true;
  }
  for (const [df, dr] of KING) {
    const p = at(f0 + df, r0 + dr);
    if (p && colorOf(p) === by && kind(p) === "k") return true;
  }
  const slide = (dirs, kinds) => dirs.some(([df, dr]) => {
    let f = f0 + df;
    let r = r0 + dr;
    while (onBoard(f, r)) {
      const p = pos.board[sq(f, r)];
      if (p) return colorOf(p) === by && kinds.includes(kind(p));
      f += df;
      r += dr;
    }
    return false;
  });
  return slide(ROOK, "rq") || slide(BISHOP, "bq");
}

export const kingSquare = (pos, c) => pos.board.findIndex((p) => p === (c === "w" ? "K" : "k"));
export const inCheck = (pos, c = pos.turn) => attacked(pos, kingSquare(pos, c), other(c));

function pseudo(pos) {
  const out = [];
  const c = pos.turn;
  const add = (from, to, extra = {}) => out.push({ from, to, piece: pos.board[from], captured: pos.board[to], ...extra });
  for (let s = 0; s < 64; s++) {
    const p = pos.board[s];
    if (!p || colorOf(p) !== c) continue;
    const f0 = fileOf(s);
    const r0 = rankOf(s);
    const k = kind(p);
    if (k === "p") {
      const dir = c === "w" ? 1 : -1;
      const startRank = c === "w" ? 1 : 6;
      const lastRank = c === "w" ? 7 : 0;
      const push = (to, extra) => {
        if (rankOf(to) === lastRank) for (const promo of "qrbn") add(s, to, { ...extra, promo });
        else add(s, to, extra);
      };
      const one = sq(f0, r0 + dir);
      if (onBoard(f0, r0 + dir) && !pos.board[one]) {
        push(one);
        const two = sq(f0, r0 + 2 * dir);
        if (r0 === startRank && !pos.board[two]) add(s, two, { double: true });
      }
      for (const df of [-1, 1]) {
        if (!onBoard(f0 + df, r0 + dir)) continue;
        const to = sq(f0 + df, r0 + dir);
        const t = pos.board[to];
        if (t && colorOf(t) !== c) push(to);
        if (to === pos.ep) add(s, to, { ep: true, captured: c === "w" ? "p" : "P" });
      }
    } else if (k === "n" || k === "k") {
      for (const [df, dr] of k === "n" ? KNIGHT : KING) {
        if (!onBoard(f0 + df, r0 + dr)) continue;
        const to = sq(f0 + df, r0 + dr);
        if (colorOf(pos.board[to]) !== c) add(s, to);
      }
      if (k === "k") castles(pos, s, add);
    } else {
      const dirs = k === "r" ? ROOK : k === "b" ? BISHOP : ROOK.concat(BISHOP);
      for (const [df, dr] of dirs) {
        let f = f0 + df;
        let r = r0 + dr;
        while (onBoard(f, r)) {
          const to = sq(f, r);
          const t = pos.board[to];
          if (t && colorOf(t) === c) break;
          add(s, to);
          if (t) break;
          f += df;
          r += dr;
        }
      }
    }
  }
  return out;
}

function castles(pos, s, add) {
  const c = pos.turn;
  const r = c === "w" ? 0 : 7;
  if (s !== sq(4, r) || inCheck(pos, c)) return;
  const rights = c === "w" ? ["K", "Q"] : ["k", "q"];
  const rook = c === "w" ? "R" : "r";
  const enemy = other(c);
  if (pos.castle.includes(rights[0]) && pos.board[sq(7, r)] === rook && !pos.board[sq(5, r)] && !pos.board[sq(6, r)]
      && !attacked(pos, sq(5, r), enemy) && !attacked(pos, sq(6, r), enemy)) add(s, sq(6, r), { castle: "k" });
  if (pos.castle.includes(rights[1]) && pos.board[sq(0, r)] === rook && !pos.board[sq(1, r)] && !pos.board[sq(2, r)]
      && !pos.board[sq(3, r)] && !attacked(pos, sq(3, r), enemy) && !attacked(pos, sq(2, r), enemy)) add(s, sq(2, r), { castle: "q" });
}

export function apply(pos, m) {
  const board = pos.board.slice();
  const c = pos.turn;
  board[m.to] = m.promo ? (c === "w" ? m.promo.toUpperCase() : m.promo) : board[m.from];
  board[m.from] = null;
  if (m.ep) board[sq(fileOf(m.to), rankOf(m.from))] = null;
  if (m.castle) {
    const r = rankOf(m.from);
    const [rf, rt] = m.castle === "k" ? [7, 5] : [0, 3];
    board[sq(rt, r)] = board[sq(rf, r)];
    board[sq(rf, r)] = null;
  }
  let castle = pos.castle;
  const strip = (chars) => { for (const ch of chars) castle = castle.replace(ch, ""); };
  if (kind(m.piece) === "k") strip(c === "w" ? "KQ" : "kq");
  for (const s of [m.from, m.to]) {
    if (s === sq(0, 0)) strip("Q");
    if (s === sq(7, 0)) strip("K");
    if (s === sq(0, 7)) strip("q");
    if (s === sq(7, 7)) strip("k");
  }
  return {
    board,
    turn: other(c),
    castle,
    ep: m.double ? (m.from + m.to) / 2 : null,
    half: kind(m.piece) === "p" || m.captured ? 0 : pos.half + 1,
    full: pos.full + (c === "b" ? 1 : 0),
  };
}

export const legalMoves = (pos) => pseudo(pos).filter((m) => !inCheck(apply(pos, m), pos.turn));

export function san(pos, m) {
  let s;
  if (m.castle) s = m.castle === "k" ? "O-O" : "O-O-O";
  else {
    const k = kind(m.piece);
    const takes = m.captured ? "x" : "";
    if (k === "p") s = (takes ? FILES[fileOf(m.from)] : "") + takes + name(m.to) + (m.promo ? "=" + m.promo.toUpperCase() : "");
    else {
      const rivals = legalMoves(pos).filter((o) => o.to === m.to && o.from !== m.from && o.piece === m.piece);
      let dis = "";
      if (rivals.length) {
        if (!rivals.some((o) => fileOf(o.from) === fileOf(m.from))) dis = FILES[fileOf(m.from)];
        else if (!rivals.some((o) => rankOf(o.from) === rankOf(m.from))) dis = String(rankOf(m.from) + 1);
        else dis = name(m.from);
      }
      s = k.toUpperCase() + dis + takes + name(m.to);
    }
  }
  const next = apply(pos, m);
  if (inCheck(next)) s += legalMoves(next).length ? "+" : "#";
  return s;
}

export const uci = (m) => name(m.from) + name(m.to) + (m.promo || "");

function insufficient(pos) {
  const left = [];
  pos.board.forEach((p, s) => { if (p && kind(p) !== "k") left.push([kind(p), (fileOf(s) + rankOf(s)) % 2]); });
  if (!left.length) return true;
  if (left.length === 1) return "bn".includes(left[0][0]);
  return left.every(([k]) => k === "b") && new Set(left.map(([, shade]) => shade)).size === 1;
}

export function outcome(pos, seen) {
  const moves = legalMoves(pos);
  if (!moves.length) {
    return inCheck(pos) ? { winner: other(pos.turn), reason: "mat" } : { winner: null, reason: "pat" };
  }
  if (pos.half >= 100) return { winner: null, reason: "50 yurish qoidasi" };
  if ((seen.get(toFen(pos, false)) || 0) >= 3) return { winner: null, reason: "uch marta takror" };
  if (insufficient(pos)) return { winner: null, reason: "mat qilishga dona yetmaydi" };
  return null;
}

export const VALUE = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };
export const material = (pos, c) => pos.board.reduce((sum, p) => sum + (p && colorOf(p) === c ? VALUE[kind(p)] : 0), 0);
