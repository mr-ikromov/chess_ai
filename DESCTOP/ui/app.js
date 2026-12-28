import { fromFen, toFen, legalMoves, apply, outcome, inCheck, kingSquare, colorOf, sq, fileOf, rankOf, name, uci } from "./chess.js";
import { t, setLang, getLang, LANGS } from "./i18n.js";
import { think } from "./ai.js";
import { pieceImg } from "./pieces.js";

const $ = (s) => document.querySelector(s);
const boardEl = $("#board");

const game = {
  history: [],
  seen: new Map(),
  player: "w",
  selected: null,
  targets: [],
  over: null,
  thinking: false,
  token: 0,
  info: null,
  verdict: false,
  bad: false,
};

const pos = () => game.history[game.history.length - 1].pos;
const playerTurn = () => !game.over && !game.thinking && !game.bad && pos().turn === game.player;

function squareAt(i) {
  const row = Math.floor(i / 8);
  const col = i % 8;
  return game.player === "w" ? sq(col, 7 - row) : sq(7 - col, row);
}

function buildBoard() {
  for (let i = 0; i < 64; i++) {
    const b = document.createElement("button");
    b.className = "sq";
    b.type = "button";
    b.setAttribute("role", "gridcell");
    boardEl.append(b);
  }
}

function renderBoard() {
  const p = pos();
  const last = game.history[game.history.length - 1].move;
  const checkSq = inCheck(p) ? kingSquare(p, p.turn) : -1;
  const mine = playerTurn() ? new Set(legalMoves(p).map((m) => m.from)) : new Set();
  [...boardEl.children].forEach((el, i) => {
    const s = squareAt(i);
    const piece = p.board[s];
    const target = game.targets.find((m) => m.to === s);
    el.dataset.sq = s;
    el.className = "sq";
    if ((fileOf(s) + rankOf(s)) % 2 === 0) el.classList.add("dark");
    if (last && (s === last.from || s === last.to)) el.classList.add("last");
    if (s === game.selected) el.classList.add("selected");
    if (s === checkSq) el.classList.add("check");
    if (mine.has(s)) el.classList.add("movable");
    if (target) el.classList.add("target", ...(target.captured ? ["capture"] : []));
    if (el.dataset.piece !== (piece || "")) {
      el.innerHTML = piece ? pieceImg(piece) : "";
      el.dataset.piece = piece || "";
    }
    const who = piece ? `${t(colorOf(piece) === "w" ? "white" : "black")} ${t(`pieces.${piece.toLowerCase()}`)}` : t("empty");
    el.setAttribute("aria-label", `${name(s)}, ${who}`);
  });
}

function renderCoords() {
  const files = [..."ABCDEFGH"];
  const ranks = [..."87654321"];
  if (game.player === "b") {
    files.reverse();
    ranks.reverse();
  }
  const f = files.map((x) => `<span>${x}</span>`).join("");
  const r = ranks.map((x) => `<span>${x}</span>`).join("");
  $(".files-top").innerHTML = f;
  $(".files-bottom").innerHTML = f;
  $(".ranks-left").innerHTML = r;
  $(".ranks-right").innerHTML = r;
}

function resultTitle() {
  const o = game.over;
  if (!o.winner) return t("draw");
  return o.winner === game.player ? t("win") : t("loss");
}

function renderStatus() {
  const p = pos();
  const dot = $("#status-dot");
  dot.className = "dot";
  let text;
  if (game.over) {
    dot.classList.add("over");
    text = `${resultTitle()} · ${t(`reasons.${game.over.reason}`)}`;
  } else {
    dot.classList.add(p.turn);
    if (game.bad) text = t("badMove");
    else if (game.thinking) {
      dot.classList.add("busy");
      text = t("thinking");
    } else text = t("yourTurn", { c: t(game.player === "w" ? "whites" : "blacks") });
  }
  $("#status-text").textContent = text;
}

function renderInfo() {
  const o = game.over;
  const i = game.info;
  let edge = i ? i.wdl.w - i.wdl.l : 0;
  if (o) edge = o.winner === "w" ? 1 : o.winner === "b" ? -1 : 0;
  $("#eval-mark").style.left = `${((edge + 1) / 2) * 100}%`;
  $("#eval-val").textContent = i || o ? `${edge > 0 ? "+" : edge < 0 ? "−" : ""}${Math.abs(edge).toFixed(2)}` : "—";
}

function renderControls() {
  document.querySelectorAll(".pick").forEach((b) => b.classList.toggle("is-active", b.dataset.color === game.player));
}

function renderVerdict() {
  const v = $("#verdict");
  v.hidden = !game.verdict;
  if (!game.over) return;
  $("#verdict-title").textContent = resultTitle();
  $("#verdict-reason").textContent = t(`reasons.${game.over.reason}`);
}

function renderTexts() {
  document.querySelectorAll("[data-t]").forEach((el) => { el.textContent = t(el.dataset.t); });
  document.querySelectorAll("#langs button").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.lang === getLang());
    b.setAttribute("aria-pressed", b.dataset.lang === getLang());
  });
  boardEl.setAttribute("aria-label", t("board"));
  $("#promo").setAttribute("aria-label", t("promo"));
  document.title = t("title");
}

function render() {
  renderTexts();
  renderCoords();
  renderBoard();
  renderStatus();
  renderInfo();
  renderControls();
  renderVerdict();
}

function select(s) {
  game.selected = s;
  game.targets = s === null ? [] : legalMoves(pos()).filter((m) => m.from === s);
  renderBoard();
}

function slide(m) {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const cell = (s) => boardEl.querySelector(`[data-sq="${s}"]`);
  const rank = rankOf(m.from);
  const pairs = [[m.from, m.to]];
  if (m.castle === "k") pairs.push([sq(7, rank), sq(5, rank)]);
  if (m.castle === "q") pairs.push([sq(0, rank), sq(3, rank)]);
  for (const [from, to] of pairs) {
    const a = cell(from).getBoundingClientRect();
    const target = cell(to);
    const b = target.getBoundingClientRect();
    const piece = target.querySelector(".piece");
    if (!piece) continue;
    target.style.zIndex = 5;
    const run = piece.animate(
      [{ transform: `translate(${a.left - b.left}px, ${a.top - b.top}px)` }, { transform: "none" }],
      { duration: 240, easing: "cubic-bezier(0.25, 0.8, 0.3, 1)" },
    );
    run.onfinish = run.oncancel = () => { target.style.zIndex = ""; };
  }
}

function play(m, animate = true) {
  const next = apply(pos(), m);
  game.history.push({ pos: next, move: m });
  const key = toFen(next, false);
  game.seen.set(key, (game.seen.get(key) || 0) + 1);
  game.selected = null;
  game.targets = [];
  game.over = outcome(next, game.seen);
  if (game.over) setTimeout(() => { game.verdict = true; renderVerdict(); }, 400);
  render();
  if (animate) slide(m);
  if (!game.over && next.turn !== game.player) modelTurn();
}

async function modelTurn() {
  const token = ++game.token;
  game.thinking = true;
  renderStatus();
  renderBoard();
  const res = await think(pos());
  if (token !== game.token) return;
  game.thinking = false;
  const m = legalMoves(pos()).find((x) => uci(x) === res.move);
  if (!m) {
    game.bad = true;
    renderStatus();
    return;
  }
  game.info = res;
  play(m);
}

function tryMove(from, to, animate = true) {
  const options = legalMoves(pos()).filter((m) => m.from === from && m.to === to);
  if (!options.length) return false;
  if (options.length > 1) askPromotion(to, options, animate);
  else play(options[0], animate);
  return true;
}

function askPromotion(to, options, animate) {
  const box = $("#promo");
  const cell = boardEl.querySelector(`[data-sq="${to}"]`).getBoundingClientRect();
  const down = cell.top < window.innerHeight / 2;
  box.innerHTML = "";
  for (const k of "qnrb") {
    const b = document.createElement("button");
    b.type = "button";
    b.innerHTML = pieceImg(game.player === "w" ? k.toUpperCase() : k);
    b.setAttribute("aria-label", t(`pieces.${k}`));
    b.addEventListener("click", () => {
      box.hidden = true;
      play(options.find((o) => o.promo === k), animate);
    });
    box.append(b);
  }
  box.style.left = `${cell.left}px`;
  box.style.top = down ? `${cell.top}px` : "";
  box.style.bottom = down ? "" : `${window.innerHeight - cell.bottom}px`;
  box.hidden = false;
  box.querySelector("button").focus();
}

function onSquare(s) {
  if (!playerTurn()) return;
  if (game.selected !== null && game.targets.some((m) => m.to === s)) {
    tryMove(game.selected, s);
    return;
  }
  const piece = pos().board[s];
  if (piece && colorOf(piece) === game.player && s !== game.selected) select(s);
  else select(null);
}

function setupPointer() {
  let drag = null;
  boardEl.addEventListener("pointerdown", (e) => {
    const el = e.target.closest(".sq");
    if (!el || e.button !== 0) return;
    const s = Number(el.dataset.sq);
    const piece = pos().board[s];
    if (!playerTurn() || !piece || colorOf(piece) !== game.player) {
      onSquare(s);
      return;
    }
    const wasSelected = game.selected === s;
    if (!wasSelected) select(s);
    drag = { s, x: e.clientX, y: e.clientY, ghost: null, wasSelected };
    boardEl.setPointerCapture(e.pointerId);
  });
  boardEl.addEventListener("pointermove", (e) => {
    if (!drag) return;
    if (!drag.ghost && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > 5) {
      drag.ghost = document.createElement("div");
      drag.ghost.className = "ghost";
      drag.ghost.innerHTML = pieceImg(pos().board[drag.s]);
      document.body.append(drag.ghost);
      boardEl.querySelector(`[data-sq="${drag.s}"]`).classList.add("dragging");
    }
    if (drag.ghost) {
      drag.ghost.style.left = `${e.clientX}px`;
      drag.ghost.style.top = `${e.clientY}px`;
    }
  });
  const finish = (e) => {
    if (!drag) return;
    const d = drag;
    drag = null;
    if (!d.ghost) {
      if (d.wasSelected) select(null);
      return;
    }
    d.ghost.remove();
    const under = document.elementFromPoint(e.clientX, e.clientY)?.closest(".sq");
    const to = under ? Number(under.dataset.sq) : -1;
    if (to === d.s || !tryMove(d.s, to, false)) renderBoard();
  };
  boardEl.addEventListener("pointerup", finish);
  boardEl.addEventListener("pointercancel", finish);
  boardEl.addEventListener("keydown", (e) => {
    const el = e.target.closest(".sq");
    if (el && (e.key === "Enter" || e.key === " ")) {
      e.preventDefault();
      onSquare(Number(el.dataset.sq));
    }
  });
}

function rebuildSeen() {
  game.seen = new Map();
  for (const h of game.history) {
    const key = toFen(h.pos, false);
    game.seen.set(key, (game.seen.get(key) || 0) + 1);
  }
}

function newGame(color) {
  game.token++;
  game.player = color;
  game.history = [{ pos: fromFen(new URLSearchParams(location.search).get("fen") || undefined), move: null }];
  game.over = null;
  game.thinking = false;
  game.bad = false;
  game.selected = null;
  game.targets = [];
  game.info = null;
  game.verdict = false;
  $("#promo").hidden = true;
  rebuildSeen();
  render();
  if (pos().turn !== game.player) modelTurn();
}

function setupControls() {
  $("#langs").innerHTML = LANGS.map((l) => `<button type="button" data-lang="${l}">${l.toUpperCase()}</button>`).join("");
  $("#logo").innerHTML = pieceImg("N");
  $("#langs").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    setLang(b.dataset.lang);
    render();
  });
  document.querySelectorAll(".pick").forEach((b) => b.addEventListener("click", () => newGame(b.dataset.color)));
  $("#verdict").addEventListener("click", () => {
    game.verdict = false;
    renderVerdict();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    $("#promo").hidden = true;
    game.verdict = false;
    renderVerdict();
    select(null);
  });
  document.addEventListener("pointerdown", (e) => {
    const promo = $("#promo");
    if (!promo.hidden && !promo.contains(e.target)) {
      promo.hidden = true;
      renderBoard();
    }
  });
}

setLang(getLang());
buildBoard();
setupPointer();
setupControls();
newGame("w");
