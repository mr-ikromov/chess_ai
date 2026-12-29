const STRINGS = {
  uz: {
    title: "Shaxmat AI bilan",
    footer: "Klassik shaxmat · AI raqib",
    yourTurn: "Sizning yurishingiz ({c})",
    thinking: "AI o'ylayapti…",
    whites: "Oqlar",
    blacks: "Qoralar",
    eval: "Baho",
    newGame: "Yangi o'yin",
    win: "Siz yutdingiz",
    loss: "AI yutdi",
    draw: "Durang",
    reasons: {
      mat: "Mat",
      pat: "Pat",
      "50 yurish qoidasi": "50 yurish qoidasi",
      "uch marta takror": "Uch marta takror",
      "mat qilishga dona yetmaydi": "Mat uchun dona yetmaydi",
    },
    pieces: { p: "piyoda", n: "ot", b: "fil", r: "rux", q: "farzin", k: "shoh" },
    white: "oq",
    black: "qora",
    empty: "bo'sh",
    board: "Shaxmat taxtasi",
    promo: "Piyoda qaysi donaga aylansin",
    badMove: "AI javob bermadi, yangi o'yin boshlang",
  },
  ru: {
    title: "Шахматы с ИИ",
    footer: "Классические шахматы · ИИ-соперник",
    yourTurn: "Ваш ход ({c})",
    thinking: "ИИ думает…",
    whites: "Белые",
    blacks: "Чёрные",
    eval: "Оценка",
    newGame: "Новая игра",
    win: "Вы победили",
    loss: "ИИ победил",
    draw: "Ничья",
    reasons: {
      mat: "Мат",
      pat: "Пат",
      "50 yurish qoidasi": "Правило 50 ходов",
      "uch marta takror": "Троекратное повторение",
      "mat qilishga dona yetmaydi": "Недостаточно материала",
    },
    pieces: { p: "пешка", n: "конь", b: "слон", r: "ладья", q: "ферзь", k: "король" },
    white: "белый",
    black: "чёрный",
    empty: "пусто",
    board: "Шахматная доска",
    promo: "Во что превратить пешку",
    badMove: "ИИ не ответил, начните новую игру",
  },
  en: {
    title: "Chess vs AI",
    footer: "Classic chess · AI opponent",
    yourTurn: "Your move ({c})",
    thinking: "AI is thinking…",
    whites: "White",
    blacks: "Black",
    eval: "Evaluation",
    newGame: "New game",
    win: "You won",
    loss: "AI won",
    draw: "Draw",
    reasons: {
      mat: "Checkmate",
      pat: "Stalemate",
      "50 yurish qoidasi": "50-move rule",
      "uch marta takror": "Threefold repetition",
      "mat qilishga dona yetmaydi": "Insufficient material",
    },
    pieces: { p: "pawn", n: "knight", b: "bishop", r: "rook", q: "queen", k: "king" },
    white: "white",
    black: "black",
    empty: "empty",
    board: "Chess board",
    promo: "Promote the pawn to",
    badMove: "AI did not answer, start a new game",
  },
};

export const LANGS = Object.keys(STRINGS);

const saved = localStorage.getItem("lang");
let lang = LANGS.includes(saved) ? saved : "uz";

export function t(key, vars = {}) {
  const v = key.split(".").reduce((o, k) => o?.[k], STRINGS[lang]) ?? key;
  return v.replace(/\{(\w+)\}/g, (_, k) => vars[k] ?? "");
}

export function setLang(l) {
  lang = l;
  localStorage.setItem("lang", l);
  document.documentElement.lang = l;
}

export const getLang = () => lang;
