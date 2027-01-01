pub mod attacks;

pub mod bitboard;

pub mod board;

pub mod chessbench;

pub mod egtb;

pub mod encoding;

pub mod forest;

pub mod game;

pub mod labels;

pub mod lessons;

pub mod lichess;

pub mod matchplay;

pub mod mcts;

pub mod movegen;

pub mod moves;

#[cfg(test)]
mod perft;

pub mod play;

pub mod replay;

pub mod search;

pub mod types;

pub mod zobrist;

#[cfg(feature = "extension")]
mod pybind;
