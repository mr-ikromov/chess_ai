use rayon::prelude::*;
use crate::board::Board;
use crate::types::Color;
use crate::egtb::Tablebase;
use crate::play::{Game, MAX_PLIES};
use crate::encoding::{move_to_action, ACTION_SIZE, INPUT_SIZE};

pub struct MatchGames {
    games: Vec<Game>,
    start: Vec<Option<String>>,
    moves: Vec<Vec<String>>,
}

fn uci_to_action(game: &Game, uci: &str) -> Option<u32> {
    let flip = game.board.turn == Color::Black;
    game.board
        .legal_moves()
        .into_iter()
        .find(|mv| mv.to_uci() == uci)
        .map(|mv| move_to_action(&mv, flip) as u32)
}

pub fn best_legal(legal: &[u32], logits: &[f32]) -> Option<u32> {
    let mut best: Option<(u32, f32)> = None;
    for &a in legal {
        let v = logits[a as usize];
        let v = if v.is_nan() { f32::NEG_INFINITY } else { v };
        if best.is_none_or(|(_, b)| v > b) {
            best = Some((a, v));
        }
    }
    best.map(|(a, _)| a)
}

impl MatchGames {
    pub fn new(starts: Vec<(Option<String>, Vec<String>)>) -> Result<MatchGames, String> {
        let mut out = MatchGames {
            games: Vec::with_capacity(starts.len()),
            start: Vec::with_capacity(starts.len()),
            moves: Vec::with_capacity(starts.len()),
        };
        for (fen, opening) in starts {
            let game = match &fen {
                Some(f) => Game::from_board(Board::from_fen(f)?),
                None => Game::new(),
            };
            out.games.push(game);
            out.start.push(fen);
            out.moves.push(Vec::new());
            let i = out.games.len() - 1;
            for m in &opening {
                out.apply_uci(i, m)?;
            }
        }
        Ok(out)
    }

    pub fn len(&self) -> usize {
        self.games.len()
    }

    pub fn is_empty(&self) -> bool {
        self.games.is_empty()
    }

    pub fn winner(&self, i: usize) -> Option<i8> {
        self.games[i].winner()
    }

    pub fn hit_ply_cap(&self, i: usize) -> bool {
        let g = &self.games[i];
        g.ply() >= MAX_PLIES
            && !g.is_threefold()
            && g.board.outcome() == crate::game::Outcome::Ongoing
    }

    pub fn player(&self, i: usize) -> i8 {
        self.games[i].player()
    }

    pub fn fen(&self, i: usize) -> String {
        self.games[i].board.to_fen()
    }

    pub fn start(&self, i: usize) -> Option<String> {
        self.start[i].clone()
    }

    pub fn moves(&self, i: usize) -> Vec<String> {
        self.moves[i].clone()
    }

    pub fn apply_uci(&mut self, i: usize, uci: &str) -> Result<(), String> {
        let action = uci_to_action(&self.games[i], uci)
            .ok_or_else(|| format!("yurish qonuniy emas: {} ({})", uci, self.fen(i)))?;
        self.games[i].apply(action)?;
        self.moves[i].push(uci.to_string());
        Ok(())
    }

    fn apply_action(&mut self, i: usize, action: u32) -> Result<(), String> {
        let mv = self.games[i]
            .board
            .action_to_move(action)
            .ok_or_else(|| format!("action qonuniy emas: {} ({})", action, self.fen(i)))?;
        let uci = mv.to_uci();
        self.games[i].apply(action)?;
        self.moves[i].push(uci);
        Ok(())
    }

    pub fn encode(&self, idx: &[usize]) -> Vec<f32> {
        let parts: Vec<Vec<f32>> = idx.par_iter().map(|&i| self.games[i].encode()).collect();
        let mut out = Vec::with_capacity(idx.len() * INPUT_SIZE);
        for p in parts {
            out.extend_from_slice(&p);
        }
        out
    }

    pub fn apply_policy(&mut self, idx: &[usize], logits: &[f32]) -> Result<(), String> {
        let picks: Vec<Option<u32>> = idx
            .par_iter()
            .enumerate()
            .map(|(k, &i)| {
                let row = &logits[k * ACTION_SIZE..(k + 1) * ACTION_SIZE];
                best_legal(&self.games[i].legal_actions(), row)
            })
            .collect();
        for (&i, pick) in idx.iter().zip(picks) {
            let a = pick.ok_or_else(|| format!("yurish yo'q: {}", self.fen(i)))?;
            self.apply_action(i, a)?;
        }
        Ok(())
    }

    pub fn apply_random(&mut self, idx: &[usize], seed: u64) -> Result<(), String> {
        for &i in idx {
            let legal = self.games[i].legal_actions();
            if legal.is_empty() {
                return Err(format!("yurish yo'q: {}", self.fen(i)));
            }
            let mut z = seed
                .wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .wrapping_add((self.games[i].ply() as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            self.apply_action(i, legal[(z % legal.len() as u64) as usize])?;
        }
        Ok(())
    }

    pub fn apply_tablebase(&mut self, idx: &[usize], tb: &Tablebase) -> Result<(), String> {
        let picks: Vec<Option<u32>> = idx
            .par_iter()
            .map(|&i| {
                tb.optimal_actions(&self.games[i].board)
                    .map(|o| o.actions[0])
            })
            .collect();
        for (&i, pick) in idx.iter().zip(picks) {
            let a = pick.ok_or_else(|| format!("tablebase'da yo'q: {}", self.fen(i)))?;
            self.apply_action(i, a)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn start(moves: &[&str]) -> (Option<String>, Vec<String>) {
        (None, moves.iter().map(|m| m.to_string()).collect())
    }

    #[test]
    fn openings_are_applied_and_illegal_ones_rejected() {
        let m = MatchGames::new(vec![start(&["e2e4", "e7e5"]), start(&[])]).unwrap();
        assert_eq!(m.player(0), 1);
        assert_eq!(m.moves(0), vec!["e2e4", "e7e5"]);
        assert!(m.fen(0).starts_with("rnbqkbnr/pppp1ppp/8/4p3/4P3/"));
        assert!(MatchGames::new(vec![start(&["e2e5"])]).is_err());
    }

    #[test]
    fn policy_picks_the_best_legal_move_only() {
        let mut m = MatchGames::new(vec![start(&[])]).unwrap();
        let legal = Game::new().legal_actions();
        let mut logits = vec![100.0f32; ACTION_SIZE];
        for &a in &legal {
            logits[a as usize] = -5.0;
        }
        logits[legal[7] as usize] = -1.0;
        let want = Board::startpos().action_to_move(legal[7]).unwrap().to_uci();
        m.apply_policy(&[0], &logits).unwrap();
        assert_eq!(m.moves(0), vec![want]);
    }

    #[test]
    fn best_legal_survives_nan_and_empty() {
        let mut lg = vec![f32::NAN; ACTION_SIZE];
        assert_eq!(best_legal(&[3, 9], &lg), Some(3));
        lg[9] = -50.0;
        assert_eq!(best_legal(&[3, 9], &lg), Some(9));
        assert_eq!(best_legal(&[], &lg), None);
    }

    #[test]
    fn promotion_and_mate_are_handled() {
        let fen = "7k/P7/6K1/8/8/8/8/8 w - - 0 1".to_string();
        let mut m = MatchGames::new(vec![(Some(fen), vec![])]).unwrap();
        m.apply_uci(0, "a7a8q").unwrap();
        assert_eq!(m.winner(0), Some(1), "a8=Q mat bo'lishi kerak");
        assert!(!m.hit_ply_cap(0));
    }

    #[test]
    fn random_opponent_is_reproducible_and_finishes() {
        let play = |seed| {
            let mut m = MatchGames::new(vec![start(&[]), start(&[])]).unwrap();
            for i in 0..2 {
                while m.winner(i).is_none() {
                    m.apply_random(&[i], seed).unwrap();
                }
            }
            (m.moves(0), m.moves(1))
        };
        let a = play(1);
        assert_eq!(a, play(1));
        assert_ne!(a.0, a.1, "ikki o'yin bir xil yurdi");
        assert_ne!(a, play(2));
    }
}
