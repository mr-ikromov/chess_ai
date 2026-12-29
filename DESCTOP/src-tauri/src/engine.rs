use std::path::Path;
use serde::Serialize;
use ort::value::Tensor;
use ort::session::Session;
use crate::chess::play::Game;
use crate::chess::board::Board;
use crate::chess::types::Color;
use std::time::{Duration, Instant};
use crate::chess::search::Searcher;
use crate::chess::encoding::{move_to_action, ACTION_SIZE, INPUT_SIZE};

const BUDGET: Duration = Duration::from_millis(250);
const C_PUCT: f64 = 1.6;
const FPU: f64 = 0.2;
const LEAVES_PER_WAVE: u32 = 8;
const MAX_SIMS: u32 = 100_000;
const MAX_IDLE_WAVES: u32 = 1000;

#[derive(Serialize)]
pub struct Thought {
    #[serde(rename = "move")]
    pub mv: String,
    pub value: f64,
    pub sims: u32,
}

pub struct Engine {
    session: Session,
    searcher: Searcher,
    budget: Duration,
}

fn value_from_wdl(w: &[f32]) -> f64 {
    let m = w[0].max(w[1]).max(w[2]);
    let e: Vec<f64> = w.iter().map(|v| ((v - m) as f64).exp()).collect();
    (e[0] - e[2]) / (e[0] + e[1] + e[2])
}

fn best_legal(legal: &[u32], logits: &[f32]) -> Option<u32> {
    legal
        .iter()
        .copied()
        .filter(|&a| !logits[a as usize].is_nan())
        .max_by(|&a, &b| logits[a as usize].total_cmp(&logits[b as usize]))
        .or_else(|| legal.first().copied())
}

fn action_of(game: &Game, uci: &str) -> Option<u32> {
    let flip = game.board.turn == Color::Black;
    game.board
        .legal_moves()
        .into_iter()
        .find(|mv| mv.to_uci() == uci)
        .map(|mv| move_to_action(&mv, flip) as u32)
}

fn replay(fen: Option<&str>, moves: &[String]) -> Result<Game, String> {
    let board = match fen {
        Some(f) => Board::from_fen(f)?,
        None => Board::startpos(),
    };
    let mut game = Game::from_board(board);
    for m in moves {
        let action = action_of(&game, m).ok_or_else(|| format!("yurish legal emas: {m}"))?;
        game.apply(action)?;
    }
    Ok(game)
}

fn uci_of(game: &Game, action: u32) -> Result<String, String> {
    game.board
        .action_to_move(action)
        .map(|mv| mv.to_uci())
        .ok_or_else(|| "yurish topilmadi".to_string())
}

fn mate_in_one(game: &Game) -> Option<u32> {
    let me = game.player();
    game.legal_actions().into_iter().find(|&a| {
        let mut next = game.clone();
        next.apply(a).is_ok() && next.rule_winner() == Some(me)
    })
}

fn evaluate(session: &mut Session, x: Vec<f32>) -> Result<(Vec<f32>, Vec<f32>), String> {
    let m = x.len() / INPUT_SIZE;
    let input = Tensor::from_array(([m, INPUT_SIZE], x)).map_err(|e| e.to_string())?;
    let out = session
        .run(ort::inputs!["x" => input])
        .map_err(|e| e.to_string())?;
    let (_, logits) = out["policy_logits"]
        .try_extract_tensor::<f32>()
        .map_err(|e| e.to_string())?;
    let (_, wdl) = out["wdl_logits"]
        .try_extract_tensor::<f32>()
        .map_err(|e| e.to_string())?;
    if logits.len() != m * ACTION_SIZE || wdl.len() != m * 3 {
        return Err("model javobi noto'g'ri o'lchamda".to_string());
    }
    let values = wdl.chunks(3).map(|w| value_from_wdl(w) as f32).collect();
    Ok((logits.to_vec(), values))
}

fn settled(visits: &[(u32, u32)], left: Duration, wave: Duration) -> bool {
    let mut v: Vec<u32> = visits.iter().map(|&(_, n)| n).collect();
    if v.len() < 2 {
        return true;
    }
    v.sort_unstable_by(|a, b| b.cmp(a));
    let waves = (left.as_secs_f64() / wave.as_secs_f64().max(1e-4)).ceil();
    let more = waves * LEAVES_PER_WAVE as f64;
    (v[0] - v[1]) as f64 > more
}

impl Engine {
    pub fn load(model: &Path) -> Result<Engine, String> {
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let threads = (logical.saturating_sub(2) / 2).clamp(1, 4);
        let env = ort::init()
            .with_name("chess_ai")
            .build()
            .map_err(|e| e.to_string())?;
        let mut session = Session::builder(&env)
            .map_err(|e| e.to_string())?
            .with_intra_threads(threads)
            .map_err(|e| e.to_string())?
            .with_intra_op_spinning(false)
            .map_err(|e| e.to_string())?
            .with_inter_op_spinning(false)
            .map_err(|e| e.to_string())?
            .commit_from_file(model)
            .map_err(|e| format!("model ochilmadi ({}): {e}", model.display()))?;
        let start = Game::new().encode();
        for n in [1, LEAVES_PER_WAVE as usize] {
            evaluate(&mut session, start.repeat(n))?;
        }
        Ok(Engine {
            session,
            searcher: Searcher::new(MAX_SIMS, C_PUCT, FPU, LEAVES_PER_WAVE),
            budget: BUDGET,
        })
    }

    pub fn think(&mut self, fen: Option<&str>, moves: &[String]) -> Result<Thought, String> {
        let start = Instant::now();
        let game = replay(fen, moves)?;
        let legal = game.legal_actions();
        if legal.is_empty() {
            return Err("yurish topilmadi".to_string());
        }
        if let Some(action) = mate_in_one(&game) {
            return Ok(Thought {
                mv: uci_of(&game, action)?,
                value: 1.0,
                sims: 0,
            });
        }
        let deadline = start + self.budget;
        self.searcher.set_position(fen, moves)?;
        self.searcher.set_sims(MAX_SIMS);
        if let Err(e) = self.search(deadline, legal.len() == 1) {
            self.searcher.new_game();
            return Err(e);
        }
        let sims = self.searcher.root_visits().iter().map(|&(_, n)| n).sum();
        match self.searcher.best_move() {
            Some(mv) => Ok(Thought {
                mv,
                value: self.searcher.root_q(),
                sims,
            }),
            None => self.instant(&game, &legal),
        }
    }

    fn search(&mut self, deadline: Instant, forced: bool) -> Result<(), String> {
        let mut idle = 0;
        while !self.searcher.is_done() {
            let t = Instant::now();
            let x = self.searcher.collect();
            if x.is_empty() {
                idle += 1;
                if idle > MAX_IDLE_WAVES || Instant::now() >= deadline {
                    break;
                }
                continue;
            }
            let leaves = (x.len() / INPUT_SIZE) as u32;
            let (logits, values) = evaluate(&mut self.session, x)?;
            self.searcher.apply(&logits, &values);
            let wave = t.elapsed() * LEAVES_PER_WAVE / leaves;
            let now = Instant::now();
            if forced || now + wave >= deadline {
                break;
            }
            if settled(&self.searcher.root_visits(), deadline - now, wave) {
                break;
            }
        }
        Ok(())
    }

    fn instant(&mut self, game: &Game, legal: &[u32]) -> Result<Thought, String> {
        let (logits, values) = evaluate(&mut self.session, game.encode())?;
        let action = best_legal(legal, &logits).ok_or_else(|| "yurish topilmadi".to_string())?;
        Ok(Thought {
            mv: uci_of(game, action)?,
            value: values[0] as f64,
            sims: 1,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::{Mutex, MutexGuard, OnceLock};

    fn engine() -> MutexGuard<'static, Engine> {
        static SHARED: OnceLock<Mutex<Engine>> = OnceLock::new();
        let mut e = SHARED
            .get_or_init(|| {
                let model =
                    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../MODELS/rej1.onnx");
                Mutex::new(Engine::load(&model).expect("model yuklanmadi"))
            })
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        e.searcher.new_game();
        e
    }

    #[test]
    fn wdl_softmax_gives_win_minus_loss() {
        assert!(value_from_wdl(&[0.0, 0.0, 0.0]).abs() < 1e-9);
        assert!(value_from_wdl(&[10.0, 0.0, 0.0]) > 0.99);
        assert!(value_from_wdl(&[0.0, 0.0, 10.0]) < -0.99);
    }

    #[test]
    fn answers_within_budget_after_searching() {
        let mut e = engine();
        let moves: Vec<String> = ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        for n in 0..moves.len() {
            let start = Instant::now();
            let t = e.think(None, &moves[..n]).unwrap();
            let took = start.elapsed();
            assert!(took < BUDGET + Duration::from_millis(150), "{n}: {took:?}");
            assert_eq!(t.mv.len(), 4);
            assert!(t.sims > 1, "{n}: {}", t.sims);
        }
    }

    #[test]
    fn finds_the_mates_the_bare_network_missed() {
        let mut e = engine();
        let t = e
            .think(
                Some("1N3b1r/pp2pppp/3k1n2/3p4/3P4/8/PPP1QPPP/R1B1K2R w KQ - 1 17"),
                &[],
            )
            .unwrap();
        assert_eq!(t.mv, "e2e5");
        let t = e
            .think(Some("1n6/8/3Q4/pk2p3/8/1PP5/8/2K5 w - - 7 53"), &[])
            .unwrap();
        assert_eq!(t.mv, "c3c4");
    }

    #[test]
    fn plays_the_only_legal_move_at_once() {
        let mut e = engine();
        let start = Instant::now();
        let t = e.think(Some("k7/1P6/K7/8/8/8/8/8 b - - 0 1"), &[]).unwrap();
        assert_eq!(t.mv, "a8b8");
        assert!(
            start.elapsed() < Duration::from_millis(150),
            "{:?}",
            start.elapsed()
        );
    }

    #[test]
    fn reuses_the_tree_for_the_same_position() {
        let mut e = engine();
        let moves = vec!["e2e4".to_string()];
        let first = e.think(None, &moves).unwrap();
        let second = e.think(None, &moves).unwrap();
        assert!(
            second.sims > first.sims,
            "{} -> {}",
            first.sims,
            second.sims
        );
    }

    #[test]
    fn falls_back_to_the_network_when_the_tree_has_no_move() {
        let mut e = engine();
        let game = replay(None, &[]).unwrap();
        let t = e.instant(&game, &game.legal_actions()).unwrap();
        assert_eq!(t.mv.len(), 4);
        assert_eq!(t.sims, 1);
    }

    #[test]
    fn settles_only_when_the_lead_cannot_be_caught() {
        let ms = Duration::from_millis;
        assert!(settled(&[(1, 40), (2, 10)], ms(20), ms(10)));
        assert!(!settled(&[(1, 40), (2, 30)], ms(20), ms(10)));
        assert!(settled(&[(1, 5)], ms(100), ms(10)));
    }

    #[test]
    fn sees_the_queen_advantage_for_the_side_to_move() {
        let mut e = engine();
        let up = e
            .think(Some("4k3/8/8/8/8/8/8/3QK3 w - - 0 1"), &[])
            .unwrap();
        assert!(up.value > 0.5, "{}", up.value);
        let down = e
            .think(Some("3qk3/8/8/8/8/8/8/4K3 w - - 0 1"), &[])
            .unwrap();
        assert!(down.value < -0.5, "{}", down.value);
    }

    #[test]
    fn takes_mate_in_one() {
        let mut e = engine();
        let t = e
            .think(Some("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"), &[])
            .unwrap();
        assert_eq!(t.mv, "a1a8");
    }

    #[test]
    fn continues_a_game_given_as_moves() {
        let mut e = engine();
        let moves: Vec<String> = ["e2e4", "e7e5", "g1f3"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let t = e.think(None, &moves).unwrap();
        assert_eq!(t.mv.len(), 4);
        assert!(e.think(None, &["e2e5".to_string()]).is_err());
    }

    #[test]
    fn plays_black_moves_from_black_side() {
        let mut e = engine();
        let t = e.think(None, &["e2e4".to_string()]).unwrap();
        let rank = t.mv.as_bytes()[1];
        assert!(rank == b'7' || rank == b'8', "{}", t.mv);
    }
}
