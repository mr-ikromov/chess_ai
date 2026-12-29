use crate::chess::board::Board;
use crate::chess::types::Color;
use crate::chess::game::Outcome;

pub const MAX_PLIES: u32 = 512;
pub const HISTORY_LEN: usize = 8;

#[derive(Clone)]
pub struct Game {
    pub board: Board,
    pub history: Vec<u64>,

    pub board_history: Vec<Board>,
    pub ply_count: u32,
}

impl Default for Game {
    fn default() -> Self {
        Self::new()
    }
}

impl Game {
    pub fn new() -> Game {
        let board = Board::startpos();
        let h = board.zobrist_hash();
        Game {
            board,
            history: vec![h],
            board_history: Vec::new(),
            ply_count: 0,
        }
    }

    pub fn from_board(board: Board) -> Game {
        let h = board.zobrist_hash();
        Game {
            board,
            history: vec![h],
            board_history: Vec::new(),
            ply_count: 0,
        }
    }

    #[inline]
    pub fn player(&self) -> i8 {
        if self.board.turn == Color::White {
            1
        } else {
            -1
        }
    }

    #[cfg(test)]
    pub fn ply(&self) -> u32 {
        self.ply_count
    }

    pub fn legal_actions(&self) -> Vec<u32> {
        self.board.legal_actions()
    }

    pub fn is_threefold(&self) -> bool {
        let cur = *self.history.last().unwrap();
        self.history.iter().filter(|&&h| h == cur).count() >= 3
    }

    pub fn is_twofold(&self) -> bool {
        let cur = *self.history.last().unwrap();
        self.history.iter().filter(|&&h| h == cur).count() >= 2
    }

    pub fn winner(&self) -> Option<i8> {
        self.rule_winner()
            .or((self.ply_count >= MAX_PLIES).then_some(0))
    }

    pub fn rule_winner(&self) -> Option<i8> {
        match self.board.outcome() {
            Outcome::WhiteWins => Some(1),
            Outcome::BlackWins => Some(-1),
            Outcome::Draw => Some(0),
            Outcome::Ongoing => self.is_threefold().then_some(0),
        }
    }

    pub fn apply(&mut self, action: u32) -> Result<(), String> {
        let mv = self
            .board
            .action_to_move(action)
            .ok_or_else(|| format!("action {} legal emas", action))?;
        self.board_history.insert(0, self.board.clone());
        if self.board_history.len() > HISTORY_LEN {
            self.board_history.pop();
        }
        self.board.make_move(mv);
        self.ply_count += 1;
        self.history.push(self.board.zobrist_hash());
        Ok(())
    }

    pub fn encode(&self) -> Vec<f32> {
        self.board
            .encode_full_boards(&self.board_history, self.is_twofold(), self.is_threefold())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chess::encoding::HISTORY_STEPS;

    fn action_for(game: &Game, uci: &str) -> u32 {
        let flip = game.board.turn == Color::Black;
        let mv = game
            .board
            .legal_moves()
            .into_iter()
            .find(|m| m.to_uci() == uci)
            .unwrap_or_else(|| panic!("{} legal emas: {}", uci, game.board.to_fen()));
        crate::chess::encoding::move_to_action(&mv, flip) as u32
    }

    #[test]
    fn default_matches_new() {
        let a = Game::default();
        let b = Game::new();
        assert_eq!(a.board.to_fen(), b.board.to_fen());
        assert_eq!(a.ply(), b.ply());
        assert_eq!(a.history.len(), b.history.len());
    }

    #[test]
    fn new_game_starts_from_startpos() {
        let g = Game::new();
        assert_eq!(g.ply(), 0);
        assert_eq!(g.player(), 1);
        assert_eq!(
            g.history.len(),
            1,
            "boshlang'ich zobrist tarixga qo'shilmadi"
        );
        assert!(g.board_history.is_empty());
        assert_eq!(g.winner(), None);
    }

    #[test]
    fn apply_advances_ply_player_and_history() {
        let mut g = Game::new();
        let a = action_for(&g, "e2e4");
        g.apply(a).unwrap();
        assert_eq!(g.ply(), 1);
        assert_eq!(g.player(), -1, "navbat almashmadi");
        assert_eq!(g.history.len(), 2);
        assert_eq!(g.board_history.len(), 1, "board snapshot saqlanmadi");
        assert!(g.board_history[0].to_fen().starts_with("rnbqkbnr/pppppppp"));
    }

    #[test]
    fn failed_apply_leaves_state_untouched() {
        let mut g = Game::new();
        let before_fen = g.board.to_fen();
        let before_hist = g.board_history.len();
        let before_zobrist = g.history.len();
        assert!(g.apply(4671).is_err());
        assert_eq!(g.board.to_fen(), before_fen);
        assert_eq!(
            g.board_history.len(),
            before_hist,
            "xato apply tarixga yozdi"
        );
        assert_eq!(g.history.len(), before_zobrist);
        assert_eq!(g.ply(), 0);
    }

    #[test]
    fn board_history_window_is_bounded_and_ordered() {
        let mut g = Game::new();
        let mut fens = Vec::new();
        for _ in 0..12 {
            fens.push(g.board.to_fen());
            let acts = g.legal_actions();
            g.apply(acts[0]).unwrap();
        }
        assert_eq!(
            g.board_history.len(),
            HISTORY_STEPS,
            "oyna 8 dan farq qiladi"
        );
        assert_eq!(g.board_history[0].to_fen(), fens[fens.len() - 1]);
        assert_eq!(g.board_history[1].to_fen(), fens[fens.len() - 2]);
        assert_eq!(g.board_history[7].to_fen(), fens[fens.len() - 8]);
    }

    #[test]
    fn threefold_repetition_is_detected() {
        let mut g = Game::new();
        for uci in [
            "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8",
        ] {
            let a = action_for(&g, uci);
            g.apply(a).unwrap();
        }
        assert!(g.is_twofold());
        assert!(g.is_threefold(), "3-takror aniqlanmadi");
        assert_eq!(g.winner(), Some(0), "3-takror durang bermadi");
    }

    #[test]
    fn twofold_precedes_threefold() {
        let mut g = Game::new();
        assert!(!g.is_twofold());
        for uci in ["g1f3", "g8f6", "f3g1", "f6g8"] {
            let a = action_for(&g, uci);
            g.apply(a).unwrap();
        }
        assert!(g.is_twofold(), "2-takror aniqlanmadi");
        assert!(!g.is_threefold(), "erta 3-takror");
    }

    #[test]
    fn from_board_resets_counters() {
        let b = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 7 42").unwrap();
        let g = Game::from_board(b);
        assert_eq!(g.ply(), 0, "from_board ply'ni nollamadi");
        assert_eq!(g.history.len(), 1);
        assert!(g.board_history.is_empty());
    }

    #[test]
    fn checkmate_and_stalemate_are_reported() {
        let mate = Game::from_board(
            Board::from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
                .unwrap(),
        );
        assert_eq!(mate.winner(), Some(-1));
        let stale = Game::from_board(Board::from_fen("k7/8/1Q6/2K5/8/8/8/8 b - - 0 1").unwrap());
        assert_eq!(stale.winner(), Some(0));
    }

    #[test]
    fn max_plies_forces_a_draw() {
        let mut g = Game::from_board(Board::startpos());
        g.ply_count = MAX_PLIES - 1;
        assert_eq!(g.winner(), None, "chegaraga yetmasdan durang berildi");
        g.ply_count = MAX_PLIES;
        assert_eq!(g.winner(), Some(0), "MAX_PLIES da durang berilmadi");
    }

    #[test]
    fn encode_matches_expected_size() {
        let g = Game::new();
        assert_eq!(g.encode().len(), crate::chess::encoding::INPUT_SIZE);
    }
}
