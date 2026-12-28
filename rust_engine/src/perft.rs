use crate::board::Board;

pub fn perft(board: &mut Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = board.legal_moves();
    if depth == 1 {
        return moves.len() as u64;
    }
    let mut nodes = 0u64;
    for mv in moves {
        let undo = board.make_move(mv);
        nodes += perft(board, depth - 1);
        board.unmake_move(mv, undo);
    }
    nodes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perft_depth_zero_is_one() {
        let mut b = Board::startpos();
        assert_eq!(perft(&mut b, 0), 1);
        let mut m = Board::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        assert_eq!(
            perft(&mut m, 0),
            1,
            "terminal pozitsiyada ham 1 bo'lishi kerak"
        );
        assert_eq!(perft(&mut m, 1), 0, "matda yurish bo'lmasligi kerak");
    }

    #[test]
    fn perft_startpos() {
        let mut b = Board::startpos();
        assert_eq!(perft(&mut b, 1), 20);
        assert_eq!(perft(&mut b, 2), 400);
        assert_eq!(perft(&mut b, 3), 8_902);
        assert_eq!(perft(&mut b, 4), 197_281);
        assert_eq!(perft(&mut b, 5), 4_865_609);
    }

    #[test]
    fn perft_kiwipete() {
        let mut b =
            Board::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
                .unwrap();
        assert_eq!(perft(&mut b, 1), 48);
        assert_eq!(perft(&mut b, 2), 2_039);
        assert_eq!(perft(&mut b, 3), 97_862);
        assert_eq!(perft(&mut b, 4), 4_085_603);
    }

    #[test]
    fn perft_position3() {
        let mut b = Board::from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1").unwrap();
        assert_eq!(perft(&mut b, 1), 14);
        assert_eq!(perft(&mut b, 2), 191);
        assert_eq!(perft(&mut b, 3), 2_812);
        assert_eq!(perft(&mut b, 4), 43_238);
        assert_eq!(perft(&mut b, 5), 674_624);
    }

    #[test]
    fn perft_position4() {
        let mut b =
            Board::from_fen("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1")
                .unwrap();
        assert_eq!(perft(&mut b, 1), 6);
        assert_eq!(perft(&mut b, 2), 264);
        assert_eq!(perft(&mut b, 3), 9_467);
        assert_eq!(perft(&mut b, 4), 422_333);
    }

    #[test]
    fn perft_position5() {
        let mut b =
            Board::from_fen("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8").unwrap();
        assert_eq!(perft(&mut b, 1), 44);
        assert_eq!(perft(&mut b, 2), 1_486);
        assert_eq!(perft(&mut b, 3), 62_379);
        assert_eq!(perft(&mut b, 4), 2_103_487);
    }
}

#[cfg(test)]
mod deep_audit {
    use super::*;

    #[test]
    fn deep_perft_external_truth() {
        let cases: &[(&str, u32, u64)] = &[
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                6,
                119_060_324,
            ),
            (
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                5,
                193_690_690,
            ),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6, 11_030_083),
            (
                "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
                5,
                15_833_292,
            ),
            (
                "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
                5,
                89_941_194,
            ),
            (
                "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
                1,
                46,
            ),
            (
                "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
                2,
                2_079,
            ),
            (
                "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
                3,
                89_890,
            ),
            (
                "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
                4,
                3_894_594,
            ),
            (
                "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
                5,
                164_075_551,
            ),
        ];
        for &(fen, d, want) in cases {
            let mut b = Board::from_fen(fen).unwrap();
            let got = perft(&mut b, d);
            println!(
                "d={} kutilgan={} olingan={} {}",
                d,
                want,
                got,
                if got == want { "OK" } else { "XATO" }
            );
            assert_eq!(got, want, "perft({d}) {fen}");
        }
    }
}
