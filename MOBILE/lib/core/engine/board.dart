library;

import 'dart:typed_data';

const int white = 1;
const int black = -1;
const int pawn = 1;
const int knight = 2;
const int bishop = 3;
const int rook = 4;
const int queen = 5;
const int king = 6;
const int whiteKingSide = 1;
const int whiteQueenSide = 2;
const int blackKingSide = 4;
const int blackQueenSide = 8;
const List<int> _knightSteps = [17, 15, 10, 6, -6, -10, -15, -17];
const List<List<int>> _rookRays = [[1, 0], [-1, 0], [0, 1], [0, -1]];
const List<List<int>> _bishopRays = [[1, 1], [1, -1], [-1, 1], [-1, -1]];
const List<List<int>> _kingSteps = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];
const String _pieceChars = 'pnbrqk';

int rankOf(int sq) => sq >> 3;

int fileOf(int sq) => sq & 7;

int moveOf(int from, int to, [int promo = 0]) => from | to << 6 | promo << 12;

int moveFrom(int move) => move & 63;

int moveTo(int move) => move >> 6 & 63;

int movePromo(int move) => move >> 12;

String squareName(int sq) => '${'abcdefgh'[fileOf(sq)]}${rankOf(sq) + 1}';

int squareFromName(String name) => (name.codeUnitAt(1) - 49) * 8 + name.codeUnitAt(0) - 97;

String moveUci(int move) {
  final promo = movePromo(move);
  return '${squareName(moveFrom(move))}${squareName(moveTo(move))}${promo == 0 ? '' : _pieceChars[promo - 1]}';
}

final List<int> _zobrist = _zobristTable();

List<int> _zobristTable() {
  var x = 0x9E3779B97F4A7C15;
  int next() {
    x ^= x << 13;
    x ^= x >>> 7;
    x ^= x << 17;
    return x;
  }
  return List<int>.generate(12 * 64 + 1 + 16 + 8, (_) => next(), growable: false);
}

enum Outcome { ongoing, whiteWins, blackWins, draw }

class Board {
  Board._(this.squares, this.turn, this.castling, this.ep, this.halfmove, this.fullmove);

  factory Board.start() => Board.fromFen('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1');

  factory Board.fromFen(String fen) {
    final parts = fen.trim().split(RegExp(r'\s+'));
    if (parts.length < 4) throw FormatException('FEN noto\'g\'ri: $fen');
    final squares = Int8List(64);
    final rows = parts[0].split('/');
    if (rows.length != 8) throw FormatException('FEN noto\'g\'ri: $fen');
    for (var r = 0; r < 8; r++) {
      var f = 0;
      for (final c in rows[r].split('')) {
        final digit = int.tryParse(c);
        if (digit != null) {
          f += digit;
          continue;
        }
        final type = _pieceChars.indexOf(c.toLowerCase()) + 1;
        if (type == 0 || f > 7) throw FormatException('FEN noto\'g\'ri: $fen');
        squares[(7 - r) * 8 + f] = c == c.toUpperCase() ? type : -type;
        f++;
      }
      if (f != 8) throw FormatException('FEN noto\'g\'ri: $fen');
    }
    var castling = 0;
    for (final c in parts[2].split('')) {
      castling |= switch (c) {
        'K' => whiteKingSide,
        'Q' => whiteQueenSide,
        'k' => blackKingSide,
        'q' => blackQueenSide,
        '-' => 0,
        _ => throw FormatException('FEN noto\'g\'ri: $fen'),
      };
    }
    final board = Board._(
      squares,
      parts[1] == 'b' ? black : white,
      castling,
      parts[3] == '-' ? -1 : squareFromName(parts[3]),
      parts.length > 4 ? int.parse(parts[4]) : 0,
      parts.length > 5 ? int.parse(parts[5]) : 1,
    );
    for (final side in [white, black]) {
      if (squares.where((p) => p == side * king).length != 1) throw FormatException('FEN noto\'g\'ri: $fen');
    }
    board._cleanCastling();
    if (board.ep >= 0 && !board._epCapturable()) board.ep = -1;
    if (board.isAttacked(board.kingSquare(-board.turn), board.turn)) throw FormatException('FEN noto\'g\'ri: $fen');
    return board;
  }

  final Int8List squares;
  int turn;
  int castling;
  int ep;
  int halfmove;
  int fullmove;

  Board clone() => Board._(Int8List.fromList(squares), turn, castling, ep, halfmove, fullmove);

  int kingSquare(int side) => squares.indexOf(side * king);

  bool get inCheck => isAttacked(kingSquare(turn), -turn);

  int hash() {
    var h = turn == black ? _zobrist[768] : 0;
    for (var sq = 0; sq < 64; sq++) {
      final p = squares[sq];
      if (p != 0) h ^= _zobrist[((p > 0 ? 0 : 6) + p.abs() - 1) * 64 + sq];
    }
    h ^= _zobrist[769 + castling];
    if (ep >= 0) h ^= _zobrist[785 + fileOf(ep)];
    return h;
  }

  bool isAttacked(int sq, int by) {
    final r = rankOf(sq);
    final f = fileOf(sq);
    final pr = r - by;
    if (pr >= 0 && pr < 8) {
      for (final df in const [-1, 1]) {
        final pf = f + df;
        if (pf >= 0 && pf < 8 && squares[pr * 8 + pf] == by * pawn) return true;
      }
    }
    for (final step in _kingSteps) {
      final tr = r + step[0];
      final tf = f + step[1];
      if (tr >= 0 && tr < 8 && tf >= 0 && tf < 8 && squares[tr * 8 + tf] == by * king) return true;
    }
    for (final step in _knightSteps) {
      final to = sq + step;
      if (to >= 0 && to < 64 && (fileOf(to) - f).abs() <= 2 && squares[to] == by * knight) return true;
    }
    return _rayHits(r, f, _rookRays, by * rook, by * queen) || _rayHits(r, f, _bishopRays, by * bishop, by * queen);
  }

  bool _rayHits(int r, int f, List<List<int>> rays, int a, int b) {
    for (final ray in rays) {
      var tr = r + ray[0];
      var tf = f + ray[1];
      while (tr >= 0 && tr < 8 && tf >= 0 && tf < 8) {
        final p = squares[tr * 8 + tf];
        if (p != 0) {
          if (p == a || p == b) return true;
          break;
        }
        tr += ray[0];
        tf += ray[1];
      }
    }
    return false;
  }

  List<int> legalMoves() {
    final moves = <int>[];
    for (final move in _pseudoMoves()) {
      final next = clone().._place(move);
      if (!next.isAttacked(next.kingSquare(turn), -turn)) moves.add(move);
    }
    return moves;
  }

  List<int> _pseudoMoves() {
    final moves = <int>[];
    for (var sq = 0; sq < 64; sq++) {
      final p = squares[sq] * turn;
      if (p <= 0) continue;
      switch (p) {
        case pawn:
          _pawnMoves(sq, moves);
        case knight:
          for (final step in _knightSteps) {
            final to = sq + step;
            if (to >= 0 && to < 64 && (fileOf(to) - fileOf(sq)).abs() <= 2 && squares[to] * turn <= 0) moves.add(moveOf(sq, to));
          }
        case bishop:
          _slide(sq, _bishopRays, moves);
        case rook:
          _slide(sq, _rookRays, moves);
        case queen:
          _slide(sq, _rookRays, moves);
          _slide(sq, _bishopRays, moves);
        case king:
          for (final step in _kingSteps) {
            final tr = rankOf(sq) + step[0];
            final tf = fileOf(sq) + step[1];
            if (tr >= 0 && tr < 8 && tf >= 0 && tf < 8 && squares[tr * 8 + tf] * turn <= 0) moves.add(moveOf(sq, tr * 8 + tf));
          }
          _castleMoves(sq, moves);
      }
    }
    return moves;
  }

  void _pawnMoves(int sq, List<int> moves) {
    final r = rankOf(sq);
    final f = fileOf(sq);
    final tr = r + turn;
    final last = turn == white ? 7 : 0;
    void add(int to) {
      if (tr == last) {
        for (final promo in const [queen, rook, bishop, knight]) {
          moves.add(moveOf(sq, to, promo));
        }
      } else {
        moves.add(moveOf(sq, to));
      }
    }
    if (squares[tr * 8 + f] == 0) {
      add(tr * 8 + f);
      final start = turn == white ? 1 : 6;
      if (r == start && squares[(r + 2 * turn) * 8 + f] == 0) moves.add(moveOf(sq, (r + 2 * turn) * 8 + f));
    }
    for (final df in const [-1, 1]) {
      final tf = f + df;
      if (tf < 0 || tf > 7) continue;
      final to = tr * 8 + tf;
      if (squares[to] * turn < 0 || to == ep) add(to);
    }
  }

  void _slide(int sq, List<List<int>> rays, List<int> moves) {
    for (final ray in rays) {
      var tr = rankOf(sq) + ray[0];
      var tf = fileOf(sq) + ray[1];
      while (tr >= 0 && tr < 8 && tf >= 0 && tf < 8) {
        final p = squares[tr * 8 + tf] * turn;
        if (p > 0) break;
        moves.add(moveOf(sq, tr * 8 + tf));
        if (p < 0) break;
        tr += ray[0];
        tf += ray[1];
      }
    }
  }

  void _castleMoves(int sq, List<int> moves) {
    final home = turn == white ? 4 : 60;
    if (sq != home || isAttacked(sq, -turn)) return;
    final kingSide = turn == white ? whiteKingSide : blackKingSide;
    final queenSide = turn == white ? whiteQueenSide : blackQueenSide;
    if (castling & kingSide != 0 && squares[sq + 1] == 0 && squares[sq + 2] == 0 && !isAttacked(sq + 1, -turn) && !isAttacked(sq + 2, -turn)) {
      moves.add(moveOf(sq, sq + 2));
    }
    if (castling & queenSide != 0 && squares[sq - 1] == 0 && squares[sq - 2] == 0 && squares[sq - 3] == 0 && !isAttacked(sq - 1, -turn) && !isAttacked(sq - 2, -turn)) {
      moves.add(moveOf(sq, sq - 2));
    }
  }

  void _place(int move) {
    final from = moveFrom(move);
    final to = moveTo(move);
    final p = squares[from];
    final type = p.abs();
    if (type == pawn && to == ep) squares[to - 8 * turn] = 0;
    if (type == king && (to - from).abs() == 2) {
      final rookFrom = to > from ? from + 3 : from - 4;
      squares[(from + to) >> 1] = squares[rookFrom];
      squares[rookFrom] = 0;
    }
    squares[to] = movePromo(move) == 0 ? p : turn * movePromo(move);
    squares[from] = 0;
  }

  Board play(int move) {
    final next = clone();
    final from = moveFrom(move);
    final to = moveTo(move);
    final type = squares[from].abs();
    final reset = type == pawn || squares[to] != 0;
    next._place(move);
    next.ep = -1;
    next.turn = -turn;
    next.halfmove = reset ? 0 : halfmove + 1;
    if (turn == black) next.fullmove = fullmove + 1;
    if (type == king) next.castling &= turn == white ? ~(whiteKingSide | whiteQueenSide) : ~(blackKingSide | blackQueenSide);
    for (final sq in [from, to]) {
      next.castling &= switch (sq) {
        0 => ~whiteQueenSide,
        7 => ~whiteKingSide,
        56 => ~blackQueenSide,
        63 => ~blackKingSide,
        _ => ~0,
      };
    }
    if (type == pawn && (to - from).abs() == 16) {
      next.ep = (from + to) >> 1;
      if (!next._epCapturable()) next.ep = -1;
    }
    return next;
  }

  bool _epCapturable() {
    if (rankOf(ep) != (turn == white ? 5 : 2) || squares[ep - 8 * turn] != -turn * pawn) return false;
    for (final df in const [-1, 1]) {
      final f = fileOf(ep) + df;
      if (f < 0 || f > 7) continue;
      final from = (rankOf(ep) - turn) * 8 + f;
      if (squares[from] != turn * pawn) continue;
      final next = clone().._place(moveOf(from, ep));
      if (!next.isAttacked(next.kingSquare(turn), -turn)) return true;
    }
    return false;
  }

  void _cleanCastling() {
    if (squares[4] != king || squares[7] != rook) castling &= ~whiteKingSide;
    if (squares[4] != king || squares[0] != rook) castling &= ~whiteQueenSide;
    if (squares[60] != -king || squares[63] != -rook) castling &= ~blackKingSide;
    if (squares[60] != -king || squares[56] != -rook) castling &= ~blackQueenSide;
  }

  bool get insufficientMaterial {
    var knights = 0;
    var bishopColors = 0;
    for (var sq = 0; sq < 64; sq++) {
      switch (squares[sq].abs()) {
        case pawn || rook || queen:
          return false;
        case knight:
          knights++;
        case bishop:
          bishopColors |= 1 << ((fileOf(sq) + rankOf(sq)) & 1);
      }
    }
    if (bishopColors == 0) return knights <= 1;
    return knights == 0 && bishopColors != 3;
  }

  Outcome outcome() {
    if (legalMoves().isEmpty) {
      if (!inCheck) return Outcome.draw;
      return turn == white ? Outcome.blackWins : Outcome.whiteWins;
    }
    if (insufficientMaterial || halfmove >= 100) return Outcome.draw;
    return Outcome.ongoing;
  }

  String toFen() {
    final rows = <String>[];
    for (var r = 7; r >= 0; r--) {
      var row = '';
      var empty = 0;
      for (var f = 0; f < 8; f++) {
        final p = squares[r * 8 + f];
        if (p == 0) {
          empty++;
          continue;
        }
        if (empty > 0) row += '$empty';
        empty = 0;
        final c = _pieceChars[p.abs() - 1];
        row += p > 0 ? c.toUpperCase() : c;
      }
      rows.add(empty > 0 ? '$row$empty' : row);
    }
    final rights = [
      if (castling & whiteKingSide != 0) 'K',
      if (castling & whiteQueenSide != 0) 'Q',
      if (castling & blackKingSide != 0) 'k',
      if (castling & blackQueenSide != 0) 'q',
    ].join();
    return '${rows.join('/')} ${turn == white ? 'w' : 'b'} ${rights.isEmpty ? '-' : rights} ${ep < 0 ? '-' : squareName(ep)} $halfmove $fullmove';
  }
}
