library;

import 'board.dart';
import 'dart:typed_data';

const int historySteps = 8;
const int sqFeatures = 13 + 12 * historySteps;
const int inputSize = 64 * sqFeatures + 8;
const int actionSize = 64 * 73;
const int maxPlies = 512;
const List<List<int>> _queenDirs = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
const List<List<int>> _knightDirs = [[2, 1], [1, 2], [-1, 2], [-2, 1], [-2, -1], [-1, -2], [1, -2], [2, -1]];

int moveToAction(int move, bool flip) {
  final from = flip ? moveFrom(move) ^ 56 : moveFrom(move);
  final to = flip ? moveTo(move) ^ 56 : moveTo(move);
  final dr = rankOf(to) - rankOf(from);
  final dc = fileOf(to) - fileOf(from);
  final promo = movePromo(move);
  if (promo == knight || promo == bishop || promo == rook) return from * 73 + 64 + (dc == 0 ? 0 : (dc < 0 ? 1 : 2)) * 3 + promo - knight;
  for (var k = 0; k < 8; k++) {
    if (_knightDirs[k][0] == dr && _knightDirs[k][1] == dc) return from * 73 + 56 + k;
  }
  final dist = dr.abs() > dc.abs() ? dr.abs() : dc.abs();
  final dir = _queenDirs.indexWhere((d) => d[0] == dr.sign && d[1] == dc.sign);
  return from * 73 + dir * 7 + dist - 1;
}

class Game {
  Game._(this.board, this.hashes, this.history, this.ply);

  factory Game.start() => Game.fromBoard(Board.start());

  factory Game.fromBoard(Board board) => Game._(board, [board.hash()], [], 0);

  Board board;
  final List<int> hashes;
  final List<Int8List> history;
  int ply;

  int get player => board.turn;

  Game clone() => Game._(board, List<int>.of(hashes), List<Int8List>.of(history), ply);

  List<int> legalMoves() => board.legalMoves();

  List<int> legalActions() {
    final flip = board.turn == black;
    return [for (final move in board.legalMoves()) moveToAction(move, flip)];
  }

  int? moveOfAction(int action) {
    final flip = board.turn == black;
    for (final move in board.legalMoves()) {
      if (moveToAction(move, flip) == action) return move;
    }
    return null;
  }

  int _repeats() {
    final current = hashes.last;
    return hashes.where((h) => h == current).length;
  }

  int? ruleWinner() {
    return switch (board.outcome()) {
      Outcome.whiteWins => white,
      Outcome.blackWins => black,
      Outcome.draw => 0,
      Outcome.ongoing => _repeats() >= 3 ? 0 : null,
    };
  }

  int? winner() => ruleWinner() ?? (ply >= maxPlies ? 0 : null);

  void play(int move) {
    history.insert(0, board.squares);
    if (history.length > historySteps) history.removeLast();
    board = board.play(move);
    ply++;
    hashes.add(board.hash());
  }

  void apply(int action) {
    final move = moveOfAction(action);
    if (move == null) throw StateError('action $action legal emas');
    play(move);
  }

  void encode(Float32List out, [int offset = 0]) {
    out.fillRange(offset, offset + inputSize, 0);
    final me = board.turn;
    final flip = me == black ? 56 : 0;
    void put(Int8List squares, int plane) {
      for (var sq = 0; sq < 64; sq++) {
        final p = squares[sq];
        if (p == 0) continue;
        out[offset + (sq ^ flip) * sqFeatures + plane + (p * me > 0 ? 0 : 6) + p.abs() - 1] = 1;
      }
    }
    put(board.squares, 0);
    for (var h = 0; h < history.length; h++) {
      put(history[h], 13 + h * 12);
    }
    if (board.ep >= 0) out[offset + (board.ep ^ flip) * sqFeatures + 12] = 1;
    final g = offset + 64 * sqFeatures;
    final mine = me == white ? whiteKingSide : blackKingSide;
    final theirs = me == white ? blackKingSide : whiteKingSide;
    final repeats = _repeats();
    out[g] = board.castling & mine != 0 ? 1 : 0;
    out[g + 1] = board.castling & (mine << 1) != 0 ? 1 : 0;
    out[g + 2] = board.castling & theirs != 0 ? 1 : 0;
    out[g + 3] = board.castling & (theirs << 1) != 0 ? 1 : 0;
    out[g + 4] = (board.halfmove < 100 ? board.halfmove : 100) / 100;
    out[g + 5] = repeats >= 2 ? 1 : 0;
    out[g + 6] = repeats >= 3 ? 1 : 0;
    out[g + 7] = board.inCheck ? 1 : 0;
  }
}
