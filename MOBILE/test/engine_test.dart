import 'dart:io';
import 'dart:convert';
import 'dart:typed_data';
import 'package:chess_ai/core/engine/game.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:chess_ai/core/engine/board.dart';

int perft(Board board, int depth) {
  if (depth == 0) return 1;
  final moves = board.legalMoves();
  if (depth == 1) return moves.length;
  var total = 0;
  for (final move in moves) {
    total += perft(board.play(move), depth - 1);
  }
  return total;
}

List<int> digest(Float32List v) {
  var d = 0;
  var n = 0;
  for (var i = 0; i < v.length; i++) {
    if (v[i] == 0) continue;
    n++;
    d = (d * 31 + (i + 1) * (v[i] * 100).round()) % 2147483647;
  }
  return [n, d];
}

void main() {
  test('perft boshlang\'ich pozitsiya', () {
    final board = Board.start();
    expect([for (var d = 1; d <= 4; d++) perft(board, d)], [20, 400, 8902, 197281]);
  });
  test('perft murakkab pozitsiyalar', () {
    expect(perft(Board.fromFen('r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1'), 3), 97862);
    expect(perft(Board.fromFen('8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1'), 5), 674624);
    expect(perft(Board.fromFen('r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1'), 4), 422333);
    expect(perft(Board.fromFen('rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8'), 3), 62379);
  });
  test('Rust dvigateli bilan to\'liq mos', () {
    final games = jsonDecode(utf8.decode(gzip.decode(File('test/data/engine_golden.json.gz').readAsBytesSync()))) as List;
    final buffer = Float32List(inputSize);
    var positions = 0;
    for (final record in games) {
      final start = record['start'] as String?;
      final game = start == null ? Game.start() : Game.fromBoard(Board.fromFen(start));
      for (final step in record['steps'] as List) {
        positions++;
        expect(game.board.toFen(), step['fen']);
        expect(game.legalActions()..sort(), step['legal']);
        expect(game.winner(), step['winner'], reason: step['fen'] as String);
        game.encode(buffer);
        expect(digest(buffer), step['enc'], reason: step['fen'] as String);
        final full = step['full'] as List?;
        if (full != null) {
          final nonzero = [for (var i = 0; i < inputSize; i++) if (buffer[i] != 0) i];
          expect(nonzero, [for (final pair in full) pair[0]]);
        }
        final action = step['action'] as int?;
        if (action != null) game.apply(action);
      }
    }
    expect(positions, greaterThan(17000));
  });
}
