import 'package:chess_ai/core/ai/search.dart';
import 'package:chess_ai/core/engine/game.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:chess_ai/core/ai/evaluator.dart';
import 'package:chess_ai/core/engine/board.dart';

List<int> line(List<String> ucis) {
  var board = Board.start();
  final moves = <int>[];
  for (final uci in ucis) {
    final move = board.legalMoves().firstWhere((m) => moveUci(m) == uci);
    moves.add(move);
    board = board.play(move);
  }
  return moves;
}

void main() {
  const budget = Duration(milliseconds: 40);
  test('legal yurish qaytaradi va vaqtga sig\'adi', () {
    final searcher = Searcher(UniformEvaluator(), budget: budget);
    final t = searcher.think(const []);
    expect(Board.start().legalMoves(), contains(t.move));
    expect(t.sims, greaterThan(8));
    expect(t.elapsedMs, lessThan(budget.inMilliseconds + 60));
    expect(t.confidence, inInclusiveRange(0.0, 1.0));
  });
  test('bir yurishda matni darhol topadi', () {
    final evaluator = UniformEvaluator();
    final t = Searcher(evaluator, budget: budget).think(line(['f2f3', 'e7e5', 'g2g4']));
    expect(moveUci(t.move), 'd8h4');
    expect(t.value, 1);
    expect(evaluator.evaluations, 0);
  });
  test('daraxtni qayta ishlatish bilan butun partiya legal', () {
    final searcher = Searcher(UniformEvaluator(), budget: const Duration(milliseconds: 5));
    final game = Game.start();
    final moves = <int>[];
    while (game.winner() == null && moves.length < 160) {
      final t = searcher.think(moves);
      expect(game.legalMoves(), contains(t.move), reason: game.board.toFen());
      moves.add(t.move);
      game.play(t.move);
    }
  });
  test('yagona yurishda bitta baholash', () {
    final evaluator = UniformEvaluator();
    final t = Searcher(evaluator, budget: budget).think(line(['e2e4', 'f7f6', 'd1h5']));
    expect(moveUci(t.move), 'g7g6');
    expect(evaluator.evaluations, 1);
  });
}
