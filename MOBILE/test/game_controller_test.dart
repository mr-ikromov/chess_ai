import 'package:chess_ai/core/ai/search.dart';
import 'package:chess_ai/core/engine/game.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:chess_ai/core/engine/board.dart';
import 'package:chess_ai/data/settings_store.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:chess_ai/features/game/game_controller.dart';

Future<SettingsStore> store({int side = white}) async {
  SharedPreferences.setMockInitialValues(<String, Object>{'haptics': false, 'human_side': side});
  return SettingsStore.load();
}

SearchMove scripted(List<String> replies) {
  var next = 0;
  return (moves) async {
    final game = Game.start();
    for (final m in moves) {
      game.play(m);
    }
    final uci = next < replies.length ? replies[next++] : null;
    final move = game.legalMoves().firstWhere((m) => uci == null || moveUci(m) == uci);
    return Thought(move: move, value: 0.25, confidence: 0.5, sims: 10, elapsedMicros: 1000);
  };
}

Future<void> tapMove(GameController c, String uci) async {
  await c.tapSquare(squareFromName(uci.substring(0, 2)));
  await c.tapSquare(squareFromName(uci.substring(2, 4)));
}

int? kindAt(GameController c, String square) {
  for (final s in c.sprites) {
    if (s.square == squareFromName(square)) return s.kind;
  }
  return null;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  test('yangi o\'yin: 32 dona, navbat odamda', () async {
    final c = GameController(searchMove: scripted([]), settings: await store(), animationDuration: Duration.zero);
    expect(c.sprites.length, 32);
    expect(c.isHumanTurn, isTrue);
    await c.tapSquare(squareFromName('e2'));
    expect(c.selectedTargets.toSet(), {squareFromName('e3'), squareFromName('e4')});
  });
  test('odam yuradi, AI javob beradi, baho odam nuqtai nazaridan', () async {
    final c = GameController(searchMove: scripted(['e7e5']), settings: await store(), animationDuration: Duration.zero);
    await tapMove(c, 'e2e4');
    expect(kindAt(c, 'e4'), pawn);
    expect(kindAt(c, 'e5'), -pawn);
    expect(c.readout!.evaluation, -0.25);
    expect(c.isHumanTurn, isTrue);
  });
  test('urilgan dona olib tashlanadi, rokirovkada ruh ham yuradi', () async {
    final c = GameController(searchMove: scripted(['e7e5', 'b8c6', 'g8f6', 'f6e4']), settings: await store(), animationDuration: Duration.zero);
    await tapMove(c, 'e2e4');
    await tapMove(c, 'g1f3');
    await tapMove(c, 'f1c4');
    await tapMove(c, 'e1g1');
    expect(kindAt(c, 'g1'), king);
    expect(kindAt(c, 'f1'), rook);
    expect(kindAt(c, 'h1'), isNull);
    expect(kindAt(c, 'e4'), -knight);
    expect(c.sprites.length, 31);
  });
  test('qora tomon: AI birinchi yuradi va doska aylanadi', () async {
    final c = GameController(searchMove: scripted(['d2d4']), settings: await store(side: black), animationDuration: Duration.zero);
    await c.newGame();
    expect(c.flipped, isTrue);
    expect(kindAt(c, 'd4'), pawn);
    expect(c.isHumanTurn, isTrue);
  });
  test('piyoda aylanishi tanlov bilan', () async {
    final c = GameController(searchMove: scripted(['a7a6', 'a6a5', 'a5a4', 'b7b6']), settings: await store(), animationDuration: Duration.zero);
    for (final uci in ['h2h4', 'h4h5', 'h5h6', 'h6g7']) {
      await tapMove(c, uci);
    }
    await tapMove(c, 'g7h8');
    expect(c.promotionSquare, squareFromName('h8'));
    await c.choosePromotion(knight);
    expect(kindAt(c, 'h8'), knight);
  });
  test('mot natijasi statistikaga yoziladi', () async {
    final settings = await store();
    final c = GameController(searchMove: scripted(['e7e5', 'd8h4']), settings: settings, animationDuration: Duration.zero);
    await tapMove(c, 'f2f3');
    await tapMove(c, 'g2g4');
    expect(c.winner, black);
    expect(c.phase, GamePhase.finished);
    expect(settings.losses, 1);
  });
}
