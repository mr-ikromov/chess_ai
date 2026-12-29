import 'dart:io';
import 'dart:convert';
import 'package:chess_ai/core/engine/game.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:chess_ai/core/ai/onnx_evaluator.dart';

void main() {
  test('ONNX model Python bilan bir xil javob beradi', () {
    final cases = jsonDecode(File('test/data/model_golden.json').readAsStringSync()) as List;
    final evaluator = OnnxEvaluator.fromBytes(File('assets/models/rej1.onnx').readAsBytesSync(), maxBatch: 8, threads: 2);
    for (final c in cases) {
      final game = Game.start();
      for (final a in c['actions'] as List) {
        game.apply(a as int);
      }
      game.encode(evaluator.input);
      evaluator.run(1);
      final legal = (c['legal'] as List).cast<int>();
      expect(game.legalActions()..sort(), legal);
      final logits = (c['logits'] as List).cast<num>();
      for (var i = 0; i < legal.length; i++) {
        expect(evaluator.policyLogits[legal[i]], closeTo(logits[i], 2e-3));
      }
    }
    evaluator.dispose();
  }, skip: Platform.environment['ORT_LIB'] == null ? 'ORT_LIB berilmagan' : null);
}
