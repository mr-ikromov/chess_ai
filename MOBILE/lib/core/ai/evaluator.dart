library;

import 'dart:math';
import 'dart:typed_data';
import '../engine/game.dart';

abstract class Evaluator {
  int get maxBatch;

  Float32List get input;

  Float32List get policyLogits;

  Float32List get values;

  void run(int batch);

  void dispose();
}

double wdlToValue(double win, double draw, double loss) {
  final top = max(win, max(draw, loss));
  final w = exp(win - top);
  final d = exp(draw - top);
  final l = exp(loss - top);
  return (w - l) / (w + d + l);
}

class UniformEvaluator implements Evaluator {
  UniformEvaluator({this.maxBatch = 8}) : input = Float32List(maxBatch * inputSize), policyLogits = Float32List(maxBatch * actionSize), values = Float32List(maxBatch);

  @override
  final int maxBatch;

  @override
  final Float32List input;

  @override
  final Float32List policyLogits;

  @override
  final Float32List values;

  int evaluations = 0;

  @override
  void run(int batch) {
    evaluations += batch;
  }

  @override
  void dispose() {}
}
