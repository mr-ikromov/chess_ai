library;

import 'evaluator.dart';
import 'dart:typed_data';
import '../engine/game.dart';
import 'package:onnxruntime_ffi/onnxruntime_ffi.dart';

class OnnxEvaluator implements Evaluator {
  OnnxEvaluator._(this._session, this._options, this._runner, this.maxBatch) : values = Float32List(maxBatch);

  factory OnnxEvaluator.fromBytes(Uint8List model, {required int maxBatch, required int threads}) {
    OrtEnv.instance.init();
    final options = OrtSessionOptions()
      ..setIntraOpNumThreads(threads)
      ..setInterOpNumThreads(1)
      ..setSessionGraphOptimizationLevel(GraphOptimizationLevel.ortEnableAll);
    final session = OrtSession.fromBuffer(model, options);
    final runner = OrtFloatRunner(
      sessionAddress: session.address,
      inputName: 'x',
      outputNames: const ['policy_logits', 'wdl_logits'],
      maxBatch: maxBatch,
      inputRowSize: inputSize,
      outputRowSizes: const [actionSize, 3],
    );
    return OnnxEvaluator._(session, options, runner, maxBatch);
  }

  final OrtSession _session;
  final OrtSessionOptions _options;
  final OrtFloatRunner _runner;
  bool _disposed = false;

  @override
  final int maxBatch;

  @override
  final Float32List values;

  @override
  Float32List get input => _runner.input;

  @override
  Float32List get policyLogits => _runner.output(0);

  @override
  void run(int batch) {
    _runner.run(batch);
    final wdl = _runner.output(1);
    for (var i = 0; i < batch; i++) {
      values[i] = wdlToValue(wdl[i * 3], wdl[i * 3 + 1], wdl[i * 3 + 2]);
    }
  }

  @override
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _runner.release();
    _session.release();
    _options.release();
  }
}
