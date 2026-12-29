library;

import 'dart:io';
import 'dart:async';
import 'search.dart';
import 'dart:isolate';
import 'ai_config.dart';
import 'dart:typed_data';
import 'onnx_evaluator.dart';
import 'package:flutter/services.dart';

const String _modelAsset = 'assets/models/rej1.onnx';

class AiException implements Exception {
  const AiException(this.message);

  final String message;

  @override
  String toString() => 'AiException: $message';
}

class AiService {
  AiService._(this._isolate, this._commands, this._responses);

  final Isolate _isolate;
  final SendPort _commands;
  final ReceivePort _responses;
  final Map<int, Completer<Thought>> _pending = {};
  int _nextId = 1;
  bool _disposed = false;

  static Future<Uint8List> loadModel() async {
    final data = await rootBundle.load(_modelAsset);
    return data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
  }

  static Future<AiService> start(Uint8List model) async {
    final responses = ReceivePort();
    final threads = (Platform.numberOfProcessors ~/ 2).clamp(1, AiConfig.maxThreads);
    final isolate = await Isolate.spawn(_isolateMain, [responses.sendPort, TransferableTypedData.fromList([model]), threads], debugName: 'chess-ai', errorsAreFatal: true);
    final stream = responses.asBroadcastStream();
    final first = await stream.first as List<Object?>;
    if (first[0] != null) {
      isolate.kill(priority: Isolate.immediate);
      responses.close();
      throw AiException(first[0] as String);
    }
    final service = AiService._(isolate, first[1] as SendPort, responses);
    stream.listen(service._onMessage);
    return service;
  }

  void _onMessage(dynamic raw) {
    final message = raw as List<Object?>;
    final completer = _pending.remove(message[0] as int);
    if (completer == null) return;
    if (message[1] is String) {
      completer.completeError(AiException(message[1] as String));
      return;
    }
    completer.complete(Thought(move: message[1] as int, value: message[2] as double, confidence: message[3] as double, sims: message[4] as int, elapsedMicros: message[5] as int));
  }

  Future<Thought> think(List<int> moves) {
    if (_disposed) throw StateError('AiService yopilgan');
    final id = _nextId++;
    final completer = Completer<Thought>();
    _pending[id] = completer;
    _commands.send([id, Int32List.fromList(moves)]);
    return completer.future;
  }

  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _commands.send(null);
    for (final completer in _pending.values) {
      completer.completeError(const AiException('AI to\'xtatildi'));
    }
    _pending.clear();
    _responses.close();
    _isolate.kill(priority: Isolate.beforeNextEvent);
  }
}

void _isolateMain(List<Object?> boot) {
  final responses = boot[0] as SendPort;
  final OnnxEvaluator evaluator;
  try {
    evaluator = OnnxEvaluator.fromBytes((boot[1] as TransferableTypedData).materialize().asUint8List(), maxBatch: AiConfig.leafBatch, threads: boot[2] as int);
  } catch (e) {
    responses.send(['Modelni yuklab bo\'lmadi: $e']);
    return;
  }
  final searcher = Searcher(evaluator, budget: AiConfig.budget);
  searcher.think(const []);
  final commands = ReceivePort();
  responses.send([null, commands.sendPort]);
  commands.listen((dynamic raw) {
    if (raw == null) {
      evaluator.dispose();
      commands.close();
      return;
    }
    final message = raw as List<Object?>;
    try {
      final t = searcher.think(message[1] as Int32List);
      responses.send([message[0], t.move, t.value, t.confidence, t.sims, t.elapsedMicros]);
    } catch (e) {
      responses.send([message[0], 'Qidiruv xatosi: $e']);
    }
  });
}
