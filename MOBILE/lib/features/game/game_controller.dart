library;

import '../../core/ai/search.dart';
import '../../core/engine/game.dart';
import '../../core/engine/board.dart';
import '../../core/ai/ai_service.dart';
import 'package:flutter/services.dart';
import '../../data/settings_store.dart';
import 'package:flutter/foundation.dart';

typedef SearchMove = Future<Thought> Function(List<int> moves);

enum GamePhase { humanTurn, applying, aiThinking, finished }

class PieceSprite {
  PieceSprite({required this.id, required this.square, required this.kind});

  final int id;
  int square;
  int kind;
  bool captured = false;
}

class AiReadout {
  const AiReadout({required this.evaluation, required this.confidence, required this.elapsedMs});

  final double evaluation;
  final double confidence;
  final int elapsedMs;
}

class GameController extends ChangeNotifier {
  GameController({required this.searchMove, required this.settings, this.animationDuration = const Duration(milliseconds: 260)}) : _humanSide = settings.humanSide {
    _resetSprites();
    _refreshLegal();
  }

  final SearchMove searchMove;
  final SettingsStore settings;
  final Duration animationDuration;
  Game _game = Game.start();
  final List<int> _moves = [];
  int _humanSide;
  int _nextSpriteId = 0;
  int _generation = 0;
  bool _disposed = false;
  final List<PieceSprite> _sprites = [];
  List<int> _legal = const [];
  final Map<int, Set<int>> _targets = {};
  int? _selected;
  int? _lastFrom;
  int? _lastTo;
  int? _promotionFrom;
  int? _promotionTo;
  GamePhase _phase = GamePhase.humanTurn;
  int? _winner;
  bool _resultAcknowledged = true;
  AiReadout? _readout;
  String? _error;

  List<PieceSprite> get sprites => List.unmodifiable(_sprites);

  int get humanSide => _humanSide;

  bool get flipped => _humanSide == black;

  GamePhase get phase => _phase;

  int? get winner => _winner;

  int? get selected => _selected;

  int? get lastFrom => _lastFrom;

  int? get lastTo => _lastTo;

  int? get promotionSquare => _promotionTo;

  AiReadout? get readout => _readout;

  String? get error => _error;

  int get ply => _moves.length;

  int? get checkSquare => _game.board.inCheck ? _game.board.kingSquare(_game.player) : null;

  bool get isHumanTurn => _phase == GamePhase.humanTurn && _game.player == _humanSide;

  bool get hasUnseenResult => _winner != null && !_resultAcknowledged;

  Iterable<int> get selectedTargets => _selected == null ? const [] : (_targets[_selected] ?? const {});

  Future<void> newGame({int? humanSide}) async {
    _generation++;
    _humanSide = humanSide ?? settings.humanSide;
    _game = Game.start();
    _moves.clear();
    _nextSpriteId = 0;
    _resetSprites();
    _selected = null;
    _lastFrom = null;
    _lastTo = null;
    _promotionFrom = null;
    _promotionTo = null;
    _winner = null;
    _resultAcknowledged = true;
    _readout = null;
    _error = null;
    _phase = GamePhase.humanTurn;
    _refreshLegal();
    _notify();
    await _maybeRunAi(_generation);
  }

  Future<void> tapSquare(int square) async {
    if (!isHumanTurn || _winner != null || _promotionTo != null) return;
    final current = _selected;
    if (current != null && (_targets[current]?.contains(square) ?? false)) {
      final options = [for (final m in _legal) if (moveFrom(m) == current && moveTo(m) == square) m];
      if (options.length > 1) {
        _promotionFrom = current;
        _promotionTo = square;
        _notify();
        return;
      }
      await _playHumanMove(options.single);
      return;
    }
    if (_targets.containsKey(square)) {
      _selected = square;
      _haptic(_Haptic.select);
    } else {
      _selected = null;
    }
    _notify();
  }

  Future<void> choosePromotion(int? type) async {
    final from = _promotionFrom;
    final to = _promotionTo;
    _promotionFrom = null;
    _promotionTo = null;
    if (from == null || to == null || type == null) {
      _notify();
      return;
    }
    await _playHumanMove(moveOf(from, to, type));
  }

  void acknowledgeResult() {
    _resultAcknowledged = true;
    _notify();
  }

  void clearError() {
    if (_error == null) return;
    _error = null;
    _notify();
  }

  @override
  void dispose() {
    _disposed = true;
    _generation++;
    super.dispose();
  }

  Future<void> _playHumanMove(int move) async {
    if (!_legal.contains(move)) {
      _error = 'illegal';
      _notify();
      return;
    }
    final generation = _generation;
    _phase = GamePhase.applying;
    _selected = null;
    await _applyMove(move);
    if (_stale(generation)) return;
    _phase = _winner != null ? GamePhase.finished : GamePhase.humanTurn;
    _notify();
    await _maybeRunAi(generation);
  }

  Future<void> _maybeRunAi(int generation) async {
    if (_winner != null || _game.player == _humanSide) return;
    _phase = GamePhase.aiThinking;
    _notify();
    try {
      final thought = await searchMove(List<int>.of(_moves));
      if (_stale(generation)) return;
      if (!_legal.contains(thought.move)) throw const AiException('model legal bo\'lmagan yurish qaytardi');
      _readout = AiReadout(evaluation: -thought.value, confidence: thought.confidence, elapsedMs: thought.elapsedMs);
      await _applyMove(thought.move);
    } catch (e) {
      if (_stale(generation)) return;
      _error = e is AiException ? e.message : '$e';
    }
    if (_stale(generation)) return;
    _phase = _winner != null ? GamePhase.finished : GamePhase.humanTurn;
    _notify();
  }

  Future<void> _applyMove(int move) async {
    final from = moveFrom(move);
    final to = moveTo(move);
    final generation = _generation;
    final moving = _spriteAt(from);
    final type = _game.board.squares[from].abs();
    _spriteAt(to)?.captured = true;
    moving?.square = to;
    if (type == king && (to - from).abs() == 2) _spriteAt(to > from ? from + 3 : from - 4)?.square = (from + to) >> 1;
    _game.play(move);
    _moves.add(move);
    var captured = false;
    for (final sprite in _sprites) {
      if (sprite.captured) {
        captured = true;
        continue;
      }
      final piece = _game.board.squares[sprite.square];
      if (piece == 0) {
        sprite.captured = true;
        captured = true;
      } else {
        sprite.kind = piece;
      }
    }
    _lastFrom = from;
    _lastTo = to;
    _refreshLegal();
    _haptic(captured ? _Haptic.capture : _Haptic.move);
    _notify();
    if (animationDuration > Duration.zero) {
      await Future<void>.delayed(animationDuration);
      if (_stale(generation)) return;
    }
    if (_sprites.any((s) => s.captured)) {
      _sprites.removeWhere((s) => s.captured);
      _notify();
    }
  }

  bool _stale(int generation) => _disposed || generation != _generation;

  PieceSprite? _spriteAt(int square) {
    for (final sprite in _sprites) {
      if (!sprite.captured && sprite.square == square) return sprite;
    }
    return null;
  }

  void _resetSprites() {
    _sprites.clear();
    for (var sq = 0; sq < 64; sq++) {
      final piece = _game.board.squares[sq];
      if (piece != 0) _sprites.add(PieceSprite(id: _nextSpriteId++, square: sq, kind: piece));
    }
  }

  void _refreshLegal() {
    final winner = _game.winner();
    _legal = winner == null ? _game.legalMoves() : const [];
    _targets.clear();
    if (_game.player == _humanSide) {
      for (final move in _legal) {
        _targets.putIfAbsent(moveFrom(move), () => <int>{}).add(moveTo(move));
      }
    }
    if (winner != null && _winner == null) {
      _winner = winner;
      _resultAcknowledged = false;
      _selected = null;
      settings.recordResult(winner: winner, humanSide: _humanSide);
    }
  }

  void _haptic(_Haptic kind) {
    if (!settings.haptics) return;
    switch (kind) {
      case _Haptic.select:
        HapticFeedback.selectionClick();
      case _Haptic.move:
        HapticFeedback.lightImpact();
      case _Haptic.capture:
        HapticFeedback.mediumImpact();
    }
  }

  void _notify() {
    if (_disposed) return;
    notifyListeners();
  }
}

enum _Haptic { select, move, capture }
