library;

import 'dart:math';
import 'evaluator.dart';
import '../engine/game.dart';
import '../engine/board.dart';

class Thought {
  const Thought({required this.move, required this.value, required this.confidence, required this.sims, required this.elapsedMicros});

  final int move;
  final double value;
  final double confidence;
  final int sims;
  final int elapsedMicros;

  int get elapsedMs => elapsedMicros ~/ 1000;
}

class _Node {
  _Node(this.prior);

  final double prior;
  int player = 0;
  int visits = 0;
  double valueSum = 0;
  int vloss = 0;
  List<int> actions = const [];
  List<int> kids = const [];
  bool expanded = false;
  double? terminal;
  bool pending = false;
}

class _Pending {
  _Pending(this.path, this.leaf, this.game, this.root, this.legal);

  final List<int> path;
  final int leaf;
  final Game game;
  final bool root;
  final List<int> legal;
}

class Searcher {
  Searcher(this.evaluator, {this.budget = const Duration(milliseconds: 300), this.cPuct = 1.6, this.fpu = 0.2}) : leaves = evaluator.maxBatch;

  final Evaluator evaluator;
  final Duration budget;
  final double cPuct;
  final double fpu;
  final int leaves;
  List<_Node> _nodes = [_Node(1)];
  Game _game = Game.start();
  final List<_Pending> _pending = [];
  bool _rootDone = false;
  List<int> _lastMoves = const [];

  Thought think(List<int> moves) {
    final watch = Stopwatch()..start();
    final game = Game.start();
    final actions = <int>[];
    for (final move in moves) {
      actions.add(moveToAction(move, game.player == black));
      game.play(move);
    }
    final legal = game.legalActions();
    if (legal.isEmpty || game.winner() != null) throw StateError('yurish topilmadi');
    for (final action in legal) {
      final next = game.clone()..apply(action);
      if (next.ruleWinner() == game.player) return Thought(move: game.moveOfAction(action)!, value: 1, confidence: 1, sims: 0, elapsedMicros: watch.elapsedMicroseconds);
    }
    _setPosition(game, moves, actions);
    final deadline = budget.inMicroseconds;
    final forced = legal.length == 1;
    var idle = 0;
    while (true) {
      final started = watch.elapsedMicroseconds;
      final batch = _collect();
      if (batch == 0) {
        idle++;
        if (idle > 1000 || watch.elapsedMicroseconds >= deadline) break;
        continue;
      }
      final root = !_rootDone;
      evaluator.run(batch);
      _apply();
      final now = watch.elapsedMicroseconds;
      if (forced || now >= deadline) break;
      if (root) continue;
      final wave = (now - started) * leaves ~/ batch;
      if (now + wave >= deadline || _settled(deadline - now, wave)) break;
    }
    final root = _nodes[0];
    var best = 0;
    var total = 0;
    for (var i = 0; i < root.kids.length; i++) {
      final a = _nodes[root.kids[i]];
      final b = _nodes[root.kids[best]];
      total += a.visits;
      if (a.visits > b.visits || (a.visits == b.visits && a.prior > b.prior)) best = i;
    }
    final visits = _nodes[root.kids[best]].visits;
    return Thought(
      move: game.moveOfAction(root.actions[best])!,
      value: root.visits > 0 ? root.valueSum / root.visits : 0,
      confidence: total > 0 ? visits / total : 1,
      sims: total,
      elapsedMicros: watch.elapsedMicroseconds,
    );
  }

  bool _settled(int left, int wave) {
    final root = _nodes[0];
    if (root.kids.length < 2) return true;
    final visits = [for (final k in root.kids) _nodes[k].visits]..sort((a, b) => b - a);
    final waves = (left / max(wave, 100)).ceil();
    return visits[0] - visits[1] > waves * leaves;
  }

  void _setPosition(Game game, List<int> moves, List<int> actions) {
    final extends_ = _rootDone && moves.length >= _lastMoves.length && _startsWith(moves, _lastMoves);
    var reused = extends_;
    if (extends_) {
      for (var i = _lastMoves.length; i < moves.length && reused; i++) {
        reused = _reroot(actions[i]);
      }
    }
    _game = game;
    _lastMoves = List<int>.of(moves);
    _pending.clear();
    if (!reused) {
      _nodes = [_Node(1)];
      _rootDone = false;
    }
  }

  static bool _startsWith(List<int> a, List<int> b) {
    for (var i = 0; i < b.length; i++) {
      if (a[i] != b[i]) return false;
    }
    return true;
  }

  int _collect() {
    _pending.clear();
    if (!_rootDone) {
      _addLeaf([0], 0, _game.clone(), true);
    } else {
      for (var i = 0; i < leaves; i++) {
        final game = _game.clone();
        final path = _descend(game);
        final leaf = _nodes[path.last];
        if (leaf.terminal != null) {
          _backprop(path, leaf.player, leaf.terminal!, true);
          continue;
        }
        if (leaf.pending) {
          _revert(path);
          continue;
        }
        _addLeaf(path, path.last, game, false);
      }
    }
    for (var i = 0; i < _pending.length; i++) {
      _pending[i].game.encode(evaluator.input, i * inputSize);
    }
    return _pending.length;
  }

  void _addLeaf(List<int> path, int leaf, Game game, bool root) {
    final node = _nodes[leaf];
    final winner = game.winner();
    if (winner != null) {
      final value = winner == 0 ? 0.0 : (winner == game.player ? 1.0 : -1.0);
      node.player = game.player;
      node.terminal = value;
      _backprop(path, game.player, value, true);
      return;
    }
    if (node.expanded) {
      _revert(path);
      return;
    }
    node.player = game.player;
    node.pending = true;
    _pending.add(_Pending(path, leaf, game, root, game.legalActions()));
  }

  void _apply() {
    final policy = evaluator.policyLogits;
    for (var i = 0; i < _pending.length; i++) {
      final p = _pending[i];
      _expand(p.leaf, p.legal, i * actionSize, policy);
      if (p.root) _rootDone = true;
      _backprop(p.path, _nodes[p.leaf].player, evaluator.values[i], !p.root);
    }
    _pending.clear();
  }

  List<int> _descend(Game game) {
    var index = 0;
    final path = [0];
    _nodes[0].vloss++;
    while (true) {
      final node = _nodes[index];
      if (!node.expanded || node.terminal != null || node.kids.isEmpty) break;
      final pick = _bestChild(node);
      game.apply(node.actions[pick]);
      index = node.kids[pick];
      _nodes[index].vloss++;
      path.add(index);
    }
    return path;
  }

  int _bestChild(_Node node) {
    final parentN = (node.visits + node.vloss).toDouble();
    final c = cPuct + log((1 + parentN + 19652) / 19652);
    final sqrtN = sqrt(parentN + 1);
    final parentQ = node.visits > 0 ? node.valueSum / node.visits : 0.0;
    var visitedPrior = 0.0;
    for (final k in node.kids) {
      final child = _nodes[k];
      if (child.visits + child.vloss > 0) visitedPrior += child.prior;
    }
    final fpuQ = parentQ - fpu * sqrt(visitedPrior);
    var best = 0;
    var bestScore = double.negativeInfinity;
    for (var i = 0; i < node.kids.length; i++) {
      final child = _nodes[node.kids[i]];
      final nv = child.visits + child.vloss;
      final q = nv > 0 ? ((child.player == node.player ? child.valueSum : -child.valueSum) - child.vloss) / nv : fpuQ;
      final score = q + c * child.prior * sqrtN / (1 + nv);
      if (score > bestScore) {
        bestScore = score;
        best = i;
      }
    }
    return best;
  }

  void _expand(int leaf, List<int> legal, int base, List<double> logits) {
    final node = _nodes[leaf];
    node.pending = false;
    if (node.expanded) return;
    var top = double.negativeInfinity;
    for (final a in legal) {
      final v = logits[base + a];
      if (v.isFinite && v > top) top = v;
    }
    final probs = List<double>.filled(legal.length, 0);
    var sum = 0.0;
    if (top.isFinite) {
      for (var k = 0; k < legal.length; k++) {
        final v = logits[base + legal[k]];
        probs[k] = v.isFinite ? exp(v - top) : 0;
        sum += probs[k];
      }
    }
    final usable = sum.isFinite && sum > 0;
    final kids = <int>[];
    for (var k = 0; k < legal.length; k++) {
      kids.add(_nodes.length);
      _nodes.add(_Node(usable ? probs[k] / sum : 1 / legal.length));
    }
    node.actions = legal;
    node.kids = kids;
    node.expanded = true;
  }

  void _backprop(List<int> path, int leafPlayer, double value, bool revert) {
    final v = value.isFinite ? value.clamp(-1.0, 1.0) : 0.0;
    for (final index in path) {
      final node = _nodes[index];
      if (revert && node.vloss > 0) node.vloss--;
      node.visits++;
      node.valueSum += node.player == leafPlayer ? v : -v;
    }
  }

  void _revert(List<int> path) {
    for (final index in path) {
      if (_nodes[index].vloss > 0) _nodes[index].vloss--;
    }
  }

  bool _reroot(int action) {
    final root = _nodes[0];
    final at = root.actions.indexOf(action);
    if (at < 0 || !_nodes[root.kids[at]].expanded) return false;
    final order = [root.kids[at]];
    final renumber = {root.kids[at]: 0};
    for (var head = 0; head < order.length; head++) {
      for (final k in _nodes[order[head]].kids) {
        if (renumber.containsKey(k)) continue;
        renumber[k] = order.length;
        order.add(k);
      }
    }
    _nodes = [
      for (final old in order)
        _nodes[old]
          ..vloss = 0
          ..pending = false
          ..kids = [for (final k in _nodes[old].kids) renumber[k]!],
    ];
    return true;
  }
}
