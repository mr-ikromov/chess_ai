library;

import 'dart:math' as math;
import '../game_controller.dart';
import 'package:flutter/material.dart';
import '../../../core/engine/board.dart';
import 'package:flutter/foundation.dart';
import '../../../ui/theme/app_theme.dart';
import '../../../l10n/app_localizations.dart';
import 'package:flutter_svg/flutter_svg.dart';

String pieceAsset(int kind) => 'assets/pieces/${kind > 0 ? 'w' : 'b'}${'PNBRQK'[kind.abs() - 1]}.svg';

class PieceView extends StatelessWidget {
  const PieceView({required this.kind, required this.size, super.key});

  final int kind;
  final double size;

  @override
  Widget build(BuildContext context) => SvgPicture.asset(pieceAsset(kind), width: size, height: size);
}

class BoardView extends StatelessWidget {
  const BoardView({required this.controller, super.key});

  final GameController controller;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, constraints) {
        final size = math.min(constraints.maxWidth, constraints.maxHeight);
        final pad = size * 0.062;
        final inner = size - pad * 2;
        final cell = inner / 8;
        return SizedBox(
          width: size,
          height: size,
          child: Stack(
            children: [
              Positioned.fill(
                child: DecoratedBox(
                  decoration: BoxDecoration(
                    borderRadius: BorderRadius.circular(size * 0.045),
                    gradient: BoardColors.frameGradient,
                    boxShadow: [BoxShadow(color: context.palette.shadow, blurRadius: 36, offset: const Offset(0, 16))],
                    border: Border.all(color: const Color(0x59000000)),
                  ),
                ),
              ),
              Positioned.fill(child: _Coordinates(flipped: controller.flipped, pad: pad, fontSize: math.max(8, size * 0.026))),
              Positioned(
                left: pad,
                top: pad,
                width: inner,
                height: inner,
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(size * 0.012),
                  child: Stack(
                    children: [
                      Positioned.fill(
                        child: CustomPaint(
                          painter: _SquaresPainter(
                            flipped: controller.flipped,
                            lastFrom: controller.lastFrom,
                            lastTo: controller.lastTo,
                            selected: controller.selected,
                            check: controller.checkSquare,
                          ),
                        ),
                      ),
                      ..._pieces(context, cell),
                      Positioned.fill(
                        child: IgnorePointer(
                          child: CustomPaint(
                            painter: _TargetsPainter(
                              flipped: controller.flipped,
                              targets: controller.selectedTargets.toList(),
                              occupied: [for (final s in controller.sprites) if (!s.captured) s.square],
                            ),
                          ),
                        ),
                      ),
                      Positioned.fill(child: _TapLayer(cell: cell, flipped: controller.flipped, onTapSquare: controller.tapSquare)),
                      if (controller.promotionSquare != null) ..._promotion(cell),
                    ],
                  ),
                ),
              ),
            ],
          ),
        );
      },
    );
  }

  Offset _origin(int square, double cell) {
    final row = controller.flipped ? rankOf(square) : 7 - rankOf(square);
    final col = controller.flipped ? 7 - fileOf(square) : fileOf(square);
    return Offset(col * cell, row * cell);
  }

  List<Widget> _pieces(BuildContext context, double cell) {
    final l10n = L10n.of(context);
    final duration = controller.animationDuration;
    return [
      for (final sprite in controller.sprites)
        AnimatedPositioned(
          key: ValueKey<int>(sprite.id),
          duration: duration,
          curve: Curves.easeInOutCubic,
          left: _origin(sprite.square, cell).dx,
          top: _origin(sprite.square, cell).dy,
          width: cell,
          height: cell,
          child: IgnorePointer(
            child: AnimatedOpacity(
              duration: duration,
              opacity: sprite.captured ? 0 : 1,
              child: Semantics(
                label: l10n.boardSemanticsPiece(squareName(sprite.square).toUpperCase(), _pieceLabel(l10n, sprite.kind)),
                child: Padding(padding: EdgeInsets.all(cell * 0.04), child: PieceView(kind: sprite.kind, size: cell * 0.92)),
              ),
            ),
          ),
        ),
    ];
  }

  List<Widget> _promotion(double cell) {
    final to = controller.promotionSquare!;
    final side = rankOf(to) == 7 ? white : black;
    final at = _origin(to, cell);
    final down = at.dy < cell * 4;
    return [
      Positioned.fill(
        child: GestureDetector(
          behavior: HitTestBehavior.opaque,
          onTap: () => controller.choosePromotion(null),
          child: const ColoredBox(color: Color(0x66000000)),
        ),
      ),
      for (final (i, type) in const [queen, rook, bishop, knight].indexed)
        Positioned(
          left: at.dx,
          top: down ? at.dy + i * cell : at.dy - i * cell,
          width: cell,
          height: cell,
          child: GestureDetector(
            onTap: () => controller.choosePromotion(type),
            child: DecoratedBox(
              decoration: BoxDecoration(
                color: BoardColors.squareLight,
                borderRadius: BorderRadius.circular(cell * 0.14),
                border: Border.all(color: BoardColors.accent, width: math.max(2, cell * 0.04)),
              ),
              child: Padding(padding: EdgeInsets.all(cell * 0.06), child: PieceView(kind: side * type, size: cell * 0.88)),
            ),
          ),
        ),
    ];
  }

  String _pieceLabel(L10n l10n, int kind) {
    final name = switch (kind.abs()) {
      pawn => l10n.piecePawn,
      knight => l10n.pieceKnight,
      bishop => l10n.pieceBishop,
      rook => l10n.pieceRook,
      queen => l10n.pieceQueen,
      _ => l10n.pieceKing,
    };
    return kind > 0 ? l10n.pieceWhite(name) : l10n.pieceBlack(name);
  }
}

Rect _cellRect(int square, double cell, bool flipped) {
  final row = flipped ? rankOf(square) : 7 - rankOf(square);
  final col = flipped ? 7 - fileOf(square) : fileOf(square);
  return Rect.fromLTWH(col * cell, row * cell, cell, cell);
}

class _SquaresPainter extends CustomPainter {
  _SquaresPainter({required this.flipped, required this.lastFrom, required this.lastTo, required this.selected, required this.check});

  final bool flipped;
  final int? lastFrom;
  final int? lastTo;
  final int? selected;
  final int? check;

  @override
  void paint(Canvas canvas, Size size) {
    final cell = size.width / 8;
    final paint = Paint();
    for (var sq = 0; sq < 64; sq++) {
      final rect = _cellRect(sq, cell, flipped);
      final dark = (rankOf(sq) + fileOf(sq)) % 2 == 0;
      paint.shader = LinearGradient(
        begin: Alignment.topLeft,
        end: Alignment.bottomRight,
        colors: dark ? const [BoardColors.squareDark, BoardColors.squareDark2] : const [BoardColors.squareLight, BoardColors.squareLight2],
      ).createShader(rect);
      canvas.drawRect(rect, paint);
    }
    paint.shader = null;
    paint.color = BoardColors.accent.withValues(alpha: 0.32);
    for (final sq in [lastFrom, lastTo]) {
      if (sq != null) canvas.drawRect(_cellRect(sq, cell, flipped), paint);
    }
    if (selected != null) {
      paint.color = BoardColors.accent.withValues(alpha: 0.55);
      canvas.drawRect(_cellRect(selected!, cell, flipped), paint);
    }
    if (check != null) {
      final rect = _cellRect(check!, cell, flipped);
      paint.shader = const RadialGradient(colors: [Color(0xEEE53935), Color(0x00E53935)]).createShader(rect);
      canvas.drawRect(rect, paint);
      paint.shader = null;
    }
    final border = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.5
      ..color = const Color(0x73000000);
    canvas.drawRect(Offset.zero & size, border);
  }

  @override
  bool shouldRepaint(_SquaresPainter old) => old.flipped != flipped || old.lastFrom != lastFrom || old.lastTo != lastTo || old.selected != selected || old.check != check;
}

class _TargetsPainter extends CustomPainter {
  _TargetsPainter({required this.flipped, required this.targets, required this.occupied});

  final bool flipped;
  final List<int> targets;
  final List<int> occupied;

  @override
  void paint(Canvas canvas, Size size) {
    final cell = size.width / 8;
    final dot = Paint()..color = const Color(0x66231A10);
    final ring = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = cell * 0.08
      ..color = const Color(0x66231A10);
    for (final sq in targets) {
      final center = _cellRect(sq, cell, flipped).center;
      if (occupied.contains(sq)) {
        canvas.drawCircle(center, cell * 0.44, ring);
      } else {
        canvas.drawCircle(center, cell * 0.15, dot);
      }
    }
  }

  @override
  bool shouldRepaint(_TargetsPainter old) => old.flipped != flipped || !listEquals(old.targets, targets) || !listEquals(old.occupied, occupied);
}

class _Coordinates extends StatelessWidget {
  const _Coordinates({required this.flipped, required this.pad, required this.fontSize});

  final bool flipped;
  final double pad;
  final double fontSize;

  @override
  Widget build(BuildContext context) {
    const files = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'];
    const ranks = ['8', '7', '6', '5', '4', '3', '2', '1'];
    final f = flipped ? files.reversed.toList() : files;
    final r = flipped ? ranks.reversed.toList() : ranks;
    final style = TextStyle(fontSize: fontSize, fontWeight: FontWeight.w700, letterSpacing: 0.6, color: const Color(0xFFBFA379));
    Widget axis(List<String> labels, {required bool horizontal}) {
      final children = [for (final label in labels) Expanded(child: Center(child: Text(label, style: style)))];
      return horizontal ? Row(children: children) : Column(children: children);
    }
    return IgnorePointer(
      child: Stack(
        children: [
          Positioned(left: pad, right: pad, top: 0, height: pad, child: axis(f, horizontal: true)),
          Positioned(left: pad, right: pad, bottom: 0, height: pad, child: axis(f, horizontal: true)),
          Positioned(top: pad, bottom: pad, left: 0, width: pad, child: axis(r, horizontal: false)),
          Positioned(top: pad, bottom: pad, right: 0, width: pad, child: axis(r, horizontal: false)),
        ],
      ),
    );
  }
}

class _TapLayer extends StatelessWidget {
  const _TapLayer({required this.cell, required this.flipped, required this.onTapSquare});

  final double cell;
  final bool flipped;
  final void Function(int square) onTapSquare;

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      behavior: HitTestBehavior.opaque,
      onTapUp: (details) {
        final col = (details.localPosition.dx / cell).floor().clamp(0, 7);
        final row = (details.localPosition.dy / cell).floor().clamp(0, 7);
        onTapSquare(flipped ? row * 8 + 7 - col : (7 - row) * 8 + col);
      },
      child: const SizedBox.expand(),
    );
  }
}
