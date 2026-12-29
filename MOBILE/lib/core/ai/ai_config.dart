library;

abstract final class AiConfig {
  static const Duration budget = Duration(milliseconds: 300);
  static const int leafBatch = 8;
  static const int maxThreads = 4;
}
