import 'dart:io';
import 'dart:ffi';
import 'package:onnxruntime_ffi/src/bindings/onnxruntime_bindings_generated.dart';

final DynamicLibrary _dylib = Platform.isAndroid ? DynamicLibrary.open('libonnxruntime.so') : DynamicLibrary.open(Platform.environment['ORT_LIB'] ?? 'libonnxruntime.so');

final onnxRuntimeBinding = OnnxRuntimeBindings(_dylib);
