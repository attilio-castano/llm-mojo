"""BF16 gated activation for the compiled Qwen MLP."""

import extensibility
from extensibility import ElementwiseBinaryOp
from std.math import exp


@extensibility.register("llm_mojo_bf16_swiglu")
struct BF16SwiGLU(ElementwiseBinaryOp):
    @staticmethod
    def elementwise[dtype: DType, width: SIMDLength](
        gate: SIMD[dtype, width], up: SIMD[dtype, width],
    ) -> SIMD[dtype, width]:
        comptime assert dtype == DType.bfloat16
        var x = gate.cast[DType.float32]()
        var activated = (x / (1 + exp(-x))).cast[dtype]()
        return activated * up
