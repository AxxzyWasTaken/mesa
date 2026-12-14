// M6 fGeMM / matmad instruction probes: the smallest Metal that makes Apple's
// compiler emit simdgroup matrix instructions, one function per operand type.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void m6_sgm_half(device const half *a [[buffer(0)]], device const half *b [[buffer(1)]],
                        device half *c [[buffer(2)]], constant uint &n [[buffer(3)]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  simdgroup_half8x8 A, B, C = simdgroup_half8x8(0.0h);
  for (uint k = 0; k < n; k++) {
    simdgroup_load(A, a + (sg * n + k) * 64, 8);
    simdgroup_load(B, b + k * 64, 8);
    simdgroup_multiply_accumulate(C, A, B, C);
  }
  simdgroup_store(C, c + sg * 64, 8);
}

kernel void m6_sgm_float(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                         device float *c [[buffer(2)]], constant uint &n [[buffer(3)]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  simdgroup_float8x8 A, B, C = simdgroup_float8x8(0.0f);
  for (uint k = 0; k < n; k++) {
    simdgroup_load(A, a + (sg * n + k) * 64, 8);
    simdgroup_load(B, b + k * 64, 8);
    simdgroup_multiply_accumulate(C, A, B, C);
  }
  simdgroup_store(C, c + sg * 64, 8);
}

kernel void m6_sgm_half_f32acc(device const half *a [[buffer(0)]], device const half *b [[buffer(1)]],
                               device float *c [[buffer(2)]], constant uint &n [[buffer(3)]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  simdgroup_half8x8 A, B;
  simdgroup_float8x8 C = simdgroup_float8x8(0.0f);
  for (uint k = 0; k < n; k++) {
    simdgroup_load(A, a + (sg * n + k) * 64, 8);
    simdgroup_load(B, b + k * 64, 8);
    simdgroup_multiply_accumulate(C, A, B, C);
  }
  simdgroup_store(C, c + sg * 64, 8);
}

kernel void m6_sgm_half_single(device const half *a [[buffer(0)]], device const half *b [[buffer(1)]],
                               device half *c [[buffer(2)]], uint sg [[simdgroup_index_in_threadgroup]]) {
  simdgroup_half8x8 A, B, C;
  simdgroup_load(A, a + sg * 64, 8);
  simdgroup_load(B, b + sg * 64, 8);
  simdgroup_load(C, c + sg * 64, 8);
  simdgroup_multiply_accumulate(C, A, B, C);
  simdgroup_store(C, c + sg * 64, 8);
}
// No loads before the matmad: operands are broadcast constants from the thread id.
kernel void m6_sgm_half_noload(device half *c [[buffer(0)]], uint t [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  simdgroup_half8x8 A = simdgroup_half8x8(half(t)), B = simdgroup_half8x8(half(sg)), C = simdgroup_half8x8(0.0h);
  simdgroup_multiply_accumulate(C, A, B, C);
  simdgroup_store(C, c + sg * 64, 8);
}

// Two dependent matmads back to back.
kernel void m6_sgm_half_chain(device const half *a [[buffer(0)]], device const half *b [[buffer(1)]],
                              device half *c [[buffer(2)]], uint sg [[simdgroup_index_in_threadgroup]]) {
  simdgroup_half8x8 A, B, C = simdgroup_half8x8(0.0h);
  simdgroup_load(A, a + sg * 64, 8);
  simdgroup_load(B, b + sg * 64, 8);
  simdgroup_multiply_accumulate(C, A, B, C);
  simdgroup_multiply_accumulate(C, B, A, C);
  simdgroup_store(C, c + sg * 64, 8);
}

// Multiply without accumulate.
kernel void m6_sgm_half_mul(device const half *a [[buffer(0)]], device const half *b [[buffer(1)]],
                            device half *c [[buffer(2)]], uint sg [[simdgroup_index_in_threadgroup]]) {
  simdgroup_half8x8 A, B, C;
  simdgroup_load(A, a + sg * 64, 8);
  simdgroup_load(B, b + sg * 64, 8);
  simdgroup_multiply(C, A, B);
  simdgroup_store(C, c + sg * 64, 8);
}

kernel void m6_sgm_bfloat(device const bfloat *a [[buffer(0)]], device const bfloat *b [[buffer(1)]],
                          device float *c [[buffer(2)]], uint sg [[simdgroup_index_in_threadgroup]]) {
  simdgroup_bfloat8x8 A, B;
  simdgroup_float8x8 C = simdgroup_float8x8(0.0f);
  simdgroup_load(A, a + sg * 64, 8);
  simdgroup_load(B, b + sg * 64, 8);
  simdgroup_multiply_accumulate(C, A, B, C);
  simdgroup_store(C, c + sg * 64, 8);
}
