# G17G/G18G simdgroup matrix reference

The adjacent Metal source makes Apple's compiler emit the 8x8 matrix
instructions for both M5 (`applegpu_g17g`) and M6 (`applegpu_g18g`):
`simdgroup_half8x8` multiply-accumulate (`f16matmad8x8`), `simdgroup_float8x8`
and half or bfloat inputs into a float accumulator (`f32matmad8x8` with input
type f26/f43 = 2, 1 and 4), a form with no load before the matmad, a chain of
two matmads, and a multiply without accumulate. `bfloat` needs `-std=metal3.1`,
which `../g18g/build-reference.py` now passes for every probe.

On every pair the G17G and G18G matmads carry the same field vector but for
the scoreboard wait: Apple's G17G compiler loads into slot 8 and waits with
f75 (f16) or f76 (f32), its G18G compiler loads into slot 1 and waits with
f68 or f69. The no-load form and the second matmad of the chain, which wait on
nothing, are byte-identical across the two encodings. Metal 4
`mpp::tensor_ops::matmul2d` (the 16x16x16 `fGeMM` forms) does not compile
offline with `metal-nt`, so those forms have no witness here.
