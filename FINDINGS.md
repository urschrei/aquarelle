# Property-test ledger

Failures seen while writing the Hegel suites, and what became of each.

1. `fbm_is_bounded` (seed 0, 11 octaves, lacunarity 4, y = -1500): integer
   overflow in `fast_floor`. Coordinates beyond the `i32` range are undefined
   behaviour in FastNoise's C++. Fixed: `trunc_int` gives `i32::MIN` there, as
   x86-64 does, and arithmetic wraps. Finding in the code.
2. `test_normalise_keeps_signs` (x = [1.1e-308, 4.5e15]): the tiny value
   underflows to 0 after division by the peak. ggwatercolor's
   `normalise_noise()` divides the same way, and nothing promises signs.
   Bug in the test. Replaced by "never flips a sign" and an exact
   `x / peak` oracle.
