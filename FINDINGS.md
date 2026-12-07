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

## Adversarial review (separate agent, contract only)

The reviewer compared outputs with R 4.3 and ambient across fuzzed seeds,
coordinates, frequencies and fractal settings: no numeric mismatch. Its
findings, and what became of each:

3. `simplex_grid(2**60, 0, ...)` crashed Python (segfault). Fixed: rows and
   cols are capped at R's limit, 2147483647, and allocation is fallible
   (`MemoryError`).
4. `grain_field(r, (0, n), size <= 1)` had shape `(0, n)`; R's is `(0, 0)`.
   Fixed.
5. `gen_simplex` did not repeat a length-1 `x` or `y`, treat a missing `y` as
   0, or truncate a fractional seed, as ambient does. Fixed.
6. `unit_seed` differs from R for seeds above 2^53, where R's double
   arithmetic rounds. Out of domain: seeds must be R integers (documented in
   doc/explanation/reproducibility.rst). Parity is pinned for edge seeds.
7. `simplex_grid` is stricter than ambient (octaves 1 to 256, finite
   lacunarity and gain). Intended; now documented in the binding.
8. `reach_field`/`grain_field` with size 0 or NaN failed with Python errors
   unlike R's. Fixed: both raise `ValueError`, as R errors.

Also added from the review: parity at `sample()`'s code-path edges (powers
of two, 1e7, 2^31 - 1), `unit_seed` at edge seeds, and `gen_simplex` at -0,
negative whole numbers, values beyond the int range, NaN and Inf.
