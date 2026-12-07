"""Properties of the R emulation and noise fields (Hypothesis)."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from aquarelle._core import RRandom, simplex_grid, simplex_grids
from aquarelle._noise import grain_field, normalise, reach_field
from aquarelle._r import INTEGER_MAX, RSession, gen_simplex, random_seed, unit_seed

r_int = st.integers(-INTEGER_MAX, INTEGER_MAX)
dims = st.tuples(st.integers(1, 24), st.integers(1, 24))
finite = st.floats(allow_nan=False, allow_infinity=False)


@given(r_int, st.integers(0, 300))
def test_same_seed_same_stream(seed, n):
    np.testing.assert_array_equal(RSession(seed).runif(n), RSession(seed).runif(n))


@given(
    st.one_of(
        st.integers(max_value=-INTEGER_MAX - 1), st.integers(min_value=INTEGER_MAX + 1)
    )
)
def test_seed_outside_r_integers_is_rejected(seed):
    # R's NA_integer_ is -2^31, so R integers are +-(2^31 - 1).
    with pytest.raises((ValueError, OverflowError)):
        RRandom(seed)


@given(r_int, st.integers(1, INTEGER_MAX))
def test_sample_int_is_between_one_and_n(seed, n):
    assert 1 <= RRandom(seed).sample_int(n) <= n


@given(
    r_int, st.one_of(st.integers(max_value=0), st.integers(min_value=INTEGER_MAX + 1))
)
def test_sample_int_rejects_bad_population(seed, n):
    with pytest.raises((ValueError, OverflowError)):
        RRandom(seed).sample_int(n)


@given(st.integers(0, INTEGER_MAX - 1))
def test_first_unit_keeps_the_seed(seed):
    assert unit_seed(seed, 1) == seed


@given(r_int, st.integers(1, 10_000))
def test_unit_seed_is_an_r_seed(seed, i):
    assert 0 <= unit_seed(seed, i) < INTEGER_MAX


def test_random_seed_is_an_r_seed():
    assert all(1 <= random_seed() <= INTEGER_MAX for _ in range(1000))


@given(
    arrays(
        np.float64, st.tuples(st.integers(1, 30), st.integers(1, 30)), elements=finite
    )
)
def test_normalise_peak_is_one(x):
    peak = np.max(np.abs(x))
    y = normalise(x)
    if peak == 0:
        np.testing.assert_array_equal(y, x)
    elif np.isfinite(peak):
        # Dividing a value by itself is exact, so the peak maps to exactly 1.
        assert np.max(np.abs(y)) == 1.0


@given(
    arrays(
        np.float64, st.tuples(st.integers(1, 30), st.integers(1, 30)), elements=finite
    )
)
def test_normalise_never_flips_a_sign(x):
    # Values too small relative to the peak underflow to zero, as in R.
    assert np.all(np.sign(normalise(x)) * np.sign(x) >= 0)


@given(
    arrays(
        np.float64, st.tuples(st.integers(1, 30), st.integers(1, 30)), elements=finite
    )
)
def test_normalise_is_division_by_peak(x):
    # ggwatercolor's normalise_noise(): x / max(abs(x)).
    peak = np.max(np.abs(x))
    if peak != 0:
        np.testing.assert_array_equal(normalise(x), x / peak)


@given(r_int, dims, st.floats(0.5, 500))
def test_reach_field_shape_and_range(seed, d, size):
    f = reach_field(RSession(seed), d, size)
    assert f.shape == d
    assert np.all(np.abs(f) <= 1)


@given(r_int, dims, st.floats(0.01, 50))
def test_grain_field_shape_and_range(seed, d, size):
    f = grain_field(RSession(seed), d, size)
    assert f.shape == d
    assert np.all(np.abs(f) <= 1)


@given(st.one_of(st.just(0), st.integers(257, 10_000)))
def test_simplex_grid_rejects_bad_octaves(octaves):
    with pytest.raises(ValueError, match="octaves"):
        simplex_grid(4, 4, 1, 0.1, octaves)


@given(r_int, dims, st.floats(1e-3, 1.0))
def test_noise_simplex_draws_one_seed_per_call(seed, d, f):
    # ambient draws each call's seed from R's stream: a session's second
    # field is the field made with the stream's second draw.
    s = RSession(seed)
    s.noise_simplex(d, f)
    second = s.noise_simplex(d, f)
    g = RRandom(seed)
    g.sample_int(INTEGER_MAX)
    want = simplex_grid(d[0], d[1], g.sample_int(INTEGER_MAX), f, 3, 2.0, 0.5)
    np.testing.assert_array_equal(second, want)


@given(st.one_of(st.integers(2**31, 2**62), st.just(2**60)), st.integers(0, 3))
def test_simplex_grid_rejects_dimensions_r_refuses(big, small):
    with pytest.raises(ValueError, match="at most"):
        simplex_grid(big, small, 1, 0.1)
    with pytest.raises(ValueError, match="at most"):
        simplex_grid(small, big, 1, 0.1)


@given(r_int, st.integers(0, 6))
def test_white_grain_with_no_rows_has_no_columns(seed, cols):
    # R: matrix(runif(0), nrow = 0) is 0 x 0.
    assert grain_field(RSession(seed), (0, cols), 0.5).shape == (0, 0)


@given(st.one_of(st.floats(max_value=0), st.just(float("nan")), st.just(float("inf"))))
def test_fields_reject_bad_sizes(size):
    with pytest.raises(ValueError, match="size"):
        reach_field(RSession(1), (3, 3), size)
    with pytest.raises(ValueError, match="size"):
        grain_field(RSession(1), (3, 3), size)


@given(
    arrays(np.float64, st.integers(1, 20), elements=st.floats(-1e6, 1e6)),
    st.floats(-1e6, 1e6),
    r_int,
)
def test_gen_simplex_repeats_a_single_value(x, y, seed):
    # ambient's check_dims() repeats a length-1 argument.
    np.testing.assert_array_equal(
        gen_simplex(x, y, seed=seed), gen_simplex(x, np.full(x.size, y), seed=seed)
    )


@given(arrays(np.float64, st.integers(1, 20), elements=st.floats(-1e6, 1e6)), r_int)
def test_gen_simplex_missing_y_is_zero(x, seed):
    np.testing.assert_array_equal(
        gen_simplex(x, seed=seed), gen_simplex(x, 0.0, seed=seed)
    )


@given(st.floats(-INTEGER_MAX, INTEGER_MAX), st.floats(-100, 100))
def test_gen_simplex_truncates_fractional_seeds(seed, x):
    # R's as.integer() truncates toward zero.
    assert gen_simplex([x], seed=seed) == gen_simplex([x], seed=int(seed))


@given(
    arrays(np.float64, st.integers(2, 10)),
    arrays(np.float64, st.integers(2, 10)),
)
def test_gen_simplex_rejects_mismatched_lengths(x, y):
    if x.size != y.size:
        with pytest.raises(ValueError, match="length"):
            gen_simplex(x, y, seed=1)


grid_specs = st.lists(
    st.tuples(
        st.integers(0, 40),
        st.integers(0, 40),
        r_int,
        st.floats(1e-3, 2.0),
        st.one_of(st.none(), st.integers(1, 6)),
        st.booleans(),
    ),
    max_size=8,
)


@given(grid_specs, st.integers(1, 9))
def test_grids_computed_together_are_each_grid(specs, threads):
    # Grids computed on several threads, a block of rows each, are the grids
    # computed one by one.
    specs = [(r, c, seed, f, o, 2.0, 0.5, norm) for r, c, seed, f, o, norm in specs]
    got = simplex_grids(specs, threads)
    for (rows, cols, seed, f, octaves, _, _, norm), grid in zip(
        specs, got, strict=True
    ):
        want = simplex_grid(rows, cols, seed, f, octaves)
        np.testing.assert_array_equal(grid, normalise(want) if norm else want)


def test_large_grids_do_not_depend_on_threads():
    specs = [
        (700, 300, 7, 0.01, 4, 2.0, 0.5, True),
        (5, 90_000, -3, 0.2, None, 2.0, 0.5, False),
    ]
    one = simplex_grids(specs, 1)
    for threads in (2, 3, 8):
        for a, b in zip(one, simplex_grids(specs, threads), strict=True):
            np.testing.assert_array_equal(a, b)
