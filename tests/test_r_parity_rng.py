"""R's generator and ambient's noise: outputs equal R's, bit for bit."""

import numpy as np
import pytest

from aquarelle._core import RRandom
from aquarelle._noise import grain_field, reach_field
from aquarelle._r import RSession, gen_simplex, unit_seed

SEEDS = [1, 42, 1929, -7, 0, 2147483647]


@pytest.mark.parametrize("seed", SEEDS)
def test_runif_then_sample_match_r(seed, r):
    s = RSession(seed)
    np.testing.assert_array_equal(s.runif(700), r(f"rng_runif_{seed}")[0])
    np.testing.assert_array_equal(
        [s.sample_seed() for _ in range(25)], r(f"rng_sample_{seed}")[0]
    )


def test_runif_with_bounds_matches_r(r):
    np.testing.assert_array_equal(
        RSession(3).runif(50, -2.5, 7), r("rng_runif_bounds")[0]
    )


def test_sample_int_small_population_matches_r(r):
    g = RRandom(11)
    np.testing.assert_array_equal(
        [g.sample_int(1000) for _ in range(40)], r("rng_sample_small")[0]
    )


@pytest.mark.parametrize("case", [1, 2, 3])
def test_noise_simplex_matches_r(case, r, meta):
    k = meta[f"noise_simplex_{case}"]
    want = r(f"noise_simplex_{case}")
    got = RSession(k["seed"]).noise_simplex(
        want.shape, 1 / k["size"], fractal=k["fractal"], octaves=4
    )
    np.testing.assert_array_equal(got, want)


def test_gen_simplex_matches_r(r, meta):
    k = meta["gen_simplex"]
    got = gen_simplex(
        np.array(k["xs"]), np.array(k["ys"]), seed=k["seed"], frequency=k["frequency"]
    )
    np.testing.assert_array_equal(got, r("gen_simplex")[0])


def test_noise_fields_match_r(r):
    s = RSession(77)
    np.testing.assert_array_equal(reach_field(s, (30, 45), 12.5), r("field_reach"))
    np.testing.assert_array_equal(grain_field(s, (30, 45), 0.8), r("field_white"))
    np.testing.assert_array_equal(grain_field(s, (30, 45), 3), r("field_grain"))


def test_sample_at_code_path_edges_matches_r(r, meta):
    g = RRandom(23)
    pops = meta["rng_sample_edges"]["populations"]
    got = [[g.sample_int(int(n)) for _ in range(8)] for n in pops]
    np.testing.assert_array_equal(got, r("rng_sample_edges"))


def test_unit_seed_matches_r(r, meta):
    seeds = meta["unit_seed"]["seeds"]
    got = [[unit_seed(int(s), i) for i in range(1, 6)] for s in seeds]
    np.testing.assert_array_equal(got, r("unit_seed"))


def test_gen_simplex_extreme_coordinates_match_r(r, meta):
    # -0, negative whole numbers, values beyond the int range, NaN and Inf.
    xs = np.array([float(v) for v in meta["gen_simplex_extreme"]["xs"]])
    got = gen_simplex(xs, xs[::-1], seed=-5)
    np.testing.assert_array_equal(got, r("gen_simplex_extreme")[0])
