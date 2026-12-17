"""Python の trueskill パッケージと同じ結果になる事を確かめる。"""

import random

import pytest
import trueskill

import trueskill_rs

TOLERANCE = 1e-9
PARAMS = [
    {},
    {"mu": 1500.0, "sigma": 500.0, "beta": 250.0, "tau": 5.0, "draw_probability": 0.0},
    {"beta": 8.0, "tau": 0.0, "draw_probability": 0.35},
]


def both(params, groups, ranks=None, weights=None, backend="scipy", **options):
    """(Rust の結果, Python の結果) を、どちらも (mu, sigma) のリストのリストで返す。"""
    ours = trueskill_rs.TrueSkill(**params).rate(groups, ranks, weights, **options)
    env = trueskill.TrueSkill(backend=backend, **params)
    theirs = env.rate([tuple(env.create_rating(mu, sigma) for mu, sigma in g) for g in groups], ranks, weights, **options)
    return ours, [[(r.mu, r.sigma) for r in g] for g in theirs]


def assert_same(ours, theirs, tolerance=TOLERANCE):
    assert [len(g) for g in ours] == [len(g) for g in theirs]
    for group, expected_group in zip(ours, theirs):
        for (mu, sigma), (expected_mu, expected_sigma) in zip(group, expected_group):
            assert mu == pytest.approx(expected_mu, rel=tolerance, abs=tolerance)
            assert sigma == pytest.approx(expected_sigma, rel=tolerance, abs=tolerance)


def random_match(rng, teams, max_team_size=1, tie_rate=0.0, with_weights=False):
    groups = [
        [(rng.uniform(15, 35), rng.uniform(1.0, 8.4)) for _ in range(rng.randint(1, max_team_size))] for _ in range(teams)
    ]
    ranks, rank = [], 0
    for _ in range(teams):
        ranks.append(rank)
        if rng.random() >= tie_rate:
            rank += 1
    rng.shuffle(ranks)
    weights = [[rng.choice([1.0, 1.0, 0.5, 0.25, 0.0]) for _ in g] for g in groups] if with_weights else None
    return groups, ranks, weights


def test_default_parameters_are_the_same():
    ours, theirs = trueskill_rs.TrueSkill(), trueskill.TrueSkill()
    assert (ours.mu, ours.sigma, ours.beta, ours.tau, ours.draw_probability) == (
        theirs.mu, theirs.sigma, theirs.beta, theirs.tau, theirs.draw_probability
    )


@pytest.mark.parametrize("params", PARAMS)
def test_one_vs_one(params):
    env = trueskill_rs.TrueSkill(**params)
    fresh = (env.mu, env.sigma)
    uneven = [[(env.mu * 1.3, env.sigma / 4)], [(env.mu * 0.8, env.sigma / 2)]]
    for ranks in ([0, 1], [1, 0], None):
        assert_same(*both(params, [[fresh], [fresh]], ranks))
        assert_same(*both(params, uneven, ranks))
    if env.draw_probability > 0:
        assert_same(*both(params, [[fresh], [fresh]], [0, 0]))
        assert_same(*both(params, uneven, [3, 3]))


def test_tie_without_draw_probability_raises_like_trueskill():
    groups = [[(25.0, 8.0)], [(27.0, 6.0)]]
    with pytest.raises(FloatingPointError):
        trueskill_rs.TrueSkill(draw_probability=0.0).rate(groups, [0, 0])
    env = trueskill.TrueSkill(draw_probability=0.0, backend="scipy")
    with pytest.raises(FloatingPointError):
        env.rate([(env.create_rating(mu, sigma),) for ((mu, sigma),) in groups], [0, 0])


def test_winner_goes_up_and_loser_goes_down():
    (winner,), (loser,) = trueskill_rs.TrueSkill().rate([[(25.0, 25 / 3)], [(25.0, 25 / 3)]])
    assert winner[0] > 25.0 > loser[0]
    assert winner[0] - 25.0 == pytest.approx(25.0 - loser[0])
    assert winner[1] == pytest.approx(loser[1]) and winner[1] < 25 / 3


@pytest.mark.parametrize("params", PARAMS)
@pytest.mark.parametrize("entrants", [3, 8, 16])
def test_free_for_all(params, entrants):
    rng = random.Random(entrants)
    scale = trueskill_rs.TrueSkill(**params).mu / 25
    for _ in range(40):
        groups, ranks, _ = random_match(rng, entrants)
        groups = [[(mu * scale, sigma * scale)] for ((mu, sigma),) in groups]
        assert_same(*both(params, groups, ranks))


def test_free_for_all_with_ties():
    rng = random.Random(1)
    for _ in range(100):
        groups, ranks, _ = random_match(rng, rng.randint(2, 16), tie_rate=0.3)
        assert len(set(ranks)) < len(ranks) or len(ranks) <= 16
        assert_same(*both({}, groups, ranks))
    everyone_ties = [[(25.0 + i, 8.0 - i / 4)] for i in range(6)]
    assert_same(*both({}, everyone_ties, [0] * 6))


def test_ranks_do_not_have_to_be_sorted_or_consecutive():
    groups = [[(20.0, 4.0)], [(30.0, 3.0)], [(25.0, 8.0)], [(27.0, 6.0)]]
    assert_same(*both({}, groups, [7, 2, 7, 40]))
    ours, _ = both({}, groups, [7, 2, 7, 40])
    reordered, _ = both({}, [groups[1], groups[0], groups[2], groups[3]], [0, 1, 1, 2])
    assert_same(ours, [reordered[1], reordered[0], reordered[2], reordered[3]])


def test_teams_of_different_sizes():
    rng = random.Random(2)
    for _ in range(100):
        groups, ranks, _ = random_match(rng, rng.randint(2, 6), max_team_size=4, tie_rate=0.2)
        assert_same(*both({}, groups, ranks))


def test_weights():
    rng = random.Random(3)
    for _ in range(100):
        groups, ranks, weights = random_match(rng, rng.randint(2, 5), max_team_size=4, tie_rate=0.2, with_weights=True)
        assert_same(*both({}, groups, ranks, weights))
    groups = [[(25.0, 8.0), (30.0, 2.0)], [(28.0, 5.0)]]
    full, _ = both({}, groups, [0, 1], [[1.0, 1.0], [1.0]])
    half, _ = both({}, groups, [0, 1], [[1.0, 0.5], [1.0]])
    assert full[0][1] != pytest.approx(half[0][1])


def test_min_delta_changes_when_the_iteration_stops():
    groups = [[(25.0 + 3 * i, 8.0)] for i in range(8)]
    ranks = [3, 0, 5, 1, 7, 2, 6, 4]
    loose = both({}, groups, ranks, min_delta=1.0)
    tight = both({}, groups, ranks, min_delta=1e-12)
    assert_same(*loose)
    assert_same(*tight)
    assert loose[0][0][0] != pytest.approx(tight[0][0][0], rel=1e-9)


def test_ratings_stay_the_same_over_a_long_series():
    rng = random.Random(4)
    ours = {player: (25.0, 25 / 3) for player in range(60)}
    env = trueskill.TrueSkill(backend="scipy")
    theirs = {player: env.create_rating() for player in ours}
    rust = trueskill_rs.TrueSkill()
    for _ in range(300):
        entrants = rng.sample(sorted(ours), rng.randint(5, 16))
        ranks = list(range(len(entrants)))
        rng.shuffle(ranks)
        for player, (rated,) in zip(entrants, rust.rate([[ours[h]] for h in entrants], ranks)):
            ours[player] = rated
        for player, (rated,) in zip(entrants, env.rate([(theirs[h],) for h in entrants], ranks)):
            theirs[player] = rated
    assert_same([list(ours.values())], [[(r.mu, r.sigma) for r in theirs.values()]], tolerance=1e-7)
    assert max(sigma for _, sigma in ours.values()) < 25 / 3


def test_close_to_the_default_backend_of_trueskill():
    rng = random.Random(5)
    for _ in range(50):
        groups, ranks, _ = random_match(rng, rng.randint(2, 16), tie_rate=0.1)
        assert_same(*both({}, groups, ranks, backend=None), tolerance=1e-4)


def test_impossible_result_raises_like_trueskill():
    groups = [[(-1000.0, 0.01)], [(1000.0, 0.01)]]
    with pytest.raises(FloatingPointError):
        trueskill_rs.TrueSkill().rate(groups, [0, 1])
    env = trueskill.TrueSkill(backend="scipy")
    with pytest.raises(FloatingPointError):
        env.rate([(env.create_rating(mu, sigma),) for ((mu, sigma),) in groups], [0, 1])


def test_invalid_input_raises_value_error():
    env = trueskill_rs.TrueSkill()
    one = [(25.0, 8.0)]
    for arguments, message in [
        (([one],), "need multiple rating groups"),
        (([],), "need multiple rating groups"),
        (([one, []],), "each group must contain"),
        (([one, one], [0]), "wrong ranks"),
        (([one, one], [0, 1, 2]), "wrong ranks"),
        (([one, one], [0, float("nan")]), "NaN"),
        (([one, one], None, [[1.0]]), "same shape"),
        (([one, one], None, [[1.0], [1.0, 1.0]]), "same shape"),
        (([one, one], None, None, 0.0), "min_delta"),
        (([one, one], None, None, -1.0), "min_delta"),
    ]:
        with pytest.raises(ValueError, match=message):
            env.rate(*arguments)
