"""rate_series が、試合ごとに rate を呼んだ時・Python の trueskill と同じ結果になる事を確かめる。"""

import random
import warnings

import pytest
import trueskill

import trueskill_rs


def series(seed, matches=200, players=80, tie_rate=0.05):
    """(match_ids, player_ids, ranks) を返す。1 試合 2〜16 人。"""
    rng = random.Random(seed)
    match_ids, player_ids, ranks = [], [], []
    for match in range(matches):
        entrants = rng.sample(range(players), rng.randint(2, 16))
        order, rank = [], 0
        for _ in entrants:
            order.append(rank)
            if rng.random() >= tie_rate:
                rank += 1
        rng.shuffle(order)
        match_ids += [f"m{match}"] * len(entrants)
        player_ids += [f"p{entrant}" for entrant in entrants]
        ranks += order
    return match_ids, player_ids, ranks


def one_by_one(env, match_ids, player_ids, ranks, ratings=None, weights=None):
    """試合ごとに env.rate を呼んで更新した {player_id: (mu, sigma)}。weights は行ごとの、メンバーごとの参加の度合い。"""
    current = dict(ratings or {})
    start = 0
    while start < len(match_ids):
        end = start
        while end < len(match_ids) and match_ids[end] == match_ids[start]:
            end += 1
        teams = [team if isinstance(team, list) else [team] for team in player_ids[start:end]]
        rated = env.rate(
            [[current.get(i, (env.mu, env.sigma)) for i in team] for team in teams], ranks[start:end],
            weights=None if weights is None else weights[start:end],
        )
        current.update({i: rating for team, group in zip(teams, rated) for i, rating in zip(team, group)})
        start = end
    members = [i for team in player_ids for i in (team if isinstance(team, list) else [team])]
    return {i: current[i] for i in dict.fromkeys(members)}


def team_series(seed, matches=150, players=60):
    """(match_ids, teams, ranks) を返す。1 試合 2〜8 チーム、1 チーム 1〜3 人。1 人のチームは一部を list にしない。"""
    rng = random.Random(seed)
    match_ids, teams, ranks = [], [], []
    for match in range(matches):
        pool = rng.sample(range(players), 24)
        order = list(range(rng.randint(2, 8)))
        rng.shuffle(order)
        for rank in order:
            team = [f"p{pool.pop()}" for _ in range(rng.randint(1, 3))]
            match_ids.append(match)
            teams.append(team[0] if len(team) == 1 and rng.random() < 0.5 else team)
            ranks.append(rank if rng.random() < 0.9 else max(rank - 1, 0))
    return match_ids, teams, ranks


def assert_same(ours, expected, tolerance=0.0):
    assert list(ours) == list(expected)
    for player in ours:
        assert ours[player] == pytest.approx(expected[player], rel=tolerance, abs=tolerance), player


@pytest.mark.parametrize("params", [{}, {"mu": 1500.0, "sigma": 500.0, "beta": 250.0, "tau": 5.0, "draw_probability": 0.02}])
def test_same_as_calling_rate_for_each_match(params):
    env = trueskill_rs.TrueSkill(**params)
    args = series(1)
    result = env.rate_series(*args)
    assert_same(result, one_by_one(env, *args))
    assert len(result) == len(set(args[1])) and max(sigma for _, sigma in result.values()) < env.sigma


def test_same_as_trueskill():
    match_ids, player_ids, ranks = series(2)
    ours = trueskill_rs.TrueSkill().rate_series(match_ids, player_ids, ranks)
    env = trueskill.TrueSkill(backend="scipy")
    theirs, start = {}, 0
    while start < len(match_ids):
        end = start
        while end < len(match_ids) and match_ids[end] == match_ids[start]:
            end += 1
        ids = player_ids[start:end]
        rated = env.rate([(theirs.get(i, env.create_rating()),) for i in ids], ranks[start:end])
        theirs.update({i: group[0] for i, group in zip(ids, rated)})
        start = end
    assert_same(ours, {i: (theirs[i].mu, theirs[i].sigma) for i in dict.fromkeys(player_ids)}, tolerance=1e-7)


def test_teams_same_as_calling_rate_for_each_match():
    env = trueskill_rs.TrueSkill()
    args = team_series(5)
    assert any(isinstance(team, list) and len(team) == 3 for team in args[1])
    assert any(isinstance(team, str) for team in args[1])
    result = env.rate_series(*args)
    assert_same(result, one_by_one(env, *args))
    start = {"p0": (40.0, 2.0), "p1": (10.0, 4.0)}
    assert_same(env.rate_series(*args, ratings=start), one_by_one(env, *args, ratings=start))


def test_two_kinds_of_members_as_a_team():
    env = trueskill_rs.TrueSkill()
    match_ids = ["m1", "m1", "m1", "m2", "m2"]
    teams = [["first_a", "second_x"], ["first_b", "second_y"], ["first_c", "second_z"], ["first_a", "second_y"], ["first_b", "second_x"]]
    result = env.rate_series(match_ids, teams, [0, 1, 2, 1, 0])
    assert list(result) == ["first_a", "second_x", "first_b", "second_y", "first_c", "second_z"]
    assert_same(result, one_by_one(env, match_ids, teams, [0, 1, 2, 1, 0]))
    assert result["first_c"] == result["second_z"]
    assert result["first_c"][0] < 25.0 < result["second_x"][0]


def test_team_rows_can_be_any_unhashable_iterable():
    numpy = pytest.importorskip("numpy")
    env = trueskill_rs.TrueSkill()
    rows = [numpy.array([1, 2]), numpy.array([3]), numpy.array([4, 5])]
    result = env.rate_series(numpy.array([9, 9, 9]), rows, numpy.array([2, 0, 1]))
    assert_same(result, one_by_one(env, [9, 9, 9], [[1, 2], [3], [4, 5]], [2, 0, 1]))


def test_matches_are_processed_in_the_given_order():
    env = trueskill_rs.TrueSkill()
    forward = env.rate_series(["a", "a", "b", "b"], ["x", "y", "y", "z"], [0, 1, 0, 1])
    backward = env.rate_series(["b", "b", "a", "a"], ["y", "z", "x", "y"], [0, 1, 0, 1])
    assert forward["z"] != pytest.approx(backward["z"])
    assert_same(backward, one_by_one(env, ["b", "b", "a", "a"], ["y", "z", "x", "y"], [0, 1, 0, 1]))


def before_one_by_one(env, match_ids, teams, ranks, ratings=None):
    """試合ごとに env.rate を呼んだ時の、行ごとの更新前の [(mu, sigma), ...]。"""
    current, before, start = dict(ratings or {}), [], 0
    while start < len(match_ids):
        end = start
        while end < len(match_ids) and match_ids[end] == match_ids[start]:
            end += 1
        rows = [team if isinstance(team, list) else [team] for team in teams[start:end]]
        groups = [[current.get(i, (env.mu, env.sigma)) for i in team] for team in rows]
        before += groups
        rated = env.rate(groups, ranks[start:end])
        current.update({i: rating for team, group in zip(rows, rated) for i, rating in zip(team, group)})
        start = end
    return before


def test_return_before_gives_the_ratings_of_each_row_before_its_match():
    env = trueskill_rs.TrueSkill()
    match_ids, teams, ranks = team_series(5)
    start = {"p0": (30.0, 2.0), "p1": (20.0, 9.0)}
    ratings, before = env.rate_series(match_ids, teams, ranks, ratings=start, return_before=True)
    assert ratings == env.rate_series(match_ids, teams, ranks, ratings=start)
    assert before == before_one_by_one(env, match_ids, teams, ranks, start)
    assert [len(row) for row in before] == [len(team) if isinstance(team, list) else 1 for team in teams]


def test_before_of_a_first_appearance_is_the_starting_rating_and_then_the_previous_result():
    env = trueskill_rs.TrueSkill(mu=10.0, sigma=3.0, tau=0.5)
    ratings, before = env.rate_series([1, 1, 2, 2], ["a", ["b", "c"], "a", "c"], [0, 1, 1, 0], ratings={"c": (7.0, 1.0)}, return_before=True)
    first = env.rate([[(10.0, 3.0)], [(10.0, 3.0), (7.0, 1.0)]], ranks=[0, 1])
    assert before == [[(10.0, 3.0)], [(10.0, 3.0), (7.0, 1.0)], [first[0][0]], [first[1][1]]]
    assert before[2][0] != (10.0, 3.0) and before[3][0] != (7.0, 1.0)
    assert ratings["b"] == first[1][0]
    assert env.rate_series([], [], [], return_before=True) == ({}, [])


def test_starting_ratings():
    env = trueskill_rs.TrueSkill()
    args = series(3, matches=30, players=20)
    start = {"p0": (40.0, 2.0), "p1": (10.0, 4.0), "nobody": (99.0, 1.0)}
    result = env.rate_series(*args, ratings=start)
    assert_same(result, one_by_one(env, *args, ratings=start))
    assert "nobody" not in result
    assert result["p0"] != pytest.approx(env.rate_series(*args)["p0"])
    assert start == {"p0": (40.0, 2.0), "p1": (10.0, 4.0), "nobody": (99.0, 1.0)}


def test_ids_can_be_any_hashable_and_columns_any_iterable():
    env = trueskill_rs.TrueSkill()
    result = env.rate_series((m for m in (20260101, 20260101, 20260102, 20260102)), (7, ("h", 2), 7, "x"), iter([1.0, 0.0, 0.5, 0.5]))
    assert list(result) == [7, ("h", 2), "x"]
    assert_same(result, one_by_one(env, [1, 1, 2, 2], [7, ("h", 2), 7, "x"], [1, 0, 5, 5]))


def test_min_delta_is_passed_on():
    env = trueskill_rs.TrueSkill()
    args = series(4, matches=20, players=30)
    loose, tight = env.rate_series(*args, min_delta=1.0), env.rate_series(*args, min_delta=1e-12)
    assert loose["p0"] != pytest.approx(tight["p0"], rel=1e-9)


def test_empty_series_returns_no_ratings():
    assert trueskill_rs.TrueSkill().rate_series([], [], []) == {}


def test_invalid_series_raises_with_the_row():
    env = trueskill_rs.TrueSkill()
    for args, message in [
        ((["a", "a", "b"], ["x", "y", "x"], [0, 1, 0]), "row 2 .*need multiple rating groups"),
        ((["a", "a", "b", "b", "a", "a"], ["x", "y", "x", "y", "x", "y"], [0, 1] * 3), "row 4: rows of game 0 are not consecutive"),
        ((["a", "a", "b", "b", "b"], ["x", "y", "x", "y", "x"], [0, 1, 0, 1, 2]), "row 4: player 0 appears twice in game 1"),
        ((["a", "a"], ["x", "y", "z"], [0, 1]), "same length"),
        ((["a", "a", "a"], [["x", "y"], [], ["z"]], [0, 1, 2]), "row 1: the team has no player"),
        ((["a", "a"], [["x", "y"], ["z", "x"]], [0, 1]), "row 1: player 0 appears twice in game 0"),
        ((["a", "a"], [["x", "x"], ["z"]], [0, 1]), "row 0: player 0 appears twice in game 0"),
        ((["a", "a"], ["x", "y"], [0, 1, 2]), "same length"),
        ((["a", "a"], ["x", "y"], [0, float("nan")]), "row 0 .*NaN"),
        ((["a", "a"], ["x", "y"], [0, 1], None, 0.0), "min_delta"),
    ]:
        with pytest.raises(ValueError, match=message):
            env.rate_series(*args)
    with pytest.raises(FloatingPointError, match="row 2"):
        env.rate_series(["a", "a", "b", "b"], ["x", "y", "u", "w"], [0, 1, 0, 1], ratings={"u": (-1000.0, 0.01), "w": (1000.0, 0.01)})
    with pytest.raises(TypeError):
        env.rate_series(["a", "a"], ["x", "y"], ["first", "second"])


def test_sigma_add_widens_the_rating_before_the_match_like_tau():
    env = trueskill_rs.TrueSkill()
    match_ids, teams, ranks = team_series(11)
    rng = random.Random(3)
    sigma_add = [[rng.choice([0.0, 0.5, 4.0]) for _ in (team if isinstance(team, list) else [team])] for team in teams]
    widened = lambda rating, add: (rating[0], (rating[1] ** 2 + add**2) ** 0.5)  # noqa: E731
    current, expected_before, start = {}, [], 0
    while start < len(match_ids):
        end = start
        while end < len(match_ids) and match_ids[end] == match_ids[start]:
            end += 1
        rows = [team if isinstance(team, list) else [team] for team in teams[start:end]]
        groups = [[current.get(i, (env.mu, env.sigma)) for i in team] for team in rows]
        expected_before += groups
        rated = env.rate([[widened(r, a) for r, a in zip(group, adds)] for group, adds in zip(groups, sigma_add[start:end])], ranks[start:end])
        current.update({i: rating for team, group in zip(rows, rated) for i, rating in zip(team, group)})
        start = end
    ratings, before = env.rate_series(match_ids, teams, ranks, sigma_add=sigma_add, return_before=True)
    assert [len(row) for row in before] == [len(row) for row in expected_before]
    for row, (got, want) in enumerate(zip(before, expected_before)):
        assert [x for rating in got for x in rating] == pytest.approx([x for rating in want for x in rating], rel=1e-12), row
    assert ratings.keys() == current.keys()
    for player, (mu, sigma) in ratings.items():
        assert (mu, sigma) == pytest.approx(current[player], rel=1e-12, abs=1e-12), player
    assert ratings != env.rate_series(match_ids, teams, ranks)
    assert env.rate_series(match_ids, teams, ranks, sigma_add=[[0.0] * len(row) for row in sigma_add]) == env.rate_series(match_ids, teams, ranks)


def test_sigma_add_stays_in_the_rating_until_results_shrink_it():
    env = trueskill_rs.TrueSkill(tau=0.0, draw_probability=0.0)
    start = {"a": (25.0, 1.0), "b": (25.0, 1.0), "c": (25.0, 1.0)}
    rows = (["m1"] * 3 + ["m2"] * 3, ["a", "b", "c"] * 2, [1, 0, 2] * 2)
    rested, before = env.rate_series(*rows, ratings=start, sigma_add=[4.0, 0.0, 0.0, 0.0, 0.0, 0.0], return_before=True)
    plain = env.rate_series(*rows, ratings=start)
    assert before[0] == [(25.0, 1.0)]
    assert 1.0 < before[3][0][1] < (1.0 + 16.0) ** 0.5
    assert plain["a"][1] < 1.0 < rested["a"][1] < before[3][0][1]
    assert env.rate_series(["m", "m"], ["a", ["b", "c"]], [0, 1], sigma_add=[2.0, [0.0, 3.0]]) == env.rate_series(
        ["m", "m"], ["a", ["b", "c"]], [0, 1], sigma_add=[[2.0], (0.0, 3.0)]
    )


def test_beta_add_is_the_same_as_a_one_off_teammate_with_that_variance():
    env = trueskill_rs.TrueSkill(tau=0.0, draw_probability=0.0)
    start = {f"p{i}": (20.0 + i, 2.0 + i / 4) for i in range(6)}
    teams = [["p0", "p1"], "p2", ["p3"], ["p4", "p5"]]
    ranks = [2, 0, 3, 1]
    beta_add = [6.0, 0.0, 9.0, 0.0]
    noise = lambda extra: (0.0, (extra**2 - env.beta**2) ** 0.5)  # noqa: E731
    groups = [[start[i] for i in (team if isinstance(team, list) else [team])] for team in teams]
    expected = env.rate([groups[0] + [noise(6.0)], groups[1], groups[2] + [noise(9.0)], groups[3]], ranks=ranks)
    ratings = env.rate_series(["m"] * 4, teams, ranks, ratings=start, beta_add=beta_add)
    flat = {i: rating for team, group in zip(teams, expected) for i, rating in zip(team if isinstance(team, list) else [team], group)}
    for player, rating in ratings.items():
        assert rating == pytest.approx(flat[player], rel=1e-9, abs=1e-9), player
    assert ratings != env.rate_series(["m"] * 4, teams, ranks, ratings=start)
    assert env.rate_series(["m"] * 4, teams, ranks, ratings=start, beta_add=[0.0] * 4) == env.rate_series(["m"] * 4, teams, ranks, ratings=start)


def test_a_huge_beta_add_takes_the_team_out_of_the_match():
    env = trueskill_rs.TrueSkill(tau=0.0, draw_probability=0.0)
    start = {name: (25.0, 2.0) for name in "abcd"}
    with_d = env.rate_series(["m"] * 4, list("abcd"), [0, 1, 2, 3], ratings=start, beta_add=[0.0, 0.0, 0.0, 1e6])
    without_d = env.rate_series(["m"] * 3, list("abc"), [0, 1, 2], ratings=start)
    assert with_d["d"] == pytest.approx((25.0, 2.0), abs=1e-4)
    for name in "abc":
        assert with_d[name] == pytest.approx(without_d[name], abs=1e-4)
    softened = env.rate_series(["m"] * 4, list("abcd"), [0, 1, 2, 3], ratings=start, beta_add=[0.0, 0.0, 0.0, 6.0])
    full = env.rate_series(["m"] * 4, list("abcd"), [0, 1, 2, 3], ratings=start)
    assert full["d"][0] < softened["d"][0] < 25.0 and full["d"][1] < softened["d"][1] < 2.0
    assert without_d["c"][0] < softened["c"][0] < full["c"][0]


def test_weights_same_as_calling_rate_with_the_weights_of_each_match():
    env = trueskill_rs.TrueSkill()
    match_ids, teams, ranks = team_series(21)
    rng = random.Random(4)
    weights = [[rng.choice([1.0, 0.7, 0.25]) for _ in (team if isinstance(team, list) else [team])] for team in teams]
    given = [w[0] if isinstance(team, str) and rng.random() < 0.5 else w for team, w in zip(teams, weights)]
    assert any(isinstance(w, float) for w in given) and any(isinstance(w, list) and len(w) == 3 for w in given)
    result = env.rate_series(match_ids, teams, ranks, weights=given)
    assert_same(result, one_by_one(env, match_ids, teams, ranks, weights=weights))
    plain = env.rate_series(match_ids, teams, ranks)
    assert any(result[i] != pytest.approx(plain[i]) for i in plain)
    assert_same(env.rate_series(match_ids, teams, ranks, weights=[[1.0] * len(w) for w in weights]), plain)


def test_a_member_with_a_smaller_weight_is_updated_less():
    env = trueskill_rs.TrueSkill()
    args = (["m", "m"], [["a", "x"], ["b", "y"]], [0, 1])
    full = env.rate_series(*args)
    part = env.rate_series(*args, weights=[[1.0, 0.25], [1.0, 1.0]])
    assert 25.0 < part["x"][0] < full["x"][0] and full["x"][1] < part["x"][1] < env.sigma


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"weights": [1.0, 1.0, 1.0]}, "one value for each row"),
        ({"weights": [1.0, 1.0, [1.0], 1.0]}, "row 2 (game 1): weights must have the same shape"),
        ({"sigma_add": [0.0, 0.0, 0.0]}, "one value for each row"),
        ({"beta_add": [0.0]}, "one value for each row"),
        ({"sigma_add": [0.0, 0.0, [0.0], 0.0]}, "row 2 (game 1): sigma_add must have the same shape"),
        ({"sigma_add": [0.0, -1.0, [0.0, 0.0], 0.0]}, "row 0 (game 0): sigma_add must be finite and not negative"),
        ({"sigma_add": [0.0, 0.0, [0.0, float("nan")], 0.0]}, "row 2 (game 1): sigma_add must be finite and not negative"),
        ({"sigma_add": [0.0, 0.0, [0.0, float("inf")], 0.0]}, "row 2 (game 1): sigma_add must be finite and not negative"),
        ({"beta_add": [0.0, 0.0, -0.5, 0.0]}, "row 2 (game 1): beta_add must be finite and not negative"),
        ({"beta_add": [float("nan"), 0.0, 0.0, 0.0]}, "row 0 (game 0): beta_add must be finite and not negative"),
        ({"beta_add": [0.0, float("inf"), 0.0, 0.0]}, "row 0 (game 0): beta_add must be finite and not negative"),
    ],
)
def test_invalid_adjustments_raise_with_the_row(kwargs, message):
    with pytest.raises(ValueError) as error:
        trueskill_rs.TrueSkill().rate_series([0, 0, 1, 1], ["a", "b", ["a", "c"], "b"], [0, 1, 0, 1], **kwargs)
    assert message in str(error.value)


def merged(prior, posteriors, widen=0.0):
    """同じ事前の強さ (sigma を widen だけ広げたもの) から別々に更新した結果を、情報の掛け合わせで 1 つにした (mu, sigma)。"""
    pi0 = 1.0 / (prior[1] ** 2 + widen**2)
    tau0 = prior[0] * pi0
    pi = pi0 + sum(1.0 / s**2 - pi0 for _, s in posteriors)
    tau = tau0 + sum(m / s**2 - tau0 for m, s in posteriors)
    return tau / pi, pi**-0.5


SHARED_TEAMS = [["h1", "T"], ["h2", "U"], ["h3", "T"], ["h4", "V"], ["h5", "T"]]
SHARED_RANKS = [1, 2, 3, 4, 5]
SHARED_START = {"T": (3.0, 2.0), "U": (0.0, 2.0), "V": (-1.0, 1.0), "h1": (25.0, 6.0), "h3": (28.0, 4.0)}


def copies_of_the_shared(env, **kwargs):
    """SHARED_TEAMS の T を、チームごとに別の人 (T0, T1, T2。開始時の強さは同じ) にして計算した結果。"""
    teams = [[team[0], f"T{k // 2}" if team[1] == "T" else team[1]] for k, team in enumerate(SHARED_TEAMS)]
    start = SHARED_START | {f"T{k}": SHARED_START["T"] for k in range(3)}
    return env.rate_series(["m"] * 5, teams, SHARED_RANKS, ratings=start, **kwargs)


def test_a_shared_player_is_updated_once_with_the_information_of_all_his_teams():
    env = trueskill_rs.TrueSkill()
    rated = env.rate_series(["m"] * 5, SHARED_TEAMS, SHARED_RANKS, ratings=SHARED_START, shared_players=True)
    apart = copies_of_the_shared(env)
    assert rated["T"] == pytest.approx(merged(SHARED_START["T"], [apart["T0"], apart["T1"], apart["T2"]], widen=env.tau))
    for other in ("h1", "h2", "h3", "h4", "h5", "U", "V"):
        assert rated[other] == apart[other]
    assert rated["T"][1] < min(apart[f"T{k}"][1] for k in range(3))
    assert apart["T0"][0] > 3.0 > apart["T2"][0]


def test_a_shared_player_is_widened_by_tau_and_sigma_add_only_once():
    env = trueskill_rs.TrueSkill(tau=0.7)
    sigma_add = [[0.0, 1.5], [0.4, 0.0], [0.0, 1.5], [0.0, 0.2], [0.0, 1.5]]
    rated = env.rate_series(["m"] * 5, SHARED_TEAMS, SHARED_RANKS, ratings=SHARED_START, sigma_add=sigma_add, shared_players=True)
    apart = copies_of_the_shared(env, sigma_add=sigma_add)
    widen = (0.7**2 + 1.5**2) ** 0.5
    assert rated["T"] == pytest.approx(merged(SHARED_START["T"], [apart["T0"], apart["T1"], apart["T2"]], widen=widen))
    assert rated["T"] != pytest.approx(merged(SHARED_START["T"], [apart["T0"], apart["T1"], apart["T2"]], widen=0.7))
    assert rated["h2"] == apart["h2"]


def test_a_shared_player_carries_the_merged_rating_into_the_next_match():
    env = trueskill_rs.TrueSkill()
    match_ids = ["m1"] * 5 + ["m2"] * 2
    teams = SHARED_TEAMS + [["h1", "T"], ["h2", "U"]]
    ranks = SHARED_RANKS + [2, 1]
    rated, before = env.rate_series(match_ids, teams, ranks, ratings=SHARED_START, return_before=True, shared_players=True)
    first = env.rate_series(["m1"] * 5, SHARED_TEAMS, SHARED_RANKS, ratings=SHARED_START, shared_players=True)
    assert [row[1] for row in before[:5:2]] == [SHARED_START["T"]] * 3
    assert before[5] == [first["h1"], first["T"]]
    second = env.rate_series(["m2"] * 2, teams[5:], ranks[5:], ratings=first)
    assert {player: rated[player] for player in second} == second
    assert {player: rated[player] for player in ("h3", "h4", "h5", "V")} == {player: first[player] for player in ("h3", "h4", "h5", "V")}


def test_shared_players_changes_nothing_when_nobody_is_shared():
    match_ids, teams, ranks = team_series(4)
    env = trueskill_rs.TrueSkill()
    assert env.rate_series(match_ids, teams, ranks, shared_players=True) == env.rate_series(match_ids, teams, ranks)


def test_a_player_in_two_teams_is_rejected_unless_shared_and_never_twice_in_a_team():
    env = trueskill_rs.TrueSkill()
    with pytest.raises(ValueError, match="row 2: player .* appears twice in game"):
        env.rate_series(["m"] * 5, SHARED_TEAMS, SHARED_RANKS)
    with pytest.raises(ValueError, match="row 1: player .* appears twice in game"):
        env.rate_series(["m"] * 2, [["a", "T"], ["b", "T", "T"]], [1, 2], shared_players=True)
    with pytest.raises(ValueError, match="row 2: player .* has different sigma_add in game"):
        env.rate_series(
            ["m"] * 5, SHARED_TEAMS, SHARED_RANKS, shared_players=True,
            sigma_add=[[0.0, 1.0], [0.0, 0.0], [0.0, 2.0], [0.0, 0.0], [0.0, 1.0]],
        )


def test_a_warning_tells_that_a_player_was_shared():
    env = trueskill_rs.TrueSkill()
    with pytest.warns(UserWarning, match="more than one team of the same game"):
        env.rate_series(["m"] * 5, SHARED_TEAMS, SHARED_RANKS, shared_players=True)
    match_ids, teams, ranks = team_series(4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        env.rate_series(match_ids, teams, ranks, shared_players=True)
        env.rate_series(["m1", "m1", "m2", "m2"], [["a", "T"], ["b", "U"], ["c", "T"], ["d", "U"]], [1, 2, 1, 2], shared_players=True)
