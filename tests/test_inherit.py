"""rate_series の inherit (元のメンバーの強さを、受け手の始めの強さへ渡す指定) と periods (before を期間の始めの値にする指定)。"""

import random

import pytest

import trueskill_rs

SYSTEMS = [
    lambda: trueskill_rs.TrueSkill(mu=25.0, sigma=8.0, beta=4.0, tau=0.1, draw_probability=0.0),
    lambda: trueskill_rs.EloMMR(mu=25.0, sigma=8.0, beta=4.0, tau=0.1),
    lambda: trueskill_rs.EloMMR(mu=25.0, sigma=8.0, beta=4.0, tau=0.1, max_history_by_member=[4, 0, 0], solver="newton"),
]


def series(seed, games=40):
    """受け手 (h)・ふつうのメンバー (j)・元 (g) の 3 人チームの試合。元は複数のチームに出る。"""
    rng = random.Random(seed)
    match_ids, teams, ranks, weights, sigma_add, first, seen = [], [], [], [], [], [], set()
    for game in range(games):
        horses = rng.sample(range(30), 4)
        order = rng.sample(range(4), 4)
        for horse, rank in zip(horses, order):
            match_ids.append(game)
            teams.append([f"h{horse}", f"j{rng.randrange(6)}:{game}:{horse}", f"g{horse % 5}"])
            ranks.append(rank)
            weights.append([1.0, 1.0, rng.choice([0.2, 0.6, 1.0])])
            sigma_add.append([rng.choice([0.0, 0.5]), 0.0, 0.05])
            first.append(horse not in seen)
            seen.add(horse)
    start = {f"g{n}": (rng.uniform(-3, 3), 2.0) for n in range(5)}
    return match_ids, teams, ranks, weights, sigma_add, first, start


@pytest.mark.parametrize("system", SYSTEMS)
def test_without_inherit_the_series_is_what_it_was(system):
    match_ids, teams, ranks, weights, sigma_add, _, start = series(1)
    options = dict(ratings=start, return_before=True, sigma_add=sigma_add, weights=weights, shared_players=True)
    with pytest.warns(UserWarning):
        plain = system().rate_series(match_ids, teams, ranks, **options)
    with pytest.warns(UserWarning):
        assert system().rate_series(match_ids, teams, ranks, inherit=None, **options) == plain


@pytest.mark.parametrize("system", SYSTEMS[:2])
def test_one_game_is_the_game_with_the_source_moved_into_the_receiver(system):
    """受け手に元の mu を足し、元を mu 0 として 1 試合を計算したものと同じ。元の更新は、元の mu からの差として受ける。"""
    env = system()
    start = {"a": (24.0, 6.0), "b": (27.0, 5.0), "ga": (3.0, 2.0), "gb": (-1.5, 1.0)}
    teams, weights = [["a", "ga"], ["b", "gb"]], [[1.0, 0.5], [1.0, 0.8]]
    inherit = {"to": 0, "from": [0.0, 0.5], "rows": [True, False]}
    final, before = env.rate_series([0, 0], teams, [0, 1], ratings=start, weights=weights, return_before=True, inherit=inherit)
    assert before == [[(25.5, 6.0), (3.0, 2.0)], [(27.0, 5.0), (-1.5, 1.0)]]
    moved = env.rate([[(25.5, 6.0), (0.0, 2.0)], [(27.0, 5.0), (0.0, 1.0)]], ranks=[0, 1], weights=weights)
    expected = {"a": moved[0][0], "ga": (moved[0][1][0] + 3.0, moved[0][1][1]), "b": moved[1][0], "gb": (moved[1][1][0] - 1.5, moved[1][1][1])}
    for player, (mu, sigma) in expected.items():
        assert final[player] == pytest.approx((mu, sigma), abs=1e-9), player
    assert final["ga"][0] > 3.0 and final["gb"][0] < -1.5 and final["ga"][1] < 2.0

    included = env.rate_series([0, 0], teams, [0, 1], ratings=start, weights=weights)
    assert included["a"] != pytest.approx(final["a"], abs=1e-3)


@pytest.mark.parametrize("system", SYSTEMS)
def test_the_value_of_a_source_never_enters_the_team_after_the_hand_over(system):
    """渡す行が無ければ、元の mu をいくらずらしても、ほかのメンバーの結果は変わらず、元はずらした分だけずれる。"""
    match_ids, teams, ranks, weights, sigma_add, _, start = series(2)
    options = dict(sigma_add=sigma_add, weights=weights, shared_players=True)
    inherit = {"to": 0, "from": [0.0, 0.0, 1.0], "rows": [False] * len(teams)}
    moved_start = {player: (mu + 10.0, sigma) for player, (mu, sigma) in start.items()}
    with pytest.warns(UserWarning):
        base = system().rate_series(match_ids, teams, ranks, ratings=start, inherit=inherit, **options)
    with pytest.warns(UserWarning):
        moved = system().rate_series(match_ids, teams, ranks, ratings=moved_start, inherit=inherit, **options)
    for player, (mu, sigma) in base.items():
        shift = 10.0 if player.startswith("g") else 0.0
        assert moved[player] == pytest.approx((mu + shift, sigma), abs=1e-7), player
    with pytest.warns(UserWarning):
        included = system().rate_series(match_ids, teams, ranks, ratings=start, **options)
    assert max(abs(included[p][0] - base[p][0]) for p in base if p.startswith("h")) > 0.1
    assert any(abs(base[p][0] - start[p][0]) > 0.05 for p in start)


@pytest.mark.parametrize("system", SYSTEMS)
def test_the_receiver_starts_from_the_sources_at_the_marked_rows_only(system):
    match_ids, teams, ranks, weights, sigma_add, first, start = series(3)
    options = dict(ratings=start, return_before=True, sigma_add=sigma_add, weights=weights, shared_players=True)
    with pytest.warns(UserWarning):
        _, before = system().rate_series(match_ids, teams, ranks, inherit={"to": 0, "from": [0.0, 0.0, 0.5], "rows": first}, **options)
    marked = [row for row, flag in enumerate(first) if flag]
    assert len(marked) > 10
    for row in marked:
        assert before[row][0] == pytest.approx((25.0 + 0.5 * before[row][2][0], 8.0), abs=1e-12)
    assert any(abs(before[row][2][0] - start[teams[row][2]][0]) > 0.05 for row in marked)
    with pytest.warns(UserWarning):
        _, unmarked = system().rate_series(match_ids, teams, ranks, inherit={"to": 0, "from": [0.0, 0.0, 0.5], "rows": [False] * len(teams)}, **options)
    assert all(unmarked[row][0] == (25.0, 8.0) for row in marked)


@pytest.mark.parametrize("system", SYSTEMS[:2])
def test_by_sigma_scales_the_weight_of_the_sources_by_what_is_left_of_the_receiver(system):
    env = system()
    start = {"a": (24.0, 6.0), "b": (27.0, 3.0), "c": (26.0, 1.0), "ga": (3.0, 2.0), "gb": (-1.5, 1.0), "gc": (0.5, 1.5)}
    teams, weights = [["a", "ga"], ["b", "gb"], ["c", "gc"]], [[1.0, 0.5], [1.0, 0.8], [1.0, 1.0]]
    inherit = {"to": 0, "from": [0.0, 1.0], "rows": [False] * 3, "by_sigma": (5.0, 2.0)}
    final = env.rate_series([0, 0, 0], teams, [0, 1, 2], ratings=start, weights=weights, inherit=inherit)
    left = [1.0, (9.0 - 4.0) / (25.0 - 4.0), 0.0]
    scaled = [[1.0, max(weight[1] * share, 0.0001)] for weight, share in zip(weights, left)]
    moved = env.rate([[(24.0, 6.0), (0.0, 2.0)], [(27.0, 3.0), (0.0, 1.0)], [(26.0, 1.0), (0.0, 1.5)]], ranks=[0, 1, 2], weights=scaled)
    for team, (receiver, source) in zip(moved, teams):
        assert final[receiver] == pytest.approx(team[0], abs=1e-9)
        assert final[source] == pytest.approx((team[1][0] + start[source][0], team[1][1]), abs=1e-9)
    assert final["gc"][0] == pytest.approx(start["gc"][0], abs=1e-3)
    unscaled = env.rate_series([0, 0, 0], teams, [0, 1, 2], ratings=start, weights=weights, inherit=inherit | {"by_sigma": None})
    assert abs(unscaled["gc"][0] - start["gc"][0]) > 0.01


@pytest.mark.parametrize("system", SYSTEMS[:2])
@pytest.mark.parametrize(
    ("inherit", "message"),
    [
        ({"to": 1, "from": [0.0, 1.0], "rows": [False, False]}, "`to` must be a position whose `from` is 0"),
        ({"to": 2, "from": [0.0, 1.0], "rows": [False, False]}, "`to` must be a position whose `from` is 0"),
        ({"to": 0, "from": [0.0, float("nan")], "rows": [False, False]}, "`from` must be finite"),
        ({"to": 0, "from": [0.0, 1.0], "rows": [False]}, "`rows` must have one value for each row"),
        ({"to": 0, "from": [0.0, 1.0, 1.0], "rows": [False, False]}, "the team must have 3 players"),
        ({"to": 0, "from": [0.0, 1.0], "rows": [False, False], "by_sigma": (2.0, 2.0)}, "start > floor >= 0"),
        ({"to": 0, "from": [0.0, 1.0], "rows": [False, False], "by_sigma": (2.0, -1.0)}, "start > floor >= 0"),
        ({"to": 0, "from": [0.0, 1.0], "rows": [False, False], "bysigma": (2.0, 1.0)}, "unknown key"),
        ({"to": 0, "rows": [False, False]}, "is required"),
    ],
)
def test_a_wrong_inherit_is_refused(system, inherit, message):
    with pytest.raises(ValueError, match=message):
        system().rate_series([0, 0], [["a", "ga"], ["b", "gb"]], [0, 1], inherit=inherit)


@pytest.mark.parametrize("system", SYSTEMS)
def test_a_series_is_the_series_with_a_member_that_cancels_the_sources(system):
    """元の mu をチームに足さない事は、元の mu × 度合いを打ち消す定数のメンバーを足したのと同じ (覚えている出来があっても)。"""
    match_ids, teams, ranks, weights, sigma_add, _, start = series(4)
    inherit = {"to": 0, "from": [0.0, 0.0, 1.0], "rows": [False] * len(teams)}
    options = dict(sigma_add=sigma_add, shared_players=True)
    with pytest.warns(UserWarning):
        final, before = system().rate_series(match_ids, teams, ranks, ratings=start, weights=weights, return_before=True, inherit=inherit, **options)
    small = 1e-3
    cancel = {f"c{row}": (-weight[2] * values[2][0] / small, 1e-9) for row, (weight, values) in enumerate(zip(weights, before))}
    with_cancel = [[*team, f"c{row}"] for row, team in enumerate(teams)]
    env = system()
    if getattr(env, "max_history_by_member", None):
        env = trueskill_rs.EloMMR(mu=25.0, sigma=8.0, beta=4.0, tau=0.1, max_history_by_member=[4, 0, 0, 0], solver="newton")
    with pytest.warns(UserWarning):
        reference = env.rate_series(
            match_ids, with_cancel, ranks, ratings=start | cancel, weights=[[*weight, small] for weight in weights],
            sigma_add=[[*add, 0.0] for add in sigma_add], shared_players=True,
        )
    for player, rating in final.items():
        assert reference[player] == pytest.approx(rating, abs=2e-4), player


def test_a_player_who_stops_being_a_source_joins_the_team_again():
    env = SYSTEMS[0]()
    start = {"x": (3.0, 2.0), "a": (24.0, 6.0), "b": (27.0, 5.0), "y": (1.0, 2.0), "z": (-1.0, 2.0)}
    inherit = {"to": 0, "from": [0.0, 1.0], "rows": [False] * 4}
    final = env.rate_series([0, 0, 1, 1], [["a", "x"], ["b", "y"], ["x", "z"], ["b", "y"]], [0, 1, 0, 1], ratings=start, inherit=inherit)
    after_first = env.rate_series([0, 0], [["a", "x"], ["b", "y"]], [0, 1], ratings=start, inherit=inherit | {"rows": [False] * 2})
    second = env.rate_series([1, 1], [["x", "z"], ["b", "y"]], [0, 1], ratings=start | after_first, inherit=inherit | {"rows": [False] * 2})
    for player, rating in (after_first | second).items():
        assert final[player] == pytest.approx(rating, abs=1e-12), player
    silenced = env.rate([[(0.0, after_first["x"][1]), (0.0, 2.0)], [after_first["b"], (0.0, after_first["y"][1])]], ranks=[0, 1])
    assert final["x"][0] != pytest.approx(silenced[0][0][0] + after_first["x"][0], abs=1e-3)


@pytest.mark.parametrize("system", SYSTEMS)
def test_periods_return_the_ratings_before_the_first_game_of_the_period(system):
    match_ids, teams, ranks, weights, sigma_add, first, start = series(5)
    periods = [f"p{game // 6}" for game in match_ids]
    options = dict(ratings=start, return_before=True, sigma_add=sigma_add, weights=weights, shared_players=True)
    with pytest.warns(UserWarning):
        final, before = system().rate_series(match_ids, teams, ranks, **options)
    with pytest.warns(UserWarning):
        final_kept, kept = system().rate_series(match_ids, teams, ranks, periods=periods, **options)
    assert final_kept == final
    seen, changed = {}, 0
    for period, team, row_before, row_kept in zip(periods, teams, before, kept):
        for player, now, at_start in zip(team, row_before, row_kept):
            assert at_start == seen.setdefault((period, player), now)
            changed += at_start != now
    assert changed > 20


@pytest.mark.parametrize("system", SYSTEMS)
def test_with_periods_the_receiver_gets_the_sources_as_of_the_start_of_the_period(system):
    match_ids, teams, ranks, weights, sigma_add, first, start = series(6)
    periods = [game // 6 for game in match_ids]
    options = dict(ratings=start, return_before=True, sigma_add=sigma_add, weights=weights, shared_players=True, inherit={"to": 0, "from": [0.0, 0.0, 0.5], "rows": first})
    with pytest.warns(UserWarning):
        _, kept = system().rate_series(match_ids, teams, ranks, periods=periods, **options)
    with pytest.warns(UserWarning):
        _, before = system().rate_series(match_ids, teams, ranks, **options)
    marked = [row for row, flag in enumerate(first) if flag]
    for row in marked:
        assert kept[row][0] == pytest.approx((25.0 + 0.5 * kept[row][2][0], 8.0), abs=1e-12)
    assert sum(kept[row][2] != before[row][2] for row in marked) > 3


@pytest.mark.parametrize("system", SYSTEMS[:2])
@pytest.mark.parametrize(
    ("periods", "message"),
    [([0, 0, 0], "periods must have one value for each row"), ([0, 1, 1, 1], "are in different periods"), ([0, 0, 1, 1, 0, 0], "are not consecutive")],
)
def test_wrong_periods_are_refused(system, periods, message):
    rows = len(periods) if len(periods) % 2 == 0 else 4
    teams = [["a"], ["b"]] * (rows // 2)
    with pytest.raises(ValueError, match=message):
        system().rate_series([row // 2 for row in range(rows)], teams, [0, 1] * (rows // 2), periods=periods)


FOLLOW_START = {"a": (24.0, 6.0), "b": (27.0, 5.0), "c": (25.0, 7.0), "g": (3.0, 2.0), "x": (-1.5, 1.0)}
FOLLOW_WEIGHTS = [[1.0, 0.5, 1.0], [1.0, 0.8, 1.0]]


def followed(env, games, follow, by_sigma=None, added=()):
    """`games` は (チーム 2 つ, 渡す行か 2 つ)。1 着は先のチーム。チームは (受け手, 元, その行だけの動かない定数)。

    定数の mu は、`added` (行の番号 → mu) に無ければ 0。
    """
    teams = [[*team, f"k{row}"] for row, team in enumerate(team for pair, _ in games for team in pair)]
    start = FOLLOW_START | {f"k{row}": (dict(added).get(row, 0.0), 1e-9) for row in range(len(teams))}
    inherit = {"to": 0, "from": [0.0, 0.5, 0.0], "rows": [flag for _, flags in games for flag in flags], "by_sigma": by_sigma, "follow": follow}
    return env.rate_series(
        [number for number in range(len(games)) for _ in range(2)], teams, [0, 1] * len(games),
        ratings=start, weights=FOLLOW_WEIGHTS * len(games), return_before=True, inherit=inherit,
    )


@pytest.mark.parametrize("system", SYSTEMS)
def test_without_follow_the_inherited_series_is_what_it_was(system):
    match_ids, teams, ranks, weights, sigma_add, first, start = series(3)
    options = dict(ratings=start, return_before=True, sigma_add=sigma_add, weights=weights, shared_players=True)
    inherit = {"to": 0, "from": [0.0, 0.0, 1.0], "rows": first, "by_sigma": (8.0, 0.0)}
    with pytest.warns(UserWarning):
        plain = system().rate_series(match_ids, teams, ranks, inherit=inherit, **options)
    for follow in (None, [0.0, 0.0, 0.0]):
        with pytest.warns(UserWarning):
            assert system().rate_series(match_ids, teams, ranks, inherit=inherit | {"follow": follow}, **options) == plain
    with pytest.warns(UserWarning):
        assert system().rate_series(match_ids, teams, ranks, inherit=inherit | {"follow": [0.0, 0.0, 1.0]}, **options) != plain


@pytest.mark.parametrize("system", SYSTEMS)
@pytest.mark.parametrize("by_sigma", [None, (8.0, 0.0)])
@pytest.mark.parametrize("rate", [1.0, 0.4])
def test_a_followed_source_adds_what_it_moved_since_it_was_handed(system, by_sigma, rate):
    """受け手に渡した後に元が動いたぶん (follow × 参加の度合い × (今の mu − 渡した時の mu)) を、チームの動かない定数として足した試合と同じ。"""
    env = system()
    earlier = [((["a", "g"], ["b", "x"]), (True, True)), ((["c", "g"], ["b", "x"]), (True, False))]
    last = [((["a", "g"], ["b", "x"]), (False, False))]
    follow = [0.0, rate, 0.0]
    state, before = followed(env, earlier, follow, by_sigma)
    handed_g_to_c = before[2][1][0]
    assert before[2][0] == pytest.approx((25.0 + 0.5 * handed_g_to_c, 7.0)) and handed_g_to_c != 3.0

    def used(receiver, weight, ratings):
        return weight if by_sigma is None else weight * min(1.0, ratings[receiver][1] ** 2 / by_sigma[0] ** 2)

    after_first, _ = followed(env, earlier[:1], follow, by_sigma)
    moved_b_second = rate * used("b", 0.8, after_first) * (after_first["x"][0] + 1.5)
    moved_a = rate * used("a", 0.5, state) * (state["g"][0] - 3.0)
    moved_b = rate * used("b", 0.8, state) * (state["x"][0] + 1.5)
    assert abs(moved_a) > 1e-3 and abs(moved_b) > 1e-3 and abs(moved_b_second) > 1e-3
    final, _ = followed(env, earlier + last, follow, by_sigma)
    constant, _ = followed(env, earlier + last, None, by_sigma, {3: moved_b_second, 4: moved_a, 5: moved_b})
    for player in "abcgx":
        assert final[player] == pytest.approx(constant[player], abs=1e-6), player
    silent, _ = followed(env, earlier + last, None, by_sigma)
    assert silent["a"] != pytest.approx(final["a"], abs=1e-4)


@pytest.mark.parametrize("system", SYSTEMS[:2])
def test_follow_counts_only_the_source_that_was_handed_and_only_a_handed_receiver(system):
    """渡した時と別のメンバーが元の位置にいる行と、渡されていない受け手の行では、足す量は 0 (follow の無い時と同じ)。"""
    env = system()
    earlier = [((["a", "g"], ["b", "x"]), (True, False))]
    swapped = earlier + [((["a", "x"], ["c", "g"]), (False, False))]
    assert followed(env, swapped, [0.0, 1.0, 0.0])[0] == followed(env, swapped, None)[0]
    same = earlier + [((["a", "g"], ["c", "x"]), (False, False))]
    assert followed(env, same, [0.0, 1.0, 0.0])[0] != followed(env, same, None)[0]


def test_follow_is_checked():
    env = SYSTEMS[0]()
    games = [((["a", "g"], ["b", "x"]), (True, True))]
    for follow in ([0.0, 1.0], [1.0, 1.0, 0.0], [0.0, float("nan"), 0.0]):
        with pytest.raises(ValueError, match="follow"):
            followed(env, games, follow)
    teams = [["a", "g"], ["b", "x"], ["a", "x"], ["a", "g"]]
    inherit = {"to": 0, "from": [0.0, 0.5], "rows": [True, False, False, False], "follow": [0.0, 1.0]}
    assert env.rate_series([0, 0], teams[:2], [0, 1], ratings=FOLLOW_START, inherit=inherit | {"rows": [True, False]})
    with pytest.raises(ValueError, match="receiver appears twice"), pytest.warns(UserWarning):
        env.rate_series([0, 0, 1, 1], teams, [0, 1, 0, 1], ratings=FOLLOW_START, inherit=inherit, shared_players=True)
