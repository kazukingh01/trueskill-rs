"""EloMMR が、式をそのまま書いた Python の計算と同じ結果になる事と、TrueSkill と同じ呼び方ができる事を確かめる。"""

import math
import random

import pytest
from scipy.optimize import brentq

import trueskill_rs
from test_series import one_by_one, series

BETA = 25 / 6
INF = float("inf")


def tanh_width(deviation):
    return 2 * math.sqrt(3) * deviation / math.pi


# ID の頭文字ごとの、チームの中の位置 (`team_series` の並び)。
POSITIONS = "hj"


class Reference:
    """EloMMR.rate_series の式。players は ID → [正規分布の mu, 正規分布の重み, 覚えている出来 [(出来, arg, out)], mu, sigma]。

    覚えておく数は、max_history_by_member が有れば ID の頭文字の位置 (`POSITIONS`) の値、無ければ max_history。
    """

    def __init__(self, env, ratings):
        self.env = env
        self.players = {i: [mu, sigma**-2, [], mu, sigma] for i, (mu, sigma) in ratings.items()}

    def pull(self, player, s):
        normal_mu, normal_weight, terms, _, _ = player
        return normal_weight * (s - normal_mu) + sum(out * math.tanh((s - p) * arg) for p, arg, out in terms)

    def widen(self, player, variance):
        if variance == 0:
            return
        normal_mu, normal_weight, terms, mu, sigma = player
        decay = sigma**2 / (sigma**2 + variance)
        transfer = decay**self.env.transfer_speed
        remembered = sum(arg * out * 6 / math.pi**2 for _, arg, out in terms)
        kept, moved = transfer * normal_weight, (1 - transfer) * (normal_weight + remembered)
        player[0] = (kept * normal_mu + moved * mu) / (kept + moved)
        player[1] = decay * (kept + moved)
        player[2] = [(p, arg, out * transfer * decay) for p, arg, out in terms if out * transfer * decay > 0]
        player[4] = math.sqrt(sigma**2 + variance)

    def game(self, teams, ranks, weights=None, sigma_add=None, beta_add=None, min_delta=1e-4):
        env = self.env
        weights = [[max(w, min_delta) for w in row] for row in (weights or [[1.0] * len(team) for team in teams])]
        sigma_add = sigma_add or [[0.0] * len(team) for team in teams]
        beta_add = beta_add or [0.0] * len(teams)
        variances = [[self.players[i][4] ** 2 + env.tau**2 + add**2 for i, add in zip(team, adds)] for team, adds in zip(teams, sigma_add)]
        mus = [sum(w * self.players[i][3] for w, i in zip(row, team)) for row, team in zip(weights, teams)]
        skills = [sum(w**2 * v for w, v in zip(row, vs)) for row, vs in zip(weights, variances)]
        noises = [sum(w**2 * env.beta**2 for w in row) + add**2 for row, add in zip(weights, beta_add)]
        found = {}
        for t, team in enumerate(teams):
            def rank_equation(p):
                total = 0.0
                for other in range(len(teams)):
                    deviation = math.sqrt(skills[other] + noises[other])
                    side = 1.0 if ranks[other] < ranks[t] else -1.0 if ranks[other] > ranks[t] else 0.0
                    total += (math.tanh((p - mus[other]) / tanh_width(deviation)) + side) / deviation
                return total

            performance = brentq(rank_equation, -1e7, 1e7, xtol=1e-13)
            for i, w, v, add in zip(team, weights[t], variances[t], sigma_add[t]):
                value = self.players[i][3] + (performance - mus[t]) / w
                found.setdefault(i, (add, []))[1].append((value, (skills[t] + noises[t] - w**2 * v) / w**2))
        for i, (add, performances) in found.items():
            player = self.players[i]
            self.widen(player, env.tau**2 + add**2)
            precision = player[4] ** -2
            for value, variance in performances:
                deviation = math.sqrt(variance)
                player[2].append((value, 1 / tanh_width(deviation), math.pi / (math.sqrt(3) * deviation)))
                precision += 1 / variance
            player[3] = brentq(lambda s: self.pull(player, s), -1e9, 1e9, xtol=1e-13)
            player[4] = precision**-0.5
            limit = env.max_history if env.max_history_by_member is None else env.max_history_by_member[POSITIONS.index(i[0])]
            while limit is not None and len(player[2]) > limit:
                p, arg, out = player[2].pop(0)
                weight = player[1] + arg * out * 6 / math.pi**2
                force = player[1] * (player[3] - player[0]) + out * math.tanh((player[3] - p) * arg)
                player[0], player[1] = player[3] - force / weight, weight

    def ratings(self):
        return {i: (player[3], player[4]) for i, player in self.players.items()}


def flat(groups):
    return [value for group in groups for rating in group for value in rating]


def team_series(seed, games=40, horses=25, jockeys=6):
    """馬と騎手のチームの試合。同じ馬・騎手が何度も出る。戻り値は rate_series の引数と、開始の強さ。"""
    rng = random.Random(seed)
    rows = {name: [] for name in ("match_ids", "teams", "ranks", "weights", "sigma_add", "beta_add")}
    for game in range(games):
        entrants = rng.sample(range(horses), rng.randint(2, 10))
        riders = rng.sample(range(jockeys), len(entrants)) if len(entrants) <= jockeys else [None] * len(entrants)
        for horse, rider in zip(entrants, riders):
            team = [f"h{horse}"] + ([f"j{rider}"] if rider is not None else [])
            rows["match_ids"].append(game)
            rows["teams"].append(team)
            rows["ranks"].append(rng.randint(1, len(entrants)))
            rows["weights"].append([rng.uniform(0.3, 1.2) for _ in team])
            rows["sigma_add"].append([rng.choice([0.0, rng.uniform(0, 2)]) for _ in team])
            rows["beta_add"].append(rng.choice([0.0, rng.uniform(0, 5)]))
    ratings = {f"h{h}": (rng.gauss(25, 4), rng.uniform(1, 8)) for h in range(horses)}
    ratings |= {f"j{j}": (rng.gauss(0, 1), rng.uniform(0.2, 2)) for j in range(jockeys)}
    return rows, ratings


def by_reference(env, rows, ratings, min_delta=1e-4):
    reference = Reference(env, ratings)
    start = 0
    while start < len(rows["match_ids"]):
        end = start
        while end < len(rows["match_ids"]) and rows["match_ids"][end] == rows["match_ids"][start]:
            end += 1
        reference.game(*(rows[name][start:end] for name in ("teams", "ranks", "weights", "sigma_add", "beta_add")), min_delta=min_delta)
        start = end
    return reference.ratings()


@pytest.mark.parametrize("solver", ["bisection", "newton"])
@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize(("tau", "transfer_speed", "max_history"), [(0.0, 1.0, None), (0.3, 1.0, None), (0.3, 0.0, None), (0.3, INF, None), (0.3, 2.5, 3), (0.0, 1.0, 1)])
def test_rate_series_matches_the_formula(seed, tau, transfer_speed, max_history, solver):
    rows, ratings = team_series(seed)
    env = trueskill_rs.EloMMR(beta=BETA, tau=tau, transfer_speed=transfer_speed, max_history=max_history, solver=solver)
    rated = env.rate_series(**rows, ratings=ratings)
    expected = by_reference(env, rows, ratings)
    used = [i for i in ratings if i in rated]
    assert len(used) > 20
    assert flat([[rated[i] for i in used]]) == pytest.approx(flat([[expected[i] for i in used]]), rel=1e-7, abs=1e-7)


def test_the_solvers_give_the_same_answer_by_different_steps():
    """newton は bisection と同じ根を、別の手順で求める (止める幅の中で一致し、ビットまでは一致しない)。"""
    rows, ratings = team_series(3, games=120)
    by_solver = {solver: trueskill_rs.EloMMR(beta=BETA, tau=0.3, solver=solver) for solver in ("bisection", "newton")}
    rated = {solver: env.rate_series(**rows, ratings=ratings) for solver, env in by_solver.items()}
    assert rated["bisection"] == trueskill_rs.EloMMR(beta=BETA, tau=0.3).rate_series(**rows, ratings=ratings)
    assert flat([list(rated["newton"].values())]) == pytest.approx(flat([list(rated["bisection"].values())]), rel=1e-9, abs=1e-9)
    assert rated["newton"] != rated["bisection"]
    groups = [[(40.0, 2.0), (1.0, 0.5)], [(20.0, 6.0)], [(25.0, 3.0)], [(31.0, 1.0)]]
    one = {solver: env.rate(groups, [4, 1, 2, 2], [[1.0, 0.5], [1.0], [1.0], [1.0]]) for solver, env in by_solver.items()}
    assert flat(one["newton"]) == pytest.approx(flat(one["bisection"]), rel=1e-9, abs=1e-9) and one["newton"] != one["bisection"]


@pytest.mark.parametrize("solver", ["bisection", "newton"])
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("limits", [[None, 0], [0, None], [2, 5], [0, 0]])
def test_each_position_of_the_team_remembers_its_own_number_of_performances(seed, limits, solver):
    rows, ratings = team_series(seed, jockeys=12)
    assert {len(team) for team in rows["teams"]} == {2}
    env = trueskill_rs.EloMMR(beta=BETA, tau=0.3, max_history=7, max_history_by_member=limits, solver=solver)
    rated = env.rate_series(**rows, ratings=ratings)
    expected = by_reference(env, rows, ratings)
    used = [i for i in ratings if i in rated]
    assert len(used) > 20
    assert flat([[rated[i] for i in used]]) == pytest.approx(flat([[expected[i] for i in used]]), rel=1e-7, abs=1e-7)
    if limits[0] == limits[1]:
        assert rated == trueskill_rs.EloMMR(beta=BETA, tau=0.3, max_history=limits[0], solver=solver).rate_series(**rows, ratings=ratings)
    else:
        for scalar in (*limits, 7):
            other = trueskill_rs.EloMMR(beta=BETA, tau=0.3, max_history=scalar, solver=solver).rate_series(**rows, ratings=ratings)
            assert flat([[rated[i] for i in used]]) != pytest.approx(flat([[other[i] for i in used]]), rel=1e-7, abs=1e-7)


def test_the_positions_of_max_history_by_member_must_fit_the_teams():
    env = trueskill_rs.EloMMR(beta=BETA, max_history_by_member=[None, 0, 0])
    assert (env.max_history_by_member, env.max_history) == ([None, 0, 0], None)
    assert trueskill_rs.EloMMR().max_history_by_member is None
    games, ranks = ["g", "g", "k", "k"], [1, 2, 1, 2]
    with pytest.raises(ValueError, match="row 1: the team has 2 members but max_history_by_member has 3"):
        env.rate_series(games, [["a", "x", "y"], ["b", "x"], ["a", "x", "y"], ["b", "x", "y"]], ranks, shared_players=True)
    with pytest.raises(ValueError, match="row 2: a player is at positions 1 and 0"):
        env.rate_series(games, [["a", "x", "y"], ["b", "z", "w"], ["x", "a", "y"], ["b", "z", "w"]], ranks)
    swapped = env.rate_series(games, [["a", "x", "y"], ["b", "z", "w"], ["a", "y", "x"], ["b", "w", "z"]], ranks)
    assert swapped["a"][0] > 25.0 > swapped["b"][0]
    assert flat(env.rate([[(25.0, 3.0)], [(25.0, 3.0)]])) == flat(trueskill_rs.EloMMR(beta=BETA).rate([[(25.0, 3.0)], [(25.0, 3.0)]]))


def test_before_is_the_rating_before_each_game():
    rows, ratings = team_series(0, games=3)
    env = trueskill_rs.EloMMR(beta=BETA, tau=0.2)
    _, before = env.rate_series(**rows, ratings=ratings, return_before=True)
    reference = Reference(env, ratings)
    first = rows["match_ids"].count(0)
    assert flat(before[:first]) == flat([[ratings[i] for i in team] for team in rows["teams"][:first]])
    reference.game(*(rows[name][:first] for name in ("teams", "ranks", "weights", "sigma_add", "beta_add")))
    after_first = reference.ratings()
    second = first + rows["match_ids"].count(1)
    assert flat(before[first:second]) == pytest.approx(flat([[after_first[i] for i in team] for team in rows["teams"][first:second]]), rel=1e-7)


@pytest.mark.parametrize("seed", range(5))
def test_rate_matches_the_formula_of_one_game(seed):
    rng = random.Random(100 + seed)
    teams = rng.randint(2, 12)
    groups = [[(rng.gauss(25, 5), rng.uniform(0.3, 8)) for _ in range(rng.randint(1, 4))] for _ in range(teams)]
    ranks = [rng.randint(1, teams) for _ in range(teams)]
    weights = [[rng.uniform(0.05, 1.5) for _ in group] for group in groups]
    env = trueskill_rs.EloMMR(beta=BETA, tau=0.2)
    ids = [[(t, i) for i in range(len(group))] for t, group in enumerate(groups)]
    ratings = {i: rating for row, group in zip(ids, groups) for i, rating in zip(row, group)}
    for given_ranks, used_ranks in ((ranks, ranks), (None, list(range(teams)))):
        reference = Reference(env, ratings)
        reference.game(ids, used_ranks, weights)
        expected = reference.ratings()
        rated = env.rate(groups, given_ranks, weights)
        assert flat(rated) == pytest.approx(flat([[expected[i] for i in row] for row in ids]), rel=1e-7, abs=1e-7)


def test_rate_series_without_memory_matches_one_game_at_a_time():
    """sigma を広げるたびに全てまとめる (transfer_speed が inf) なら、試合ごとに (mu, sigma) から始めるのと同じ。"""
    match_ids, player_ids, ranks = series(0)
    env = trueskill_rs.EloMMR(beta=BETA, tau=0.1, transfer_speed=INF)
    expected = one_by_one(env, match_ids, player_ids, ranks)
    rated = env.rate_series(match_ids, player_ids, ranks)
    assert list(rated) == list(expected)
    assert flat([rated.values()]) == pytest.approx(flat([expected.values()]), rel=1e-9)
    remembering = trueskill_rs.EloMMR(beta=BETA, tau=0.1).rate_series(match_ids, player_ids, ranks)
    assert max(abs(remembering[i][0] - rated[i][0]) for i in rated) > 0.01


def test_the_winner_goes_up_and_the_loser_goes_down_by_the_same_amount():
    env = trueskill_rs.EloMMR(beta=BETA, tau=0.0)
    (winner,), (middle,), (loser,) = env.rate([[(25.0, 3.0)]] * 3)
    assert winner[0] - 25.0 == pytest.approx(25.0 - loser[0])
    assert winner[0] > 25.5 and middle[0] == pytest.approx(25.0)
    assert winner[1] == middle[1] == loser[1] == pytest.approx(math.sqrt(9 * BETA**2 / (9 + BETA**2)))


def test_a_tie_is_between_a_win_and_a_loss():
    env = trueskill_rs.EloMMR(beta=BETA, tau=0.0)
    groups = [[(25.0, 3.0)], [(25.0, 3.0)]]
    won = env.rate(groups, [1, 2])[0][0][0]
    tied = env.rate(groups, [1, 1])
    assert tied[0][0][0] == pytest.approx(25.0) and tied[1][0][0] == pytest.approx(25.0)
    assert won > 25.5


def test_a_result_far_from_the_rating_moves_less_than_trueskill_and_within_the_bound():
    """強い 1 頭が、弱い相手ばかりの中で最下位になった時。動く量は σ² × π ÷ (√3 × 出来のぶれ) を超えない。"""
    groups = [[(60.0, 3.0)]] + [[(25.0, 3.0)]] * 15
    ranks = [16, *range(1, 16)]
    elo = trueskill_rs.EloMMR(beta=BETA, tau=0.0).rate(groups, ranks)[0][0][0]
    gaussian = trueskill_rs.TrueSkill(beta=BETA, tau=0.0, draw_probability=0.002).rate(groups, ranks)[0][0][0]
    bound = 9.0 * math.pi / (math.sqrt(3) * BETA)
    assert 60.0 - bound <= elo < 60.0 - 0.99 * bound
    assert gaussian < elo - 3.0


def jump(env):
    """強さ 25 と見られている x が、25 相当の出来を 3 回の後、45 相当の出来を続ける。戻り値は試合ごとの x の mu。"""
    match_ids, teams, ranks, ratings = [], [], [], {"x": (25.0, 2.0)}
    for game in range(12):
        level = 25.0 if game < 3 else 45.0
        rivals = [f"r{game}_{i}" for i in range(8)]
        ratings |= {rival: (level - 3.5 + i, 0.01) for i, rival in enumerate(rivals)}
        order = rivals[:4] + ["x"] + rivals[4:]
        for place, name in enumerate(reversed(order), start=1):
            match_ids.append(game)
            teams.append(name)
            ranks.append(place)
    return [env.rate_series(match_ids[: 9 * n], teams[: 9 * n], ranks[: 9 * n], ratings=ratings)["x"][0] for n in range(1, 13)]


def test_remembered_performances_are_judged_again_by_later_results():
    """覚えていると、後から続いた高い出来で、最初の高い出来も外れた結果ではなくなり、覚えない時より追いつく。"""
    remembering = jump(trueskill_rs.EloMMR(beta=BETA, tau=0.3, transfer_speed=0.0))
    forgetting = jump(trueskill_rs.EloMMR(beta=BETA, tau=0.3, transfer_speed=INF))
    assert remembering[2] == pytest.approx(forgetting[2], abs=0.1)
    assert remembering[-1] > forgetting[-1] + 3.0
    assert remembering[9] - remembering[8] > 1.5 * (remembering[4] - remembering[3])
    assert forgetting[9] - forgetting[8] < forgetting[4] - forgetting[3]


def test_the_members_of_more_variance_and_weight_move_more():
    env = trueskill_rs.EloMMR(beta=BETA, tau=0.0)
    groups = [[(25.0, 3.0), (0.0, 1.0), (2.0, 2.0)], [(26.0, 2.0)]]
    rated = env.rate(groups, [1, 2], [[1.0, 0.5, 0.25], [1.0]])[0]
    moves = [after[0] - before[0] for after, before in zip(rated, groups[0])]
    assert moves[0] > moves[2] > moves[1] > 0.0
    total = 9.0 + 0.25 * 1.0 + 0.0625 * 4.0 + (1.0 + 0.25 + 0.0625) * BETA**2
    assert [after[1] ** 2 for after in rated] == pytest.approx([9.0 * (1 - 9.0 / total), 1.0 * (1 - 0.25 / total), 4.0 * (1 - 0.0625 * 4.0 / total)])


def test_a_member_of_almost_no_sigma_stays():
    env = trueskill_rs.EloMMR(beta=BETA, tau=0.0)
    rated = env.rate([[(25.0, 3.0), (5.0, 1e-6)], [(25.0, 3.0)]], [1, 2])
    assert rated[0][1] == pytest.approx((5.0, 1e-6), rel=1e-9)
    assert rated[0][0][0] > 25.1


def test_beta_add_makes_the_result_count_less_for_that_team_and_its_opponents():
    env = trueskill_rs.EloMMR(beta=BETA, tau=0.0)
    ratings = {"a": (25.0, 3.0), "b": (25.0, 3.0)}
    plain = env.rate_series(["g", "g"], ["a", "b"], [1, 2], ratings=ratings)
    noisy = env.rate_series(["g", "g"], ["a", "b"], [1, 2], ratings=ratings, beta_add=[8.0, 0.0])
    assert 25.0 < noisy["a"][0] < plain["a"][0]
    assert plain["b"][0] < noisy["b"][0] < 25.0
    assert noisy["a"][1] > plain["a"][1] and noisy["b"][1] == pytest.approx(plain["b"][1])


def test_sigma_add_and_tau_widen_before_the_update():
    env = trueskill_rs.EloMMR(beta=BETA, tau=0.0)
    widened = env.rate_series(["g", "g"], ["a", "b"], [1, 2], ratings={"a": (25.0, 5.0), "b": (25.0, 3.0)})
    by_add = env.rate_series(["g", "g"], ["a", "b"], [1, 2], ratings={"a": (25.0, 3.0), "b": (25.0, 3.0)}, sigma_add=[4.0, 0.0])
    assert by_add["a"] == pytest.approx(widened["a"])
    assert by_add["a"][0] > 25.0 + 1.5 * (25.0 - by_add["b"][0])
    both_widened = env.rate_series(["g", "g"], ["a", "b"], [1, 2], ratings={"a": (25.0, 5.0), "b": (25.0, 5.0)})
    by_tau = trueskill_rs.EloMMR(beta=BETA, tau=4.0).rate_series(["g", "g"], ["a", "b"], [1, 2], ratings={"a": (25.0, 3.0), "b": (25.0, 3.0)})
    assert flat([by_tau.values()]) == pytest.approx(flat([both_widened.values()]))


def test_a_shared_player_is_updated_once_from_all_of_its_teams():
    env = trueskill_rs.EloMMR(beta=BETA, tau=0.0)
    ratings = {"a": (25.0, 3.0), "b": (25.0, 3.0), "c": (25.0, 3.0), "t": (0.0, 2.0)}
    rows = {"match_ids": ["g"] * 3, "teams": [["a", "t"], ["b", "t"], ["c"]], "ranks": [1, 2, 3]}
    with pytest.warns(UserWarning):
        rated = env.rate_series(**rows, ratings=ratings, shared_players=True)
    reference = Reference(env, ratings)
    reference.game(rows["teams"], rows["ranks"])
    assert flat([rated.values()]) == pytest.approx(flat([[reference.ratings()[i] for i in rated]]), rel=1e-7)
    assert rated["t"][0] > 0.0 and rated["t"][1] < 2.0
    with pytest.raises(ValueError):
        env.rate_series(**rows, ratings=ratings)


def test_a_weight_below_min_delta_is_raised_to_min_delta():
    env = trueskill_rs.EloMMR(beta=BETA, tau=0.0)
    groups = [[(25.0, 3.0), (1.0, 2.0)], [(25.0, 3.0)]]
    raised = env.rate(groups, [1, 2], [[1.0, 0.0], [1.0]], 0.25)
    assert flat(raised) == pytest.approx(flat(env.rate(groups, [1, 2], [[1.0, 0.25], [1.0]], 0.25)))
    assert raised[0][1][0] > 1.0


def test_the_settings_and_the_wrong_input():
    env = trueskill_rs.EloMMR()
    assert (env.mu, env.sigma, env.beta, env.tau, env.transfer_speed) == pytest.approx((25.0, 25.0 / 3.0, 25.0 / 6.0, 25.0 / 300.0, 1.0))
    assert env.max_history is None and not hasattr(env, "draw_probability")
    assert env.solver == "bisection" and trueskill_rs.EloMMR(solver="newton").solver == "newton"
    with pytest.raises(ValueError, match="solver must be one of"):
        trueskill_rs.EloMMR(solver="secant")
    assert env.rate_series(["g", "g"], ["a", "b"], [1, 2])["a"][0] > 25.0
    with pytest.raises(ValueError):
        env.rate([[(25.0, 3.0)]])
    with pytest.raises(ValueError):
        env.rate([[(25.0, 3.0)], [(25.0, 3.0)]], min_delta=0.0)
    with pytest.raises(ValueError):
        trueskill_rs.EloMMR(transfer_speed=-1.0)


def test_a_member_of_no_sigma_stays_until_it_is_widened():
    env = trueskill_rs.EloMMR(beta=BETA, tau=0.0)
    groups = [[(25.0, 3.0), (5.0, 0.0)], [(25.0, 3.0)]]
    assert env.rate(groups, [1, 2])[0][1] == (5.0, 0.0)
    rated = env.rate_series(["g", "g"], [["a", "f"], ["b"]], [1, 2], ratings={"a": (25.0, 3.0), "f": (5.0, 0.0), "b": (25.0, 3.0)}, sigma_add=[[0.0, 2.0], [0.0]])
    same = env.rate_series(["g", "g"], [["a", "f"], ["b"]], [1, 2], ratings={"a": (25.0, 3.0), "f": (5.0, 2.0), "b": (25.0, 3.0)})
    assert rated["f"] == pytest.approx(same["f"]) and rated["f"][0] > 5.0
