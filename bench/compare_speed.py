"""同じ時系列を 3 通りで更新して、かかった時間を比べる。

python bench/compare_speed.py [試合数]
"""

import random
import sys
import time

import trueskill

import trueskill_rs


def series(matches, players, seed=0):
    rng = random.Random(seed)
    match_ids, player_ids, ranks = [], [], []
    for match in range(matches):
        entrants = rng.sample(range(players), rng.randint(8, 16))
        order = list(range(len(entrants)))
        rng.shuffle(order)
        match_ids += [match] * len(entrants)
        player_ids += entrants
        ranks += order
    return match_ids, player_ids, ranks


def by_match(match_ids):
    start = 0
    while start < len(match_ids):
        end = start
        while end < len(match_ids) and match_ids[end] == match_ids[start]:
            end += 1
        yield start, end
        start = end


def python_trueskill(match_ids, player_ids, ranks, backend):
    env = trueskill.TrueSkill(backend=backend)
    current = {}
    for start, end in by_match(match_ids):
        ids = player_ids[start:end]
        rated = env.rate([(current.get(i) or env.create_rating(),) for i in ids], ranks[start:end])
        current.update({i: group[0] for i, group in zip(ids, rated)})
    return {i: (r.mu, r.sigma) for i, r in current.items()}


def rust_rate_in_python_loop(match_ids, player_ids, ranks):
    env = trueskill_rs.TrueSkill()
    current = {}
    for start, end in by_match(match_ids):
        ids = player_ids[start:end]
        rated = env.rate([[current.get(i, (env.mu, env.sigma))] for i in ids], ranks[start:end])
        current.update({i: group[0] for i, group in zip(ids, rated)})
    return current


def rust_rate_series(match_ids, player_ids, ranks):
    return trueskill_rs.TrueSkill().rate_series(match_ids, player_ids, ranks)


def timed(function, *args):
    start = time.perf_counter()
    result = function(*args)
    return time.perf_counter() - start, result


if __name__ == "__main__":
    matches = int(sys.argv[1]) if len(sys.argv) > 1 else 3400
    args = series(matches, players=matches * 3)
    print(f"{matches} matches, {len(args[0])} rows, {len(set(args[1]))} players")
    base, expected = timed(python_trueskill, *args, None)
    rows = [("python trueskill (default backend)", base, expected)]
    rows.append(("python trueskill (scipy backend)", *timed(python_trueskill, *args, "scipy")))
    rows.append(("trueskill_rs.rate in a python loop", *timed(rust_rate_in_python_loop, *args)))
    rows.append(("trueskill_rs.rate_series", *timed(rust_rate_series, *args)))
    for name, seconds, result in rows:
        worst = max(abs(result[i][0] - expected[i][0]) for i in expected)
        print(f"{name:38s} {seconds:9.3f} s  x{base / seconds:8.1f}  max |mu - default backend| = {worst:.1e}")
