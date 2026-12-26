//! 時系列の試合をまとめて更新する。

use crate::rate::{Error, Rating, RatingSystem};

/// チームの一部のメンバー (元) の強さを、別のメンバー (受け手) の始めの強さへ渡す指定。
///
/// 元のメンバーは「受け手がどれだけ強く始まるか」を表す値で、次のように扱う。
/// - `rows` が true の行では、試合の前に、受け手 (チームの `to` 番め) の mu に Σ `from[位置]` × 元の mu を足す。
/// - 元 (`from` が 0 でない位置) の mu は、どの行でもチームの強さの平均に足さない (受け手に渡し済みのため)。
///   sigma はチームの分散に入り、結果からの更新は参加の度合い (`weights`) に応じて受ける。
/// - `by_sigma` が (始めの sigma, 底の sigma) の時、元の参加の度合いに
///   (受け手の今の sigma² − 底²) ÷ (始め² − 底²) を 0〜1 に収めて掛ける (受け手の sigma は、tau と `sigma_add` を足す前の値)。
/// - `follow` が有る時、`follow[位置]` が 0 でない元は、受け手に渡した後に動いたぶんをチームの強さの平均に足す。
///   足す量は Σ `follow[位置]` × 元の参加の度合い (`by_sigma` を掛けた後) × (元の今の mu − 受け手に渡した時の元の mu)。
///   受け手がこの呼び出しの中で渡されていない行と、その位置の元が渡した時と別のメンバーの行では、その元のぶんは 0。
///   受け手は、同じ試合の 2 つの行に出てこない事。
///
/// 全ての行のチームは `from` と同じ長さである事。`from[to]` は 0、`rows` は行の数、始めの sigma > 底の sigma ≥ 0 である事。
/// `follow` は `from` と同じ長さで、`from` が 0 の位置は 0 である事。
pub struct Inherit<'a> {
    pub to: usize,
    pub from: &'a [f64],
    pub rows: &'a [bool],
    pub by_sigma: Option<(f64, f64)>,
    pub follow: Option<&'a [f64]>,
}

impl Inherit<'_> {
    fn sources(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.from
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, share)| share != 0.0)
    }

    fn check(&self, rows: usize, teams: &[Vec<usize>]) -> Result<(), Error> {
        let invalid = |message: String| Err(Error::InvalidInput(message));
        if self.to >= self.from.len() || self.from[self.to] != 0.0 {
            return invalid("inherit: `to` must be a position whose `from` is 0".to_string());
        }
        if self.from.iter().any(|share| !share.is_finite()) {
            return invalid("inherit: `from` must be finite".to_string());
        }
        if self.rows.len() != rows {
            return invalid("inherit: `rows` must have one value for each row".to_string());
        }
        if let Some(row) = teams.iter().position(|team| team.len() != self.from.len()) {
            return invalid(format!(
                "row {row}: the team must have {} players (inherit)",
                self.from.len()
            ));
        }
        if self.follow.is_some_and(|follow| {
            follow.len() != self.from.len()
                || follow
                    .iter()
                    .zip(self.from)
                    .any(|(rate, &share)| !rate.is_finite() || (share == 0.0 && *rate != 0.0))
        }) {
            return invalid(
                "inherit: `follow` must be finite, as long as `from`, and 0 where `from` is 0"
                    .to_string(),
            );
        }
        if self
            .by_sigma
            .is_some_and(|(start, floor)| !(floor >= 0.0 && start > floor && start.is_finite()))
        {
            return invalid(
                "inherit: `by_sigma` must be (start, floor) with start > floor >= 0".to_string(),
            );
        }
        Ok(())
    }
}

/// 時系列に並んだ試合を先頭から順に更新し、`players` を書き換える。
///
/// 1 行は「ある試合に出た 1 チーム」で、行ごとに `games` (試合の番号)・`teams` (メンバーの
/// `players` の添字)・`ranks` (その試合での順位。小さいほど上位、同じ値は引き分け) を並べる。
/// - 同じ試合の行は連続している事。試合は並んでいる順に処理する。
/// - 1 試合は 2 チーム以上、1 チームは 1 人以上で、同じ人が 1 試合に 2 回出ない事
///   (`shared_players` が true の時は、同じチームに 2 回出ない事)。
///
/// - `sigma_add`・`beta_add`・`weights`: `rate_adjusted` の同名の引数を行ごとに並べたもの
///   (`sigma_add` と `weights` は `teams` と同じ形)。
/// - `shared_players`: true なら、同じ人が 1 試合の複数のチームに出てよい。その人は、出ているチームごとに
///   「そのチームにだけ出ている」として試合を計算し、チームごとの結果から得た情報を全て掛け合わせて 1 回で更新する
///   (同じ人を通じたチームどうしの出来の相関は、その試合の計算では無視する近似)。
///   その人の `sigma_add` は、同じ試合のどの行でも同じ値である事。
///
/// - `inherit`: `Inherit` を参照。
/// - `periods`: 行ごとの期間の番号。同じ試合の行は同じ期間、同じ期間の行は連続している事。渡した時の戻り値は、
///   その試合の前ではなく、その期間の最初の試合の前の強さになる (期間の中の試合の結果を含まない)。更新の進み方は変わらない。
///   `inherit` で渡す量も、元の、期間の最初の試合の前の mu から作る。受け手の戻り値は、渡した後の値である。
///
/// 戻り値は行ごとの、その試合で更新する前の強さ (並びは `teams` の行のメンバーと同じ)。
/// 設定の tau と `sigma_add` はまだ足されていない値である。
///
/// 入力が上を満たさない時は、何行目が原因かを添えて失敗する。途中の試合で失敗した時、
/// それより前の試合の更新は `players` に残る。
#[allow(clippy::too_many_arguments)]
pub fn rate_series<S: RatingSystem>(
    system: &S,
    games: &[usize],
    teams: &[Vec<usize>],
    ranks: &[f64],
    players: &mut [S::Player],
    min_delta: f64,
    sigma_add: Option<&[Vec<f64>]>,
    beta_add: Option<&[f64]>,
    weights: Option<&[Vec<f64>]>,
    shared_players: bool,
    inherit: Option<&Inherit>,
    periods: Option<&[usize]>,
) -> Result<Vec<Vec<Rating>>, Error> {
    let invalid = |message: String| Err(Error::InvalidInput(message));
    if periods.is_some_and(|p| p.len() != games.len()) {
        return invalid("periods must have one value for each row".to_string());
    }
    if let Some(inherit) = inherit {
        inherit.check(games.len(), teams)?;
    }
    if sigma_add.is_some_and(|s| s.len() != games.len())
        || beta_add.is_some_and(|b| b.len() != games.len())
        || weights.is_some_and(|w| w.len() != games.len())
    {
        return invalid(
            "sigma_add, beta_add and weights must have one value for each row".to_string(),
        );
    }
    if games.len() != teams.len() || games.len() != ranks.len() {
        return invalid(format!(
            "games, teams and ranks must have the same length ({}, {}, {})",
            games.len(),
            teams.len(),
            ranks.len()
        ));
    }
    for (row, team) in teams.iter().enumerate() {
        if team.is_empty() {
            return invalid(format!("row {row}: the team has no player"));
        }
        if let Some(&player) = team.iter().find(|&&p| p >= players.len()) {
            return invalid(format!("row {row}: player {player} has no rating"));
        }
    }
    let mut finished = vec![false; games.iter().max().map_or(0, |&g| g + 1)];
    let mut in_game = vec![usize::MAX; players.len()];
    let mut in_row = vec![usize::MAX; players.len()];
    let mut widening = vec![0.0_f64; players.len()];
    let mut silenced = vec![0.0_f64; players.len()];
    let following = inherit.and_then(|inherit| inherit.follow);
    let mut handed_at: Vec<Option<Vec<(usize, f64)>>> =
        vec![None; following.map_or(0, |_| players.len())];
    let mut followed_in = vec![usize::MAX; following.map_or(0, |_| players.len())];
    let mut period_done = vec![false; periods.map_or(0, |p| p.iter().max().map_or(0, |&m| m + 1))];
    let mut kept_in = vec![usize::MAX; players.len()];
    let mut kept: Vec<Option<Rating>> = vec![None; players.len()];
    let mut last_period = usize::MAX;
    let mut found: Vec<Vec<S::Evidence>> = players.iter().map(|_| Vec::new()).collect();
    let mut before: Vec<Vec<Rating>> = Vec::with_capacity(teams.len());
    let mut start = 0;
    while start < games.len() {
        let game = games[start];
        let end = start + games[start..].iter().take_while(|&&g| g == game).count();
        if finished[game] {
            return invalid(format!(
                "row {start}: rows of game {game} are not consecutive"
            ));
        }
        finished[game] = true;
        for (row, team) in teams.iter().enumerate().take(end).skip(start) {
            for (position, &player) in team.iter().enumerate() {
                let add = sigma_add
                    .and_then(|s| s[row].get(position))
                    .map_or(0.0, |&value| value);
                if in_game[player] != game {
                    in_game[player] = game;
                    in_row[player] = row;
                    widening[player] = add;
                    silenced[player] = 0.0;
                    continue;
                }
                if !shared_players || in_row[player] == row {
                    return invalid(format!(
                        "row {row}: player {player} appears twice in game {game}"
                    ));
                }
                if widening[player] != add {
                    return invalid(format!(
                        "row {row}: player {player} has different sigma_add in game {game}"
                    ));
                }
                in_row[player] = row;
            }
        }
        if let Some(periods) = periods {
            let period = periods[start];
            if periods[start..end].iter().any(|&p| p != period) {
                return invalid(format!(
                    "row {start}: rows of game {game} are in different periods"
                ));
            }
            if period != last_period {
                if period_done[period] {
                    return invalid(format!(
                        "row {start}: rows of period {period} are not consecutive"
                    ));
                }
                period_done[period] = true;
                last_period = period;
            }
            for team in &teams[start..end] {
                for &player in team {
                    if kept_in[player] != period {
                        kept_in[player] = period;
                        kept[player] = Some(system.rating(&players[player]));
                    }
                }
            }
        }
        if let Some(inherit) = inherit {
            for (row, team) in teams.iter().enumerate().take(end).skip(start) {
                if inherit.rows[row] {
                    let given: Vec<(usize, f64)> = team
                        .iter()
                        .map(|&source| {
                            let mu = kept[source]
                                .map_or_else(|| system.rating(&players[source]).mu, |r| r.mu);
                            (source, mu)
                        })
                        .collect();
                    let handed: f64 = inherit
                        .sources()
                        .map(|(position, share)| share * given[position].1)
                        .sum();
                    let receiver = team[inherit.to];
                    if following.is_some() {
                        handed_at[receiver] = Some(given);
                    }
                    players[receiver] = system.shifted(&players[receiver], handed);
                    if periods.is_some() {
                        kept[receiver] = Some(system.rating(&players[receiver]));
                    }
                }
            }
            for team in &teams[start..end] {
                for (position, _) in inherit.sources() {
                    silenced[team[position]] = system.rating(&players[team[position]]).mu;
                }
            }
        }
        let groups: Vec<Vec<S::Player>> = teams[start..end]
            .iter()
            .map(|t| t.iter().map(|&p| players[p].clone()).collect())
            .collect();
        let rows = start..end;
        let scaled: Option<Vec<Vec<f64>>> = inherit.and_then(|inherit| {
            let (start_sigma, floor_sigma) = inherit.by_sigma?;
            Some(
                rows.clone()
                    .zip(&groups)
                    .map(|(row, group)| {
                        let sigma = system.rating(&group[inherit.to]).sigma;
                        let left = (sigma * sigma - floor_sigma * floor_sigma)
                            / (start_sigma * start_sigma - floor_sigma * floor_sigma);
                        (0..group.len())
                            .map(|position| {
                                let given = weights.map_or(1.0, |w| w[row][position]);
                                if inherit.from[position] == 0.0 {
                                    given
                                } else {
                                    given * left.clamp(0.0, 1.0)
                                }
                            })
                            .collect()
                    })
                    .collect(),
            )
        });
        if let (Some(inherit), Some(follow)) = (inherit, following) {
            for (index, (row, team)) in rows.clone().zip(&teams[start..end]).enumerate() {
                let receiver = team[inherit.to];
                let Some(given) = &handed_at[receiver] else {
                    continue;
                };
                if followed_in[receiver] == game {
                    return invalid(format!(
                        "row {row}: the receiver appears twice in game {game} (inherit follow)"
                    ));
                }
                let moved: f64 = inherit
                    .sources()
                    .filter(|&(position, _)| given[position].0 == team[position])
                    .map(|(position, _)| {
                        let used = scaled.as_ref().map_or_else(
                            || weights.map_or(1.0, |w| w[row][position]),
                            |s| s[index][position],
                        );
                        follow[position]
                            * used
                            * (system.rating(&players[team[position]]).mu - given[position].1)
                    })
                    .sum();
                followed_in[receiver] = game;
                silenced[receiver] = -moved;
            }
        }
        let playing: Option<Vec<Vec<S::Player>>> = inherit.map(|_| {
            teams[start..end]
                .iter()
                .map(|t| {
                    t.iter()
                        .map(|&p| system.shifted(&players[p], -silenced[p]))
                        .collect()
                })
                .collect()
        });
        let game_evidence = system.game(
            playing.as_deref().unwrap_or(&groups),
            Some(&ranks[rows.clone()]),
            scaled
                .as_deref()
                .or_else(|| weights.map(|w| &w[rows.clone()])),
            min_delta,
            sigma_add.map(|s| &s[rows.clone()]),
            beta_add.map(|b| &b[rows.clone()]),
        );
        let game_evidence = game_evidence.map_err(|error| match error {
            Error::InvalidInput(message) => {
                Error::InvalidInput(format!("row {start} (game {game}): {message}"))
            }
            Error::FloatingPoint | Error::FloatingPointAt { .. } => {
                Error::FloatingPointAt { row: start }
            }
        })?;
        for (team, group) in teams[start..end].iter().zip(game_evidence) {
            for (&player, one) in team.iter().zip(group) {
                found[player].push(one);
            }
        }
        for team in &teams[start..end] {
            for &player in team {
                if !found[player].is_empty() {
                    players[player] = if silenced[player] == 0.0 {
                        system.updated(&players[player], widening[player], &found[player])
                    } else {
                        let apart = system.shifted(&players[player], -silenced[player]);
                        let updated = system.updated(&apart, widening[player], &found[player]);
                        system.shifted(&updated, silenced[player])
                    };
                    found[player].clear();
                }
            }
        }
        before.extend(groups.iter().zip(&teams[start..end]).map(|(group, team)| {
            group
                .iter()
                .zip(team)
                .map(|(player, &number)| kept[number].unwrap_or_else(|| system.rating(player)))
                .collect()
        }));
        start = end;
    }
    Ok(before)
}
