//! 時系列の試合をまとめて更新する。

use crate::rate::{Error, Rating, RatingSystem};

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
) -> Result<Vec<Vec<Rating>>, Error> {
    let invalid = |message: String| Err(Error::InvalidInput(message));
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
        let groups: Vec<Vec<S::Player>> = teams[start..end]
            .iter()
            .map(|t| t.iter().map(|&p| players[p].clone()).collect())
            .collect();
        let rows = start..end;
        let game_evidence = system.game(
            &groups,
            Some(&ranks[rows.clone()]),
            weights.map(|w| &w[rows.clone()]),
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
                    players[player] =
                        system.updated(&players[player], widening[player], &found[player]);
                    found[player].clear();
                }
            }
        }
        before.extend(
            groups
                .iter()
                .map(|group| group.iter().map(|player| system.rating(player)).collect()),
        );
        start = end;
    }
    Ok(before)
}
