//! TrueSkill と Elo-MMR の Rust 実装と、その Python 拡張モジュール `trueskill_rs`。

pub mod elo_mmr;
pub mod gaussian;
pub mod rate;
pub mod series;

use pyo3::exceptions::{PyFloatingPointError, PyUserWarning, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::rate::{Error, Rating, RatingSystem};

impl From<Error> for PyErr {
    fn from(error: Error) -> PyErr {
        match error {
            Error::InvalidInput(_) => PyValueError::new_err(error.to_string()),
            Error::FloatingPoint | Error::FloatingPointAt { .. } => {
                PyFloatingPointError::new_err(error.to_string())
            }
        }
    }
}

/// TrueSkill の設定。強さは (mu, sigma) のタプルで受け渡す。
#[pyclass(name = "TrueSkill", frozen, get_all)]
struct PyTrueSkill {
    mu: f64,
    sigma: f64,
    beta: f64,
    tau: f64,
    draw_probability: f64,
}

impl PyTrueSkill {
    fn env(&self) -> rate::TrueSkill {
        rate::TrueSkill {
            mu: self.mu,
            sigma: self.sigma,
            beta: self.beta,
            tau: self.tau,
            draw_probability: self.draw_probability,
        }
    }
}

/// Python の値に、初めて出た順の番号 (0 始まり) を振る。
struct Numbering<'py> {
    numbers: Bound<'py, PyDict>,
}

impl<'py> Numbering<'py> {
    fn new(py: Python<'py>) -> Self {
        Numbering {
            numbers: PyDict::new(py),
        }
    }

    fn of(&self, value: &Bound<'py, PyAny>) -> PyResult<usize> {
        if let Some(n) = self.numbers.get_item(value)? {
            return n.extract();
        }
        let n = self.numbers.len();
        self.numbers.set_item(value, n)?;
        Ok(n)
    }
}

/// 行ごとの、メンバーごとの数値。1 人だけの行は数値 1 つでもよい。
fn per_member(rows: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    rows.try_iter()?
        .map(|row| {
            let row = row?;
            match row.extract::<f64>() {
                Ok(value) => Ok(vec![value]),
                Err(_) => row.try_iter()?.map(|value| value?.extract()).collect(),
            }
        })
        .collect()
}

#[pymethods]
impl PyTrueSkill {
    #[new]
    #[pyo3(signature = (mu=rate::MU, sigma=rate::SIGMA, beta=rate::BETA, tau=rate::TAU, draw_probability=rate::DRAW_PROBABILITY))]
    fn new(mu: f64, sigma: f64, beta: f64, tau: f64, draw_probability: f64) -> Self {
        PyTrueSkill {
            mu,
            sigma,
            beta,
            tau,
            draw_probability,
        }
    }

    /// rate(rating_groups, ranks=None, weights=None, min_delta=0.0001)
    ///
    /// 順位から強さを更新する。rating_groups はチームごとの (mu, sigma) のリスト。
    /// ranks はチームごとの順位 (小さいほど上位、同じ値は引き分け、省略時は並び順)。
    /// weights は rating_groups と同じ形の参加の度合い (省略時は全員 1)。
    /// 戻り値は rating_groups と同じ並びの (mu, sigma)。
    #[pyo3(signature = (rating_groups, ranks=None, weights=None, min_delta=rate::MIN_DELTA))]
    fn rate(
        &self,
        py: Python<'_>,
        rating_groups: Vec<Vec<(f64, f64)>>,
        ranks: Option<Vec<f64>>,
        weights: Option<Vec<Vec<f64>>>,
        min_delta: f64,
    ) -> PyResult<Vec<Vec<(f64, f64)>>> {
        rate_with(py, &self.env(), rating_groups, ranks, weights, min_delta)
    }

    /// rate_series(match_ids, teams, ranks, ratings=None, min_delta=0.0001, return_before=False,
    ///             sigma_add=None, beta_add=None, weights=None, shared_players=False)
    ///
    /// 時系列に並んだ試合を先頭から順に更新し、{player_id: (mu, sigma)} を返す。
    /// 1 行は「ある試合に出た 1 チーム」で、match_ids・teams・ranks は同じ長さの列 (list, numpy, polars など)。
    /// 同じ試合の行は連続している事。試合は並んでいる順に処理する。
    /// teams の 1 行は、そのチームの player_id のリスト。hash できる値 (文字列・整数・タプルなど) を
    /// そのまま置いた行は、その 1 人だけのチームとして扱う。
    /// ranks はその試合での順位 (小さいほど上位、同じ値は引き分け)。
    /// ratings は開始時点の {player_id: (mu, sigma)}。無い player_id は設定の (mu, sigma) から始める。
    /// 戻り値に入るのは teams に出てきた player_id だけで、順番は初めて出た順。
    /// return_before=True の時は (上の dict, before) を返す。before は行ごとの、その試合で更新する前の
    /// (mu, sigma) のリストで、並びは teams の行のメンバーと同じ (1 人だけの行も長さ 1 のリスト)。
    /// before の値に設定の tau と sigma_add は足されていない。
    /// sigma_add と beta_add は、その行の試合だけの調整 (標準偏差、0 以上)。どちらも行ごとの列で、省略時は 0。
    /// - sigma_add: 更新の前に、メンバーの強さの sigma に足す量 (分散の和)。teams の行と同じ形で、
    ///   1 人だけの行は数値 1 つでもよい。広がった分は更新後の sigma に残る。
    /// - beta_add: その試合でのチームの出来のぶれに足す量 (分散の和)。行ごとに数値 1 つ。強さの sigma は
    ///   広げず、結果がそのチームと相手の両方に効く度合いを下げる。
    /// weights は、その行の試合でのメンバーの参加の度合い (rate の weights と同じ)。teams の行と同じ形で、
    /// 1 人だけの行は数値 1 つでもよい。省略時は全員 1。チームの出来はメンバーの出来に度合いを掛けた和になり、
    /// 度合いの小さいメンバーほど更新が小さい。min_delta 未満の値は min_delta に上げる。
    /// shared_players=True の時は、同じ player_id が 1 試合の複数のチームに出てよい (同じチームに 2 回は不可)。
    /// その player は、出ているチームごとに「そのチームにだけ出ている」として試合を計算し、チームごとの結果から
    /// 得た情報を全て掛け合わせて 1 回で更新する (同じ player を通じたチームどうしの出来の相関は、その試合の
    /// 計算では無視する近似)。その player の sigma_add は、同じ試合のどの行でも同じ値である事。
    /// 実際に複数のチームに出ている player がいた時は UserWarning を出す。
    /// 既定 (False) では、同じ player_id が 1 試合に 2 回出るとエラーにする。
    /// inherit は、チームの一部のメンバー (元) の強さを、別のメンバー (受け手) の始めの強さへ渡す指定 (dict)。
    /// 元は「受け手がどれだけ強く始まるか」を表す値 (親・所属など) として扱う。
    /// - "to": 受け手の、チームの中の位置。
    /// - "from": 位置ごとの、渡す割合 (0 の位置は元ではない)。teams の全ての行がこの長さである事。
    /// - "rows": 行ごとの bool。True の行では、試合の前に、受け手の mu に Σ from × 元の mu を足す。
    /// - "by_sigma": 省略可。(始めの sigma, 底の sigma)。元の参加の度合い (weights) に
    ///   (受け手の今の sigma² − 底²) ÷ (始め² − 底²) を 0〜1 に収めて掛ける (sigma は tau・sigma_add を足す前)。
    /// - "follow": 省略可。位置ごとの率 (from が 0 の位置は 0)。0 でない元は、受け手に渡した後に動いたぶん
    ///   率 × 元の参加の度合い (by_sigma を掛けた後) × (元の今の mu − 受け手に渡した時の元の mu) を、チームの強さの平均に足す。
    ///   受け手がこの呼び出しの中で渡されていない行と、その位置の元が渡した時と別のメンバーの行では 0。受け手は同じ試合に 2 回出てこない事。
    /// 元の mu は、どの行でもチームの強さの平均に足さない (受け手に渡し済みのため)。sigma はチームの分散に入り、
    /// 結果からの更新は参加の度合いに応じて受ける。before に入る元の (mu, sigma) は、元そのものの値。
    /// periods は、行ごとの期間 (hash できる値。節・日など)。同じ試合の行は同じ期間、同じ期間の行は連続している事。
    /// 渡した時の before は、その試合の前ではなく、その期間の最初の試合の前の (mu, sigma) になる
    /// (同じ期間の中の試合の結果を含まない)。更新の進み方と、最後の強さは変わらない。
    /// inherit で渡す量も、元の、期間の最初の試合の前の mu から作る。受け手の before は、渡した後の値。
    #[pyo3(signature = (match_ids, teams, ranks, ratings=None, min_delta=rate::MIN_DELTA, return_before=false, sigma_add=None, beta_add=None, weights=None, shared_players=false, inherit=None, periods=None))]
    #[allow(clippy::too_many_arguments)]
    fn rate_series<'py>(
        &self,
        py: Python<'py>,
        match_ids: &Bound<'py, PyAny>,
        teams: &Bound<'py, PyAny>,
        ranks: &Bound<'py, PyAny>,
        ratings: Option<&Bound<'py, PyDict>>,
        min_delta: f64,
        return_before: bool,
        sigma_add: Option<&Bound<'py, PyAny>>,
        beta_add: Option<&Bound<'py, PyAny>>,
        weights: Option<&Bound<'py, PyAny>>,
        shared_players: bool,
        inherit: Option<&Bound<'py, PyDict>>,
        periods: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        rate_series_with(
            py,
            &self.env(),
            (self.mu, self.sigma),
            match_ids,
            teams,
            ranks,
            ratings,
            min_delta,
            return_before,
            sigma_add,
            beta_add,
            weights,
            shared_players,
            inherit,
            periods,
            |_, _| Ok(()),
        )
    }
}

/// `rate` の本体。`env` はどの仕組みで更新するか。
fn rate_with<S: RatingSystem + Sync>(
    py: Python<'_>,
    env: &S,
    rating_groups: Vec<Vec<(f64, f64)>>,
    ranks: Option<Vec<f64>>,
    weights: Option<Vec<Vec<f64>>>,
    min_delta: f64,
) -> PyResult<Vec<Vec<(f64, f64)>>> {
    let groups: Vec<Vec<Rating>> = rating_groups
        .iter()
        .map(|g| g.iter().map(|&(mu, sigma)| Rating { mu, sigma }).collect())
        .collect();
    let rated = py.detach(|| env.rate(&groups, ranks.as_deref(), weights.as_deref(), min_delta))?;
    Ok(rated
        .into_iter()
        .map(|g| g.into_iter().map(|r| (r.mu, r.sigma)).collect())
        .collect())
}

/// `rate_series` の本体。`env` はどの仕組みで更新するか、`start` は `ratings` に無い player の (mu, sigma)。
/// `prepare` は、更新を始める前に (行ごとのメンバーの番号, 番号ごとの player) を受けて player を整える。
/// `rate_series` の inherit (dict) の中身。
struct Inheriting {
    to: usize,
    from: Vec<f64>,
    rows: Vec<bool>,
    by_sigma: Option<(f64, f64)>,
    follow: Option<Vec<f64>>,
}

impl Inheriting {
    const KEYS: [&'static str; 5] = ["to", "from", "rows", "by_sigma", "follow"];

    fn extract(given: &Bound<'_, PyDict>) -> PyResult<Self> {
        for key in given.keys() {
            let key: String = key.extract()?;
            if !Self::KEYS.contains(&key.as_str()) {
                return Err(PyValueError::new_err(format!(
                    "inherit: unknown key {key:?} (keys: {:?})",
                    Self::KEYS
                )));
            }
        }
        let required = |key: &str| {
            given
                .get_item(key)?
                .ok_or_else(|| PyValueError::new_err(format!("inherit: {key:?} is required")))
        };
        Ok(Inheriting {
            to: required("to")?.extract()?,
            from: required("from")?.extract()?,
            rows: required("rows")?
                .try_iter()?
                .map(|value| value?.extract())
                .collect::<PyResult<_>>()?,
            by_sigma: match given.get_item("by_sigma")? {
                Some(value) if !value.is_none() => Some(value.extract()?),
                _ => None,
            },
            follow: match given.get_item("follow")? {
                Some(value) if !value.is_none() => Some(value.extract()?),
                _ => None,
            },
        })
    }

    fn borrowed(&self) -> series::Inherit<'_> {
        series::Inherit {
            to: self.to,
            from: &self.from,
            rows: &self.rows,
            by_sigma: self.by_sigma,
            follow: self.follow.as_deref(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rate_series_with<'py, S: RatingSystem + Sync>(
    py: Python<'py>,
    env: &S,
    start: (f64, f64),
    match_ids: &Bound<'py, PyAny>,
    teams: &Bound<'py, PyAny>,
    ranks: &Bound<'py, PyAny>,
    ratings: Option<&Bound<'py, PyDict>>,
    min_delta: f64,
    return_before: bool,
    sigma_add: Option<&Bound<'py, PyAny>>,
    beta_add: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    shared_players: bool,
    inherit: Option<&Bound<'py, PyDict>>,
    periods: Option<&Bound<'py, PyAny>>,
    prepare: impl FnOnce(&[Vec<usize>], &mut [S::Player]) -> PyResult<()>,
) -> PyResult<Bound<'py, PyAny>> {
    let game_numbers = Numbering::new(py);
    let games: Vec<usize> = match_ids
        .try_iter()?
        .map(|m| game_numbers.of(&m?))
        .collect::<PyResult<_>>()?;
    let players = Numbering::new(py);
    let mut members: Vec<Vec<usize>> = Vec::new();
    for team in teams.try_iter()? {
        let team = team?;
        members.push(if team.hash().is_ok() {
            vec![players.of(&team)?]
        } else {
            team.try_iter()?
                .map(|player| players.of(&player?))
                .collect::<PyResult<_>>()?
        });
    }
    let ranks: Vec<f64> = ranks
        .try_iter()?
        .map(|r| r?.extract())
        .collect::<PyResult<_>>()?;
    let mut current = vec![
        env.player(Rating {
            mu: start.0,
            sigma: start.1
        });
        players.numbers.len()
    ];
    if let Some(ratings) = ratings {
        for (id, n) in players.numbers.iter() {
            if let Some(given) = ratings.get_item(&id)? {
                let (mu, sigma): (f64, f64) = given.extract()?;
                current[n.extract::<usize>()?] = env.player(Rating { mu, sigma });
            }
        }
    }
    prepare(&members, &mut current)?;
    let sigma_add = sigma_add.map(per_member).transpose()?;
    let weights = weights.map(per_member).transpose()?;
    let beta_add: Option<Vec<f64>> = beta_add
        .map(|rows| {
            rows.try_iter()?
                .map(|value| value?.extract())
                .collect::<PyResult<_>>()
        })
        .transpose()?;
    if shared_players && has_shared_player(&games, &members, players.numbers.len()) {
        PyErr::warn(
            py,
            &py.get_type::<PyUserWarning>(),
            c"rate_series: a player is in more than one team of the same game; the results of the teams are merged (shared_players=True)",
            1,
        )?;
    }
    let inherit = inherit.map(Inheriting::extract).transpose()?;
    let period_numbers = Numbering::new(py);
    let periods: Option<Vec<usize>> = periods
        .map(|rows| {
            rows.try_iter()?
                .map(|period| period_numbers.of(&period?))
                .collect::<PyResult<_>>()
        })
        .transpose()?;
    let before = py.detach(|| {
        series::rate_series(
            env,
            &games,
            &members,
            &ranks,
            &mut current,
            min_delta,
            sigma_add.as_deref(),
            beta_add.as_deref(),
            weights.as_deref(),
            shared_players,
            inherit.as_ref().map(Inheriting::borrowed).as_ref(),
            periods.as_deref(),
        )
    })?;
    let result = PyDict::new(py);
    for (id, n) in players.numbers.iter() {
        let rating = env.rating(&current[n.extract::<usize>()?]);
        result.set_item(id, (rating.mu, rating.sigma))?;
    }
    if !return_before {
        return Ok(result.into_any());
    }
    let before: Vec<Vec<(f64, f64)>> = before
        .into_iter()
        .map(|team| team.into_iter().map(|r| (r.mu, r.sigma)).collect())
        .collect();
    Ok((result, before).into_pyobject(py)?.into_any())
}

/// Elo-MMR をチームに広げた設定。強さは (mu, sigma) のタプルで受け渡す。
///
/// 出来のぶれをロジスティック分布で置くので、強さから見て極端に外れた結果ほど、強さを動かす量が頭打ちになる。
/// プレイヤーは 1 回の `rate_series` の中で過去の出来を覚えていて、強さは毎回、覚えている出来の全てから解き直す。
/// `ratings` で渡した (mu, sigma) は、覚えている出来が無い所から始める。引き分けの幅は無く、同じ順位だけが引き分け。
/// - transfer_speed: sigma を広げる時 (tau・sigma_add) に、覚えている出来を正規分布の側へまとめる速さ (論文の ρ)。0 以上。
///   0 ならまとめずに重みだけ減らし、inf なら sigma を広げるたびに全てまとめる (出来を覚えない)。
/// - max_history: 覚えておく出来の数。超えたら古い順に正規分布の側へまとめる。None は上限なし。
/// - max_history_by_member: チームの中の位置ごとの max_history (None は上限なし)。渡した時は `rate_series` の
///   teams の全ての行がこの長さである事。player は、出ている位置の数だけ覚える (max_history は使わない)。
///   同じ player が、数の違う位置に出ていればエラーにする。`rate` には効かない (1 回の勝負では覚えた出来を使わない)。
/// - solver: 方程式の解き方。"bisection" (範囲を半分ずつに絞る) か "newton" (ニュートン法。速い)。
///   どちらも同じ幅 (1e-11) まで詰めるので、答えはその幅の中で一致する。
#[pyclass(name = "EloMMR", frozen, get_all)]
struct PyEloMmr {
    mu: f64,
    sigma: f64,
    beta: f64,
    tau: f64,
    transfer_speed: f64,
    max_history: Option<usize>,
    max_history_by_member: Option<Vec<Option<usize>>>,
    solver: String,
}

const SOLVERS: [(&str, elo_mmr::Solver); 2] = [
    ("bisection", elo_mmr::Solver::Bisection),
    ("newton", elo_mmr::Solver::Newton),
];

impl PyEloMmr {
    fn env(&self) -> elo_mmr::EloMmr {
        elo_mmr::EloMmr {
            mu: self.mu,
            sigma: self.sigma,
            beta: self.beta,
            tau: self.tau,
            transfer_speed: self.transfer_speed,
            max_history: self.max_history,
            solver: SOLVERS
                .iter()
                .find(|(name, _)| *name == self.solver)
                .expect("solver is checked in new")
                .1,
        }
    }

    /// `max_history_by_member` を player に配る。`members` は行ごとのメンバーの番号。
    fn limit_history(
        &self,
        members: &[Vec<usize>],
        players: &mut [elo_mmr::Player],
    ) -> PyResult<()> {
        let Some(limits) = &self.max_history_by_member else {
            return Ok(());
        };
        let mut position_of = vec![usize::MAX; players.len()];
        for (row, team) in members.iter().enumerate() {
            if team.len() != limits.len() {
                return Err(PyValueError::new_err(format!(
                    "row {row}: the team has {} members but max_history_by_member has {}",
                    team.len(),
                    limits.len()
                )));
            }
            for (position, &player) in team.iter().enumerate() {
                let first = position_of[player];
                if first != usize::MAX && limits[first] != limits[position] {
                    return Err(PyValueError::new_err(format!(
                        "row {row}: a player is at positions {first} and {position}, which differ in max_history_by_member"
                    )));
                }
                if first == usize::MAX {
                    position_of[player] = position;
                    players[player] = players[player].clone().remembering(limits[position]);
                }
            }
        }
        Ok(())
    }
}

#[pymethods]
impl PyEloMmr {
    #[new]
    #[pyo3(signature = (mu=rate::MU, sigma=rate::SIGMA, beta=rate::BETA, tau=rate::TAU, transfer_speed=1.0, max_history=None, max_history_by_member=None, solver="bisection".to_string()))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        mu: f64,
        sigma: f64,
        beta: f64,
        tau: f64,
        transfer_speed: f64,
        max_history: Option<usize>,
        max_history_by_member: Option<Vec<Option<usize>>>,
        solver: String,
    ) -> PyResult<Self> {
        if transfer_speed.is_nan() || transfer_speed < 0.0 {
            return Err(PyValueError::new_err("transfer_speed must not be negative"));
        }
        if !SOLVERS.iter().any(|(name, _)| *name == solver) {
            return Err(PyValueError::new_err(format!(
                "solver must be one of {:?}",
                SOLVERS.map(|(name, _)| name)
            )));
        }
        Ok(PyEloMmr {
            mu,
            sigma,
            beta,
            tau,
            transfer_speed,
            max_history,
            max_history_by_member,
            solver,
        })
    }

    /// rate(rating_groups, ranks=None, weights=None, min_delta=0.0001)
    ///
    /// `TrueSkill.rate` と同じ引数・同じ戻り値。min_delta は weights の下限にだけ使う。
    #[pyo3(signature = (rating_groups, ranks=None, weights=None, min_delta=rate::MIN_DELTA))]
    fn rate(
        &self,
        py: Python<'_>,
        rating_groups: Vec<Vec<(f64, f64)>>,
        ranks: Option<Vec<f64>>,
        weights: Option<Vec<Vec<f64>>>,
        min_delta: f64,
    ) -> PyResult<Vec<Vec<(f64, f64)>>> {
        rate_with(py, &self.env(), rating_groups, ranks, weights, min_delta)
    }

    /// rate_series(match_ids, teams, ranks, ratings=None, min_delta=0.0001, return_before=False,
    ///             sigma_add=None, beta_add=None, weights=None, shared_players=False)
    ///
    /// `TrueSkill.rate_series` と同じ引数・同じ戻り値。
    #[pyo3(signature = (match_ids, teams, ranks, ratings=None, min_delta=rate::MIN_DELTA, return_before=false, sigma_add=None, beta_add=None, weights=None, shared_players=false, inherit=None, periods=None))]
    #[allow(clippy::too_many_arguments)]
    fn rate_series<'py>(
        &self,
        py: Python<'py>,
        match_ids: &Bound<'py, PyAny>,
        teams: &Bound<'py, PyAny>,
        ranks: &Bound<'py, PyAny>,
        ratings: Option<&Bound<'py, PyDict>>,
        min_delta: f64,
        return_before: bool,
        sigma_add: Option<&Bound<'py, PyAny>>,
        beta_add: Option<&Bound<'py, PyAny>>,
        weights: Option<&Bound<'py, PyAny>>,
        shared_players: bool,
        inherit: Option<&Bound<'py, PyDict>>,
        periods: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        rate_series_with(
            py,
            &self.env(),
            (self.mu, self.sigma),
            match_ids,
            teams,
            ranks,
            ratings,
            min_delta,
            return_before,
            sigma_add,
            beta_add,
            weights,
            shared_players,
            inherit,
            periods,
            |members, players| self.limit_history(members, players),
        )
    }
}

/// 同じ試合の 2 つ以上の行に出ている人がいるか。`games`・`teams` は `rate_series` の引数、`players` は人の数。
fn has_shared_player(games: &[usize], teams: &[Vec<usize>], players: usize) -> bool {
    let mut seen: Vec<Option<(usize, usize)>> = vec![None; players];
    for (row, (&game, team)) in games.iter().zip(teams).enumerate() {
        for &player in team {
            if seen[player].is_some_and(|(g, r)| g == game && r != row) {
                return true;
            }
            seen[player] = Some((game, row));
        }
    }
    false
}

#[pymodule]
fn trueskill_rs(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTrueSkill>()?;
    module.add_class::<PyEloMmr>()
}
