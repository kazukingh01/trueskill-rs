//! TrueSkill の更新。因子グラフ上のメッセージ伝播で、順位から各プレイヤーの (μ, σ) を更新する。
//!
//! 処理の順序と式は Python の `trueskill` パッケージ (0.4.5) の `TrueSkill.rate` に合わせてある。

use statrs::distribution::{ContinuousCDF, Normal};

use crate::gaussian::Gaussian;

pub const MU: f64 = 25.0;
pub const SIGMA: f64 = MU / 3.0;
pub const BETA: f64 = SIGMA / 2.0;
pub const TAU: f64 = SIGMA / 100.0;
pub const DRAW_PROBABILITY: f64 = 0.10;
pub const MIN_DELTA: f64 = 0.0001;
const MAX_SWEEPS: usize = 10;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rating {
    pub mu: f64,
    pub sigma: f64,
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum Error {
    #[error("{0}")]
    InvalidInput(String),
    /// 上位のチームが下位より極端に弱いなど、倍精度では補正量を計算できない。
    #[error("cannot calculate correctly: the result is far beyond what the ratings expect")]
    FloatingPoint,
    /// `rate_series` の途中の試合で `FloatingPoint` になった。`row` はその試合の最初の行。
    #[error(
        "row {row}: cannot calculate correctly: the result is far beyond what the ratings expect"
    )]
    FloatingPointAt { row: usize },
}

pub(crate) fn invalid<T>(message: impl Into<String>) -> Result<T, Error> {
    Err(Error::InvalidInput(message.into()))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrueSkill {
    pub mu: f64,
    pub sigma: f64,
    /// 1 回の勝負での出来のぶれ (標準偏差)。
    pub beta: f64,
    /// 1 回の更新ごとに σ へ足す、強さの変化の余地 (標準偏差)。
    pub tau: f64,
    pub draw_probability: f64,
}

impl Default for TrueSkill {
    fn default() -> Self {
        TrueSkill {
            mu: MU,
            sigma: SIGMA,
            beta: BETA,
            tau: TAU,
            draw_probability: DRAW_PROBABILITY,
        }
    }
}

/// 標準正規分布の累積分布関数。裾でも相対精度を保つために erfc で計算する
/// (statrs の cdf は相対誤差が 1e-10 ほどあり、Python の trueskill と 1e-9 で合わなかった)。
fn cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x / std::f64::consts::SQRT_2)
}

fn pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

fn ppf(p: f64) -> f64 {
    Normal::standard().inverse_cdf(p)
}

fn v_win(diff: f64, draw_margin: f64) -> f64 {
    let x = diff - draw_margin;
    let denom = cdf(x);
    if denom == 0.0 { -x } else { pdf(x) / denom }
}

fn w_win(diff: f64, draw_margin: f64) -> Result<f64, Error> {
    let x = diff - draw_margin;
    let v = v_win(diff, draw_margin);
    let w = v * (v + x);
    if 0.0 < w && w < 1.0 {
        Ok(w)
    } else {
        Err(Error::FloatingPoint)
    }
}

fn v_draw(diff: f64, draw_margin: f64) -> f64 {
    let abs_diff = diff.abs();
    let (a, b) = (draw_margin - abs_diff, -draw_margin - abs_diff);
    let denom = cdf(a) - cdf(b);
    let numer = pdf(b) - pdf(a);
    let v = if denom == 0.0 { a } else { numer / denom };
    if diff < 0.0 { -v } else { v }
}

fn w_draw(diff: f64, draw_margin: f64) -> Result<f64, Error> {
    let abs_diff = diff.abs();
    let (a, b) = (draw_margin - abs_diff, -draw_margin - abs_diff);
    let denom = cdf(a) - cdf(b);
    if denom == 0.0 {
        return Err(Error::FloatingPoint);
    }
    let v = v_draw(abs_diff, draw_margin);
    Ok(v * v + (a * pdf(a) - b * pdf(b)) / denom)
}

/// 変数の値を置き換え、変化の大きさを返す。
fn set(variable: &mut Gaussian, value: Gaussian) -> f64 {
    let pi_delta = (variable.pi - value.pi).abs();
    let delta = if pi_delta == f64::INFINITY {
        0.0
    } else {
        (variable.tau - value.tau).abs().max(pi_delta.sqrt())
    };
    *variable = value;
    delta
}

/// 因子から変数へのメッセージを `message` に差し替え、変数の値をそれに合わせる。
fn update_message(variable: &mut Gaussian, slot: &mut Gaussian, message: Gaussian) -> f64 {
    let old = std::mem::replace(slot, message);
    set(variable, *variable / old * message)
}

/// 変数の値を `value` にし、その値になるように因子からのメッセージを決め直す。
fn update_value(variable: &mut Gaussian, slot: &mut Gaussian, value: Gaussian) -> f64 {
    *slot = value * *slot / *variable;
    set(variable, value)
}

/// 和の因子が送るメッセージ。`terms` は (変数の値, その変数がこの因子から受けているメッセージ, 係数)。
fn sum_message(terms: impl Iterator<Item = (Gaussian, Gaussian, f64)>) -> Gaussian {
    let mut pi_inv = 0.0_f64;
    let mut mu = 0.0_f64;
    for (value, message, coeff) in terms {
        let div = value / message;
        mu += coeff * div.mu();
        if pi_inv == f64::INFINITY {
            continue;
        }
        if div.pi == 0.0 {
            pi_inv = f64::INFINITY;
        } else {
            pi_inv += coeff * coeff / div.pi;
        }
    }
    let pi = 1.0 / pi_inv;
    Gaussian { pi, tau: pi * mu }
}

/// 出来の因子 (強さ → 出来、または出来 → 強さ) が送るメッセージ。
fn likelihood_message(source: Gaussian, slot: Gaussian, variance: f64) -> Gaussian {
    let message = source / slot;
    let a = 1.0 / (1.0 + variance * message.pi);
    Gaussian {
        pi: a * message.pi,
        tau: a * message.tau,
    }
}

struct Graph {
    rating: Vec<Gaussian>,
    perf: Vec<Gaussian>,
    team: Vec<Gaussian>,
    diff: Vec<Gaussian>,
    prior_to_rating: Vec<Gaussian>,
    likelihood_to_rating: Vec<Gaussian>,
    likelihood_to_perf: Vec<Gaussian>,
    team_sum_to_perf: Vec<Gaussian>,
    team_sum_to_team: Vec<Gaussian>,
    /// 差の因子 d から、左 (上位) のチーム d へ。
    diff_sum_to_left: Vec<Gaussian>,
    /// 差の因子 d から、右 (下位) のチーム d + 1 へ。
    diff_sum_to_right: Vec<Gaussian>,
    diff_sum_to_diff: Vec<Gaussian>,
    truncate_to_diff: Vec<Gaussian>,
}

impl Graph {
    fn new(players: usize, teams: usize) -> Self {
        let flat = |n| vec![Gaussian::FLAT; n];
        Graph {
            rating: flat(players),
            perf: flat(players),
            team: flat(teams),
            diff: flat(teams - 1),
            prior_to_rating: flat(players),
            likelihood_to_rating: flat(players),
            likelihood_to_perf: flat(players),
            team_sum_to_perf: flat(players),
            team_sum_to_team: flat(teams),
            diff_sum_to_left: flat(teams - 1),
            diff_sum_to_right: flat(teams - 1),
            diff_sum_to_diff: flat(teams - 1),
            truncate_to_diff: flat(teams - 1),
        }
    }

    fn diff_down(&mut self, d: usize) {
        let message = sum_message(
            [
                (self.team[d], self.diff_sum_to_left[d], 1.0),
                (self.team[d + 1], self.diff_sum_to_right[d], -1.0),
            ]
            .into_iter(),
        );
        update_message(&mut self.diff[d], &mut self.diff_sum_to_diff[d], message);
    }

    fn diff_up_left(&mut self, d: usize) {
        let message = sum_message(
            [
                (self.diff[d], self.diff_sum_to_diff[d], 1.0),
                (self.team[d + 1], self.diff_sum_to_right[d], 1.0),
            ]
            .into_iter(),
        );
        update_message(&mut self.team[d], &mut self.diff_sum_to_left[d], message);
    }

    fn diff_up_right(&mut self, d: usize) {
        let message = sum_message(
            [
                (self.team[d], self.diff_sum_to_left[d], 1.0),
                (self.diff[d], self.diff_sum_to_diff[d], -1.0),
            ]
            .into_iter(),
        );
        update_message(
            &mut self.team[d + 1],
            &mut self.diff_sum_to_right[d],
            message,
        );
    }

    fn truncate_up(&mut self, d: usize, draw: bool, draw_margin: f64) -> Result<f64, Error> {
        let div = self.diff[d] / self.truncate_to_diff[d];
        let sqrt_pi = div.pi.sqrt();
        let (diff, margin) = (div.tau / sqrt_pi, draw_margin * sqrt_pi);
        let (v, w) = if draw {
            (v_draw(diff, margin), w_draw(diff, margin)?)
        } else {
            (v_win(diff, margin), w_win(diff, margin)?)
        };
        let denom = 1.0 - w;
        let value = Gaussian {
            pi: div.pi / denom,
            tau: (div.tau + sqrt_pi * v) / denom,
        };
        Ok(update_value(
            &mut self.diff[d],
            &mut self.truncate_to_diff[d],
            value,
        ))
    }
}

/// 順位から強さを更新する仕組み。`TrueSkill` と `EloMmr` が同じ形で呼べる。
///
/// 1 回の勝負は `game` で「メンバーごとの、その勝負から分かった事」にし、`updated` でプレイヤーに反映する。
/// 2 つに分けてあるのは、同じプレイヤーが 1 つの勝負の複数のチームに出る時に、チームごとの分かった事をまとめて
/// 1 回で反映するため (`series::rate_series` の shared_players)。
pub trait RatingSystem {
    /// プレイヤー 1 人ぶんの、更新をまたいで持つ値。
    type Player: Clone + Send;
    /// 1 回の勝負で、あるチームのメンバーについて分かった事。
    type Evidence;

    /// 強さ (μ, σ) から始めるプレイヤー。
    fn player(&self, rating: Rating) -> Self::Player;

    /// プレイヤーの今の強さ。設定の tau は足されていない。
    fn rating(&self, player: &Self::Player) -> Rating;

    /// 強さの分布の全体を `by` だけずらしたプレイヤー (sigma は変わらない)。
    fn shifted(&self, player: &Self::Player, by: f64) -> Self::Player;

    /// 1 回の勝負。戻り値は `groups` と同じ並び・同じ形。引数の意味は `rate_adjusted` と同じ。
    fn game(
        &self,
        groups: &[Vec<Self::Player>],
        ranks: Option<&[f64]>,
        weights: Option<&[Vec<f64>]>,
        min_delta: f64,
        sigma_add: Option<&[Vec<f64>]>,
        beta_add: Option<&[f64]>,
    ) -> Result<Vec<Vec<Self::Evidence>>, Error>;

    /// `game` で分かった事を反映したプレイヤー。`evidence` はそのプレイヤーが出たチームごとに 1 つ (1 つ以上)、
    /// `sigma_add` はその勝負で `game` に渡した値。
    fn updated(
        &self,
        player: &Self::Player,
        sigma_add: f64,
        evidence: &[Self::Evidence],
    ) -> Self::Player;

    /// `rate` に、この 1 回の勝負だけの調整を足したもの。どちらも標準偏差で、0 以上の有限の値である事。
    ///
    /// - `sigma_add`: プレイヤーごと (`rating_groups` と同じ形)。更新の前にそのプレイヤーの強さの σ に足す
    ///   (分散の和。設定の tau と同じ扱い)。広がった分は更新後の σ に残る。
    /// - `beta_add`: チームごと。その勝負でのチームの出来のぶれに足す (分散の和)。強さの σ には足さず、
    ///   結果がそのチームと相手の両方に効く度合いが下がる。
    fn rate_adjusted(
        &self,
        rating_groups: &[Vec<Rating>],
        ranks: Option<&[f64]>,
        weights: Option<&[Vec<f64>]>,
        min_delta: f64,
        sigma_add: Option<&[Vec<f64>]>,
        beta_add: Option<&[f64]>,
    ) -> Result<Vec<Vec<Rating>>, Error> {
        let groups: Vec<Vec<Self::Player>> = rating_groups
            .iter()
            .map(|group| group.iter().map(|&rating| self.player(rating)).collect())
            .collect();
        let evidence = self.game(&groups, ranks, weights, min_delta, sigma_add, beta_add)?;
        Ok(groups
            .iter()
            .zip(evidence)
            .enumerate()
            .map(|(t, (group, found))| {
                group
                    .iter()
                    .zip(found)
                    .enumerate()
                    .map(|(i, (player, one))| {
                        let add = sigma_add.map_or(0.0, |s| s[t][i]);
                        self.rating(&self.updated(player, add, &[one]))
                    })
                    .collect()
            })
            .collect())
    }

    /// 順位から各プレイヤーの強さを更新する。戻り値は `rating_groups` と同じ並び・同じ形。
    ///
    /// - `rating_groups`: チームごとのプレイヤー。2 チーム以上、各チーム 1 人以上。
    /// - `ranks`: チームごとの順位 (小さいほど上位、同じ値は引き分け)。None は `rating_groups` の並び順。
    /// - `weights`: プレイヤーごとの参加の度合い。None は全員 1。`min_delta` 未満は `min_delta` に上げる。
    /// - `min_delta`: 0 より大きい事。
    fn rate(
        &self,
        rating_groups: &[Vec<Rating>],
        ranks: Option<&[f64]>,
        weights: Option<&[Vec<f64>]>,
        min_delta: f64,
    ) -> Result<Vec<Vec<Rating>>, Error> {
        self.rate_adjusted(rating_groups, ranks, weights, min_delta, None, None)
    }
}

/// `RatingSystem::rate_adjusted` の引数を確かめ、チームごとの順位を返す (`ranks` が None なら並び順)。
pub(crate) fn checked_ranks<T>(
    rating_groups: &[Vec<T>],
    ranks: Option<&[f64]>,
    weights: Option<&[Vec<f64>]>,
    min_delta: f64,
    sigma_add: Option<&[Vec<f64>]>,
    beta_add: Option<&[f64]>,
) -> Result<Vec<f64>, Error> {
    if rating_groups.len() < 2 {
        return invalid("need multiple rating groups");
    }
    if rating_groups.iter().any(Vec::is_empty) {
        return invalid("each group must contain multiple ratings");
    }
    if min_delta.is_nan() || min_delta <= 0.0 {
        return invalid("min_delta must be greater than 0");
    }
    let teams = rating_groups.len();
    let ranks: Vec<f64> = match ranks {
        None => (0..teams).map(|x| x as f64).collect(),
        Some(ranks) if ranks.len() != teams => return invalid("wrong ranks"),
        Some(ranks) if ranks.iter().any(|r| r.is_nan()) => {
            return invalid("ranks must not be NaN");
        }
        Some(ranks) => ranks.to_vec(),
    };
    if let Some(weights) = weights {
        let same_shape = weights.len() == teams
            && weights
                .iter()
                .zip(rating_groups)
                .all(|(w, g)| w.len() == g.len());
        if !same_shape {
            return invalid("weights must have the same shape as rating_groups");
        }
    }
    let addable = |value: &f64| value.is_finite() && *value >= 0.0;
    if let Some(sigma_add) = sigma_add {
        let same_shape = sigma_add.len() == teams
            && sigma_add
                .iter()
                .zip(rating_groups)
                .all(|(s, g)| s.len() == g.len());
        if !same_shape {
            return invalid("sigma_add must have the same shape as rating_groups");
        }
        if !sigma_add.iter().flatten().all(addable) {
            return invalid("sigma_add must be finite and not negative");
        }
    }
    if let Some(beta_add) = beta_add {
        if beta_add.len() != teams {
            return invalid("beta_add must have one value for each rating group");
        }
        if !beta_add.iter().all(addable) {
            return invalid("beta_add must be finite and not negative");
        }
    }
    Ok(ranks)
}

impl RatingSystem for TrueSkill {
    type Player = Rating;
    /// そのチームの結果だけを見た時の、更新後の強さ。
    type Evidence = Rating;

    fn player(&self, rating: Rating) -> Rating {
        rating
    }

    fn rating(&self, player: &Rating) -> Rating {
        *player
    }

    fn shifted(&self, player: &Rating, by: f64) -> Rating {
        Rating {
            mu: player.mu + by,
            sigma: player.sigma,
        }
    }

    /// 複数のチームに出たプレイヤーは、チームごとの結果から得た情報 (更新後 ÷ 更新前) を全て掛け合わせる
    /// (同じプレイヤーを通じたチームどうしの出来の相関は無視する近似)。
    fn updated(&self, player: &Rating, sigma_add: f64, evidence: &[Rating]) -> Rating {
        if let [only] = evidence {
            return *only;
        }
        let sigma =
            (player.sigma * player.sigma + self.tau * self.tau + sigma_add * sigma_add).sqrt();
        let prior = Gaussian::from_mu_sigma(player.mu, sigma);
        let merged = evidence.iter().fold(prior, |merged, rating| {
            merged * (Gaussian::from_mu_sigma(rating.mu, rating.sigma) / prior)
        });
        Rating {
            mu: merged.mu(),
            sigma: merged.sigma(),
        }
    }

    /// 反復は最大 10 回 (`min_delta` は反復を止める変化の大きさ)。`beta_add` は引き分けの幅 (draw_probability) には影響しない。
    fn game(
        &self,
        rating_groups: &[Vec<Rating>],
        ranks: Option<&[f64]>,
        weights: Option<&[Vec<f64>]>,
        min_delta: f64,
        sigma_add: Option<&[Vec<f64>]>,
        beta_add: Option<&[f64]>,
    ) -> Result<Vec<Vec<Rating>>, Error> {
        let ranks = checked_ranks(
            rating_groups,
            ranks,
            weights,
            min_delta,
            sigma_add,
            beta_add,
        )?;
        let teams = rating_groups.len();
        let mut order: Vec<usize> = (0..teams).collect();
        order.sort_by(|&a, &b| ranks[a].total_cmp(&ranks[b]));
        let mut priors = Vec::new();
        let mut coeffs = Vec::new();
        let mut drifts = Vec::new();
        let mut variances = Vec::new();
        let mut ends = Vec::with_capacity(teams);
        for &team in &order {
            for (player, rating) in rating_groups[team].iter().enumerate() {
                let coeff = weights.map_or(1.0, |w| w[team][player]).max(min_delta);
                let team_noise = if player == 0 {
                    beta_add.map_or(0.0, |b| b[team])
                } else {
                    0.0
                };
                priors.push(*rating);
                coeffs.push(coeff);
                drifts.push(sigma_add.map_or(0.0, |s| s[team][player]));
                variances.push(self.beta * self.beta + (team_noise / coeff).powi(2));
            }
            ends.push(priors.len());
        }
        let members = |team: usize| (if team == 0 { 0 } else { ends[team - 1] })..ends[team];
        let players = priors.len();
        let mut g = Graph::new(players, teams);

        for (i, prior) in priors.iter().enumerate() {
            let sigma =
                (prior.sigma * prior.sigma + self.tau * self.tau + drifts[i] * drifts[i]).sqrt();
            update_value(
                &mut g.rating[i],
                &mut g.prior_to_rating[i],
                Gaussian::from_mu_sigma(prior.mu, sigma),
            );
        }
        for i in 0..players {
            let message = likelihood_message(g.rating[i], g.likelihood_to_rating[i], variances[i]);
            update_message(&mut g.perf[i], &mut g.likelihood_to_perf[i], message);
        }
        for team in 0..teams {
            let message =
                sum_message(members(team).map(|i| (g.perf[i], g.team_sum_to_perf[i], coeffs[i])));
            update_message(&mut g.team[team], &mut g.team_sum_to_team[team], message);
        }

        let diffs = teams - 1;
        let draw: Vec<bool> = (0..diffs)
            .map(|d| ranks[order[d]] == ranks[order[d + 1]])
            .collect();
        let draw_margin: Vec<f64> = (0..diffs)
            .map(|d| {
                let size = (members(d).len() + members(d + 1).len()) as f64;
                ppf((self.draw_probability + 1.0) / 2.0) * size.sqrt() * self.beta
            })
            .collect();
        for _ in 0..MAX_SWEEPS {
            let mut delta = 0.0_f64;
            if diffs == 1 {
                g.diff_down(0);
                delta = g.truncate_up(0, draw[0], draw_margin[0])?;
            } else {
                for d in 0..diffs - 1 {
                    g.diff_down(d);
                    delta = delta.max(g.truncate_up(d, draw[d], draw_margin[d])?);
                    g.diff_up_right(d);
                }
                for d in (1..diffs).rev() {
                    g.diff_down(d);
                    delta = delta.max(g.truncate_up(d, draw[d], draw_margin[d])?);
                    g.diff_up_left(d);
                }
            }
            if delta <= min_delta {
                break;
            }
        }
        g.diff_up_left(0);
        g.diff_up_right(diffs - 1);

        for team in 0..teams {
            for target in members(team) {
                let coeff = coeffs[target];
                let scaled = |c: f64| if coeff == 0.0 { 0.0 } else { c / coeff };
                let message = sum_message(members(team).map(|i| {
                    if i == target {
                        (g.team[team], g.team_sum_to_team[team], scaled(1.0))
                    } else {
                        (g.perf[i], g.team_sum_to_perf[i], scaled(-coeffs[i]))
                    }
                }));
                update_message(
                    &mut g.perf[target],
                    &mut g.team_sum_to_perf[target],
                    message,
                );
            }
        }
        for i in 0..players {
            let message = likelihood_message(g.perf[i], g.likelihood_to_perf[i], variances[i]);
            update_message(&mut g.rating[i], &mut g.likelihood_to_rating[i], message);
        }

        let mut result: Vec<Vec<Rating>> = vec![Vec::new(); teams];
        for (position, &team) in order.iter().enumerate() {
            result[team] = members(position)
                .map(|i| Rating {
                    mu: g.rating[i].mu(),
                    sigma: g.rating[i].sigma(),
                })
                .collect();
        }
        Ok(result)
    }
}
