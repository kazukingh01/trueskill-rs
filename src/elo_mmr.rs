//! Elo-MMR (Ebtekar & Liu, 2021, arXiv:2101.00400) をチームに広げた更新。
//!
//! 出来のぶれをロジスティック分布で置くので、強さから見て極端に外れた結果ほど、強さを引く力が頭打ちになる。
//! プレイヤーは過去の出来を覚えていて、強さは毎回、覚えている出来の全てから解き直す (論文の式 (2))。
//! そのため、ある出来が外れた結果だったのかは、後の結果を見て決め直される。
//!
//! チームへの広げ方は論文には無い。チームの出来はメンバーの出来に参加の度合いを掛けた和とし、チームの出来から
//! メンバーごとの出来を「ほかのメンバーは見積もり通りだった」として求める (`EloMmr::game`)。

use std::f64::consts::PI;

use crate::rate::{Error, Rating, RatingSystem, checked_ranks};

const MAX_STEPS: usize = 200;
/// 根を求める時に止める幅。
const TOLERANCE: f64 = 1e-11;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EloMmr {
    pub mu: f64,
    pub sigma: f64,
    /// 1 回の勝負での出来のぶれ (標準偏差)。
    pub beta: f64,
    /// 1 回の更新ごとに σ へ足す、強さの変化の余地 (標準偏差)。
    pub tau: f64,
    /// σ を広げる時に、覚えている出来を正規分布の側へまとめる速さ (論文の ρ)。0 以上。
    /// 0 ならまとめずに重みだけ減らし、無限大なら σ を広げるたびに全てまとめる (出来を覚えない)。
    pub transfer_speed: f64,
    /// 覚えておく出来の数。超えたら古い順に正規分布の側へまとめる。None は上限なし。
    /// プレイヤーごとに変える時は `Player::remembering` を使う。
    pub max_history: Option<usize>,
    /// 方程式 (チームの出来、プレイヤーの強さ) の解き方。
    pub solver: Solver,
}

/// 単調に増える式の根の求め方。どちらも `TOLERANCE` の幅まで詰めるので、答えはその幅の中で一致する。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    /// 範囲を半分ずつに絞る。
    Bisection,
    /// 傾きを使って近づく (ニュートン法)。範囲の外へ出る時だけ半分に絞る。式を計算する回数が少ない。
    Newton,
}

/// 覚えている出来 1 つ。強さ s を `out * tanh((s - performance) * arg)` の力で引く。
#[derive(Clone, Copy, Debug, PartialEq)]
struct Term {
    performance: f64,
    arg: f64,
    out: f64,
}

impl Term {
    /// 出来のぶれの分散が `variance` の出来。
    fn new(performance: f64, variance: f64) -> Self {
        let deviation = variance.sqrt();
        Term {
            performance,
            arg: 1.0 / tanh_width(deviation),
            out: PI / (3.0_f64.sqrt() * deviation),
        }
    }

    fn pull(&self, s: f64) -> f64 {
        self.out * ((s - self.performance) * self.arg).tanh()
    }

    /// (`pull`, その s についての傾き)。
    fn pull_and_slope(&self, s: f64) -> (f64, f64) {
        let tanh = ((s - self.performance) * self.arg).tanh();
        (self.out * tanh, self.out * self.arg * (1.0 - tanh * tanh))
    }

    /// 正規分布の精度 (1 ÷ 分散) に当たる重み。まとめる前の出来では 1 ÷ 出来のぶれの分散。
    fn weight(&self) -> f64 {
        self.arg * self.out * 6.0 / (PI * PI)
    }
}

/// 強さの分布を、正規分布 1 つ (最初の見積もりと、まとめた古い出来) と、覚えている出来で持つ。
#[derive(Clone, Debug, PartialEq)]
pub struct Player {
    normal_mu: f64,
    normal_weight: f64,
    terms: Vec<Term>,
    mu: f64,
    sigma: f64,
    max_history: Option<usize>,
}

impl Player {
    /// 覚えておく出来の数を `max_history` にしたプレイヤー (None は上限なし)。既に覚えている出来は、次の更新でまとめる。
    pub fn remembering(mut self, max_history: Option<usize>) -> Self {
        self.max_history = max_history;
        self
    }

    /// (強さ s を引く力の和, その s についての傾き)。
    fn pull_and_slope(&self, s: f64) -> (f64, f64) {
        self.terms.iter().map(|t| t.pull_and_slope(s)).fold(
            (
                self.normal_weight * (s - self.normal_mu),
                self.normal_weight,
            ),
            |(pull, slope), (p, d)| (pull + p, slope + d),
        )
    }

    /// σ を分散 `variance` ぶん広げる (論文の Algorithm 3)。全体の重みは 1 ÷ 新しい σ² になる。
    fn widen(&mut self, variance: f64, transfer_speed: f64) {
        if variance == 0.0 {
            return;
        }
        let widened = self.sigma * self.sigma + variance;
        if !self.normal_weight.is_finite() {
            self.normal_weight = 1.0 / variance;
            self.sigma = variance.sqrt();
            return;
        }
        let decay = self.sigma * self.sigma / widened;
        let transfer = decay.powf(transfer_speed);
        let remembered: f64 = self.terms.iter().map(Term::weight).sum();
        let kept = transfer * self.normal_weight;
        let moved = (1.0 - transfer) * (self.normal_weight + remembered);
        self.normal_mu = (kept * self.normal_mu + moved * self.mu) / (kept + moved);
        self.normal_weight = decay * (kept + moved);
        for term in &mut self.terms {
            term.out *= transfer * decay;
        }
        self.terms.retain(|term| term.out > 0.0);
        self.sigma = widened.sqrt();
    }

    /// いちばん古い出来を正規分布の側へまとめる。今の `mu` と全体の重みは変わらない。
    fn fold_oldest(&mut self) {
        let term = self.terms.remove(0);
        let weight = self.normal_weight + term.weight();
        let pull = self.normal_weight * (self.mu - self.normal_mu) + term.pull(self.mu);
        self.normal_mu = self.mu - pull / weight;
        self.normal_weight = weight;
    }
}

/// 標準偏差 `deviation` のロジスティック分布の、尺度の 2 倍。
fn tanh_width(deviation: f64) -> f64 {
    2.0 * 3.0_f64.sqrt() * deviation / PI
}

/// 単調に増える式の根。`f` は (式の値, 傾き) を返す。`low`〜`high` の外にある時は、広げる幅を倍にしながら外へ探す。
/// `guess` は根に近いと見込む点で、`Solver::Newton` がそこから始める。
fn root(
    f: impl Fn(f64) -> (f64, f64),
    mut low: f64,
    mut high: f64,
    guess: f64,
    solver: Solver,
) -> f64 {
    let mut step = (high - low).max(TOLERANCE);
    for _ in 0..MAX_STEPS {
        if f(low).0 <= 0.0 {
            break;
        }
        low -= step;
        step *= 2.0;
    }
    let mut step = (high - low).max(TOLERANCE);
    for _ in 0..MAX_STEPS {
        if f(high).0 >= 0.0 {
            break;
        }
        high += step;
        step *= 2.0;
    }
    match solver {
        Solver::Bisection => bisection(|x| f(x).0, low, high),
        Solver::Newton => newton(f, low, high, guess),
    }
}

/// `low`〜`high` にある根を、`guess` (範囲の外なら近い方の端) から傾きを使って求める。次の点が範囲の外へ出る時は、範囲の真ん中にする。
fn newton(f: impl Fn(f64) -> (f64, f64), mut low: f64, mut high: f64, guess: f64) -> f64 {
    let mut x = guess.clamp(low, high);
    for _ in 0..MAX_STEPS {
        let (value, slope) = f(x);
        if value < 0.0 {
            low = x;
        } else {
            high = x;
        }
        let mut next = x - value / slope;
        if !(next > low && next < high) {
            next = 0.5 * (low + high);
        }
        if (next - x).abs() <= TOLERANCE {
            return next;
        }
        x = next;
    }
    x
}

fn bisection(f: impl Fn(f64) -> f64, mut low: f64, mut high: f64) -> f64 {
    for _ in 0..MAX_STEPS {
        if high - low <= TOLERANCE {
            break;
        }
        let middle = 0.5 * (low + high);
        if f(middle) < 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

struct Team {
    mu: f64,
    skill_variance: f64,
    noise_variance: f64,
}

/// あるメンバーの、1 回の勝負での出来と、その出来のぶれの分散。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Performance {
    value: f64,
    variance: f64,
}

impl RatingSystem for EloMmr {
    type Player = Player;
    type Evidence = Performance;

    fn player(&self, rating: Rating) -> Player {
        Player {
            normal_mu: rating.mu,
            normal_weight: rating.sigma.powi(-2),
            terms: Vec::new(),
            mu: rating.mu,
            sigma: rating.sigma,
            max_history: self.max_history,
        }
    }

    fn rating(&self, player: &Player) -> Rating {
        Rating {
            mu: player.mu,
            sigma: player.sigma,
        }
    }

    fn shifted(&self, player: &Player, by: f64) -> Player {
        let mut shifted = player.clone();
        shifted.normal_mu += by;
        shifted.mu += by;
        for term in &mut shifted.terms {
            term.performance += by;
        }
        shifted
    }

    /// 手順は次の通り。`min_delta` は参加の度合いの下限にだけ使う。
    ///
    /// 1. チームの強さを 1 つの分布にまとめる: 平均 Σ w μ、強さの分散 Σ w² σ² (σ は tau と `sigma_add` を足した後)、
    ///    出来のぶれの分散 Σ w² beta² + `beta_add`²。
    /// 2. チームの出来 p を、順位から求める (論文の式 (1))。相手ごとに tanh の項を足し、自分より上の相手は +1、
    ///    下の相手は −1、同じ順位 (自分自身を含む) は 0 を足した和が 0 になる p。
    /// 3. メンバーの出来は μ + (p − チームの平均) ÷ w、そのぶれの分散は
    ///    (出来のぶれの分散 + ほかのメンバーの強さの分散) ÷ w²。ほかのメンバーが見積もり通りだったとして、
    ///    残りをそのメンバーのぶんと見る。出来のぶれが正規分布なら、チームの出来 p を見た時の厳密な更新と一致する。
    fn game(
        &self,
        groups: &[Vec<Player>],
        ranks: Option<&[f64]>,
        weights: Option<&[Vec<f64>]>,
        min_delta: f64,
        sigma_add: Option<&[Vec<f64>]>,
        beta_add: Option<&[f64]>,
    ) -> Result<Vec<Vec<Performance>>, Error> {
        let ranks = checked_ranks(groups, ranks, weights, min_delta, sigma_add, beta_add)?;
        let coeff =
            |team: usize, player: usize| weights.map_or(1.0, |w| w[team][player]).max(min_delta);
        let variance = |team: usize, player: usize| {
            let sigma = groups[team][player].sigma;
            let add = sigma_add.map_or(0.0, |s| s[team][player]);
            sigma * sigma + self.tau * self.tau + add * add
        };
        let teams: Vec<Team> = groups
            .iter()
            .enumerate()
            .map(|(t, group)| {
                let players = 0..group.len();
                let add = beta_add.map_or(0.0, |b| b[t]);
                Team {
                    mu: players.clone().map(|i| coeff(t, i) * group[i].mu).sum(),
                    skill_variance: players
                        .clone()
                        .map(|i| coeff(t, i).powi(2) * variance(t, i))
                        .sum(),
                    noise_variance: players
                        .map(|i| coeff(t, i).powi(2) * self.beta * self.beta)
                        .sum::<f64>()
                        + add * add,
                }
            })
            .collect();
        let lowest = teams.iter().map(|t| t.mu).fold(f64::INFINITY, f64::min);
        let highest = teams.iter().map(|t| t.mu).fold(f64::NEG_INFINITY, f64::max);

        Ok(teams
            .iter()
            .enumerate()
            .map(|(t, team)| {
                let performance = root(
                    |p| {
                        teams
                            .iter()
                            .zip(&ranks)
                            .map(|(other, &rank)| {
                                let deviation =
                                    (other.skill_variance + other.noise_variance).sqrt();
                                let side = if rank < ranks[t] {
                                    1.0
                                } else if rank > ranks[t] {
                                    -1.0
                                } else {
                                    0.0
                                };
                                let width = tanh_width(deviation);
                                let tanh = ((p - other.mu) / width).tanh();
                                (
                                    (tanh + side) / deviation,
                                    (1.0 - tanh * tanh) / (width * deviation),
                                )
                            })
                            .fold((0.0, 0.0), |(value, slope), (v, d)| (value + v, slope + d))
                    },
                    lowest,
                    highest,
                    team.mu,
                    self.solver,
                );
                let total = team.skill_variance + team.noise_variance;
                groups[t]
                    .iter()
                    .enumerate()
                    .map(|(i, player)| {
                        let weight = coeff(t, i);
                        Performance {
                            value: player.mu + (performance - team.mu) / weight,
                            variance: (total - weight.powi(2) * variance(t, i)) / weight.powi(2),
                        }
                    })
                    .collect()
            })
            .collect())
    }

    /// σ を広げ、チームごとの出来を全て覚えてから、強さを解き直す (論文の式 (2))。
    /// σ は 1 ÷ σ² に、出来ごとの 1 ÷ ぶれの分散 を足して縮める。プレイヤーの覚えておく数を超えた出来は古い順にまとめる。
    fn updated(&self, player: &Player, sigma_add: f64, evidence: &[Performance]) -> Player {
        let mut player = player.clone();
        player.widen(
            self.tau * self.tau + sigma_add * sigma_add,
            self.transfer_speed,
        );
        if !player.normal_weight.is_finite() {
            return player;
        }
        let mut precision = player.sigma.powi(-2);
        for found in evidence {
            player.terms.push(Term::new(found.value, found.variance));
            precision += 1.0 / found.variance;
        }
        let center = |low: f64, term: &Term| low.min(term.performance);
        let low = player.terms.iter().fold(player.normal_mu, center);
        let high = player
            .terms
            .iter()
            .fold(player.normal_mu, |high, term| high.max(term.performance));
        player.mu = root(
            |s| player.pull_and_slope(s),
            low,
            high,
            player.mu,
            self.solver,
        );
        player.sigma = precision.powf(-0.5);
        while player
            .max_history
            .is_some_and(|max| player.terms.len() > max)
        {
            player.fold_oldest();
        }
        player
    }
}
