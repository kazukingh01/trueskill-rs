//! 精度 (pi = 1/σ²) と精度調整平均 (tau = μ/σ²) で持つ正規分布。

use std::ops::{Div, Mul};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gaussian {
    pub pi: f64,
    pub tau: f64,
}

impl Gaussian {
    /// 情報を持たない分布 (メッセージの初期値)。
    pub const FLAT: Gaussian = Gaussian { pi: 0.0, tau: 0.0 };

    pub fn from_mu_sigma(mu: f64, sigma: f64) -> Self {
        let pi = sigma.powi(-2);
        Gaussian { pi, tau: pi * mu }
    }

    /// 平均。pi が 0 の時は 0。
    pub fn mu(&self) -> f64 {
        if self.pi == 0.0 {
            0.0
        } else {
            self.tau / self.pi
        }
    }

    /// 標準偏差。pi が 0 の時は無限大。
    pub fn sigma(&self) -> f64 {
        if self.pi == 0.0 {
            f64::INFINITY
        } else {
            (1.0 / self.pi).sqrt()
        }
    }
}

impl Mul for Gaussian {
    type Output = Gaussian;
    fn mul(self, other: Gaussian) -> Gaussian {
        Gaussian {
            pi: self.pi + other.pi,
            tau: self.tau + other.tau,
        }
    }
}

impl Div for Gaussian {
    type Output = Gaussian;
    fn div(self, other: Gaussian) -> Gaussian {
        Gaussian {
            pi: self.pi - other.pi,
            tau: self.tau - other.tau,
        }
    }
}
