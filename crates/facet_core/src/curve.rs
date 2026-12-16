//! Monotone cubic Hermite splines (Fritsch-Carlson) used by every curve.
//!
//! A curve is prepared once into knots and tangents in f32. The CPU reference
//! and the WGSL shader evaluate the same prepared knots with the same Hermite
//! formula, so parity is exact up to float rounding.

/// Maximum control points per curve. Keeps GPU parameter blocks bounded.
pub const MAX_POINTS: usize = 16;
/// Knots after periodic extension (two wrapped points on each side).
pub const MAX_KNOTS: usize = MAX_POINTS + 4;

#[derive(Clone, Debug, PartialEq)]
pub struct Spline {
    pub xs: Vec<f32>,
    pub ys: Vec<f32>,
    pub ms: Vec<f32>,
}

impl Spline {
    /// Identity spline (y = x, extrapolates as y = x).
    pub fn identity() -> Spline {
        Spline { xs: vec![0.0, 1.0], ys: vec![0.0, 1.0], ms: vec![1.0, 1.0] }
    }

    /// Constant spline returning `c` everywhere.
    pub fn constant(c: f32) -> Spline {
        Spline { xs: vec![0.0, 1.0], ys: vec![c, c], ms: vec![0.0, 0.0] }
    }

    /// Monotone spline through `points` (sorted by x, duplicates removed).
    /// Fewer than two points yields identity (0) or a constant (1).
    pub fn new(points: &[[f32; 2]]) -> Spline {
        let mut pts: Vec<[f32; 2]> = points.iter().copied().filter(|p| p[0].is_finite() && p[1].is_finite()).collect();
        pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
        pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-6);
        pts.truncate(MAX_POINTS);
        match pts.len() {
            0 => Spline::identity(),
            1 => Spline::constant(pts[0][1]),
            _ => {
                let xs: Vec<f32> = pts.iter().map(|p| p[0]).collect();
                let ys: Vec<f32> = pts.iter().map(|p| p[1]).collect();
                let ms = fritsch_carlson(&xs, &ys);
                Spline { xs, ys, ms }
            }
        }
    }

    /// Periodic spline over [0, 1) for hue curves. `points` are (hue, value).
    /// No points yields a constant `default`.
    pub fn periodic(points: &[[f32; 2]], default: f32) -> Spline {
        let mut pts: Vec<[f32; 2]> = points
            .iter()
            .filter(|p| p[0].is_finite() && p[1].is_finite())
            .map(|p| [p[0].rem_euclid(1.0), p[1]])
            .collect();
        pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
        pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-6);
        pts.truncate(MAX_POINTS);
        let n = pts.len() as i32;
        if n == 0 {
            return Spline::constant(default);
        }
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for k in -2..n + 2 {
            let i = k.rem_euclid(n) as usize;
            let wrap = k.div_euclid(n) as f32;
            xs.push(pts[i][0] + wrap);
            ys.push(pts[i][1]);
        }
        let ms = fritsch_carlson(&xs, &ys);
        Spline { xs, ys, ms }
    }

    pub fn is_identity(&self) -> bool {
        *self == Spline::identity()
    }

    /// Evaluate. Outside the knot range the curve extends linearly along the end tangent.
    pub fn eval(&self, x: f32) -> f32 {
        let n = self.xs.len();
        if x <= self.xs[0] {
            return self.ys[0] + (x - self.xs[0]) * self.ms[0];
        }
        if x >= self.xs[n - 1] {
            return self.ys[n - 1] + (x - self.xs[n - 1]) * self.ms[n - 1];
        }
        let mut i = 0;
        while i + 2 < n && x >= self.xs[i + 1] {
            i += 1;
        }
        hermite(self.xs[i], self.xs[i + 1], self.ys[i], self.ys[i + 1], self.ms[i], self.ms[i + 1], x)
    }
}

#[inline]
fn hermite(x0: f32, x1: f32, y0: f32, y1: f32, m0: f32, m1: f32, x: f32) -> f32 {
    let h = x1 - x0;
    let t = (x - x0) / h;
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1
}

fn fritsch_carlson(xs: &[f32], ys: &[f32]) -> Vec<f32> {
    let n = xs.len();
    let d: Vec<f32> = (0..n - 1).map(|k| (ys[k + 1] - ys[k]) / (xs[k + 1] - xs[k])).collect();
    let mut m = vec![0.0f32; n];
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for k in 1..n - 1 {
        m[k] = if d[k - 1] * d[k] <= 0.0 { 0.0 } else { (d[k - 1] + d[k]) * 0.5 };
    }
    for k in 0..n - 1 {
        if d[k] == 0.0 {
            m[k] = 0.0;
            m[k + 1] = 0.0;
        } else {
            let a = m[k] / d[k];
            let b = m[k + 1] / d[k];
            let s = a * a + b * b;
            if s > 9.0 {
                let t = 3.0 / s.sqrt();
                m[k] = t * a * d[k];
                m[k + 1] = t * b * d[k];
            }
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_is_identity_everywhere() {
        let s = Spline::new(&[[0.0, 0.0], [1.0, 1.0]]);
        for i in -20..=40 {
            let x = i as f32 * 0.05;
            assert!((s.eval(x) - x).abs() < 1e-6);
        }
        assert!(Spline::new(&[]).is_identity());
    }

    #[test]
    fn passes_through_points() {
        let pts = [[0.0, 0.0], [0.25, 0.1], [0.5, 0.6], [0.8, 0.85], [1.0, 1.0]];
        let s = Spline::new(&pts);
        for p in pts {
            assert!((s.eval(p[0]) - p[1]).abs() < 1e-6);
        }
    }

    #[test]
    fn monotone_data_gives_monotone_curve() {
        let s = Spline::new(&[[0.0, 0.0], [0.1, 0.5], [0.2, 0.52], [1.0, 1.0]]);
        let mut prev = s.eval(0.0);
        for i in 1..=1000 {
            let y = s.eval(i as f32 / 1000.0);
            assert!(y >= prev - 1e-6, "not monotone at {i}");
            prev = y;
        }
    }

    #[test]
    fn unsorted_input_is_sorted() {
        let a = Spline::new(&[[1.0, 1.0], [0.0, 0.0], [0.5, 0.7]]);
        let b = Spline::new(&[[0.0, 0.0], [0.5, 0.7], [1.0, 1.0]]);
        assert_eq!(a, b);
    }

    #[test]
    fn periodic_wraps_continuously() {
        let s = Spline::periodic(&[[0.1, 0.2], [0.6, -0.3]], 0.0);
        assert!((s.eval(0.0) - s.eval(1.0)).abs() < 1e-5);
        assert!((s.eval(0.1) - 0.2).abs() < 1e-6);
        assert!((s.eval(0.6) + 0.3).abs() < 1e-6);
        let one = Spline::periodic(&[[0.3, 0.5]], 0.0);
        for i in 0..10 {
            assert!((one.eval(i as f32 / 10.0) - 0.5).abs() < 1e-6);
        }
        assert_eq!(Spline::periodic(&[], 0.0).eval(0.42), 0.0);
    }
}
