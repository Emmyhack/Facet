//! Portable `exp2`, `log2` and `pow` used by every colour operation.
//!
//! GPU drivers implement transcendental functions with different precision
//! (Metal compiles with fast math; Vulkan and D3D allow several ULP of error),
//! and in colour pipelines those differences get amplified by matrices that
//! mix bright channels into dark ones. Facet therefore evaluates these
//! functions with the same polynomial on CPU and GPU (`fexp2` / `flog2` /
//! `fpow` in grade.wgsl), which keeps parity independent of the driver.
//!
//! Accuracy versus the exact function: about 1 ULP over the normal f32 range.

const LN2_INV2: f32 = 2.885_39; // 2 / ln 2

/// log2 for x > 0. Returns -inf for 0 and NaN for negative input.
#[inline]
pub fn log2(x: f32) -> f32 {
    #[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN fails `x > 0.0` too
    if !(x > 0.0) {
        return if x == 0.0 { f32::NEG_INFINITY } else { f32::NAN };
    }
    if x.is_infinite() {
        return x;
    }
    // x = m * 2^e with m in [sqrt(1/2), sqrt(2)).
    let (mut m, mut e) = frexp(x); // m in [0.5, 1)
    if m < std::f32::consts::FRAC_1_SQRT_2 {
        m *= 2.0;
        e -= 1;
    }
    // log2(m) = 2/ln2 * atanh(t), t = (m - 1) / (m + 1), |t| < 0.1716.
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let p = 1.0 + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0))));
    e as f32 + LN2_INV2 * t * p
}

/// 2^x.
#[inline]
pub fn exp2(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x > 128.0 {
        return f32::INFINITY;
    }
    if x < -150.0 {
        return 0.0;
    }
    let n = (x + 0.5).floor();
    let f = x - n; // [-0.5, 0.5]
    let y = f * std::f32::consts::LN_2;
    // e^y, Taylor to degree 7 (error < 6e-9 relative on [-0.35, 0.35]).
    let p = 1.0 + y * (1.0 + y * (1.0 / 2.0 + y * (1.0 / 6.0 + y * (1.0 / 24.0 + y * (1.0 / 120.0 + y * (1.0 / 720.0 + y * (1.0 / 5040.0)))))));
    ldexp(p, n as i32)
}

/// a^p for a > 0; 0 for a == 0 (p > 0).
#[inline]
pub fn pow(a: f32, p: f32) -> f32 {
    if a == 0.0 {
        return 0.0;
    }
    exp2(p * log2(a))
}

/// Split a positive finite float into mantissa [0.5, 1) and exponent (like C frexp / WGSL frexp).
#[inline]
pub fn frexp(x: f32) -> (f32, i32) {
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32;
    if exp == 0 {
        // Subnormal: normalise first.
        let (m, e) = frexp(x * (1u64 << 25) as f32);
        return (m, e - 25);
    }
    let m = f32::from_bits((bits & 0x807f_ffff) | (126 << 23));
    (m, exp - 126)
}

/// x * 2^n, exact (like C ldexp / WGSL ldexp) for results in the normal range.
#[inline]
pub fn ldexp(x: f32, n: i32) -> f32 {
    if n > 127 {
        x * f32::from_bits(254 << 23) * f32::from_bits(((n - 127 + 127).min(254) as u32) << 23)
    } else if n < -126 {
        x * f32::from_bits(1 << 23) * f32::from_bits(((n + 126 + 127).max(1) as u32) << 23)
    } else {
        x * f32::from_bits(((n + 127) as u32) << 23)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulps(a: f32, b: f32) -> f32 {
        ((a - b).abs() / (b.abs() * f32::EPSILON)).max(0.0)
    }

    #[test]
    fn log2_accuracy() {
        let mut worst = 0.0f32;
        let mut x = 1e-30f32;
        while x < 1e30 {
            let exact = (x as f64).log2() as f32;
            if exact.abs() > 1e-3 {
                worst = worst.max(ulps(log2(x), exact));
            } else {
                assert!((log2(x) - exact).abs() < 1e-7);
            }
            x *= 1.000_731;
        }
        assert!(worst < 3.0, "log2 worst {worst} ulp");
        assert_eq!(log2(1.0), 0.0);
        assert_eq!(log2(8.0), 3.0);
        assert!(log2(-1.0).is_nan());
        assert_eq!(log2(0.0), f32::NEG_INFINITY);
    }

    #[test]
    fn exp2_accuracy() {
        let mut worst = 0.0f32;
        let mut x = -125.0f32;
        while x < 127.0 {
            let exact = (x as f64).exp2() as f32;
            worst = worst.max(ulps(exp2(x), exact));
            x += 0.003_17;
        }
        assert!(worst < 3.0, "exp2 worst {worst} ulp");
        assert_eq!(exp2(0.0), 1.0);
        assert_eq!(exp2(10.0), 1024.0);
    }

    #[test]
    fn pow_accuracy() {
        for &p in &[2.4f32, 1.0 / 2.4, 0.5, 1.7] {
            for i in 1..2000 {
                let a = i as f32 / 1000.0;
                let exact = (a as f64).powf(p as f64) as f32;
                assert!(ulps(pow(a, p), exact) < 8.0, "{a}^{p}");
            }
        }
        assert_eq!(pow(0.0, 2.4), 0.0);
    }

    #[test]
    fn frexp_ldexp_round_trip() {
        for x in [1.0f32, 0.75, 3.5e-38, 1.2e-40, 6.0e37] {
            let (m, e) = frexp(x);
            assert!((0.5..1.0).contains(&m));
            assert_eq!(ldexp(m, e), x);
        }
    }
}
