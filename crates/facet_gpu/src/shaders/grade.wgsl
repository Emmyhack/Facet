// Facet grade pipeline. Every function mirrors facet_core / facet_colour
// line for line; CPU/GPU parity tests hold the two together.
//
// The input texture declaration is substituted at pipeline creation:
//   {{INPUT_TEXTURE}} is texture_2d<f32> or texture_2d<u32>.

struct Header {
    dec_m0: vec4<f32>, dec_m1: vec4<f32>, dec_m2: vec4<f32>,
    dec_scale: vec4<f32>,
    dec_offset: vec4<f32>,
    in_m0: vec4<f32>, in_m1: vec4<f32>, in_m2: vec4<f32>,
    out_m0: vec4<f32>, out_m1: vec4<f32>, out_m2: vec4<f32>,
    width: u32, height: u32, in_curve: u32, out_curve: u32,
    op_count: u32, in_uses_cv: u32, wipe_x: i32, flags: u32,
    in_table: u32, matte_layer: u32, pyr_levels: u32, frame: u32,
    out_lut: u32, out_peak: f32, preview: u32, smart: u32,
    disp_m0: vec4<f32>, disp_m1: vec4<f32>, disp_m2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> H: Header;
@group(0) @binding(1) var<storage, read> OPS: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> P: array<f32>;
@group(0) @binding(3) var SRC: {{INPUT_TEXTURE}};
@group(0) @binding(4) var OUT: texture_storage_2d<rgba32float, write>;
@group(0) @binding(5) var DISP: texture_storage_2d<rgba16float, write>;
// Blur pyramid: mip k - 1 holds level k (facet_core::pyramid).
@group(0) @binding(6) var PYR: texture_2d<f32>;
// Smart mask mattes (facet_core::matte), one layer each: subject, face, sky.
@group(0) @binding(7) var SMART: texture_2d_array<f32>;
// Pyramid build passes.
@group(1) @binding(0) var PIN: texture_2d<f32>;
@group(1) @binding(1) var POUT: texture_storage_2d<rgba32float, write>;

const LOG2_10: f32 = 3.3219281;
const LOG10_2: f32 = 0.30102999;
const LN_2: f32 = 0.6931472;
const LOG2_E: f32 = 1.442695;
const TAU: f32 = 6.2831855;
const SQRT3_2: f32 = 0.8660254;
const SQRT3: f32 = 1.7320508;
const GAMMA_TOE: f32 = 0.01;

fn mat_apply(m0: vec4<f32>, m1: vec4<f32>, m2: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        m0.x * v.x + m0.y * v.y + m0.z * v.z,
        m1.x * v.x + m1.y * v.y + m1.z * v.z,
        m2.x * v.x + m2.y * v.y + m2.z * v.z);
}

fn mat_at(o: u32, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        P[o] * v.x + P[o + 1u] * v.y + P[o + 2u] * v.z,
        P[o + 3u] * v.x + P[o + 4u] * v.y + P[o + 5u] * v.z,
        P[o + 6u] * v.x + P[o + 7u] * v.y + P[o + 8u] * v.z);
}

fn v3_at(o: u32) -> vec3<f32> {
    return vec3<f32>(P[o], P[o + 1u], P[o + 2u]);
}

fn dot3(a: vec3<f32>, b: vec3<f32>) -> f32 {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

// ---- portable exp2 / log2 / pow (mirror facet_core::fmath) -------------------
// Driver transcendental functions differ in precision (Metal uses fast math),
// so Facet evaluates these with the same polynomial as the CPU reference.

// Bit level frexp / ldexp, as fmath::frexp / fmath::ldexp (the WGSL
// builtins are exact too but are emulated slowly on some drivers).
fn bfrexp_m(x: f32) -> f32 {
    return bitcast<f32>((bitcast<u32>(x) & 0x807fffffu) | (126u << 23u));
}

fn bfrexp_e(x: f32) -> i32 {
    return i32((bitcast<u32>(x) >> 23u) & 0xffu) - 126;
}

fn bldexp(x: f32, n: i32) -> f32 {
    if (n > 127) {
        return x * bitcast<f32>(254u << 23u) * bitcast<f32>(u32(min(n, 254)) << 23u);
    }
    if (n < -126) {
        return x * bitcast<f32>(1u << 23u) * bitcast<f32>(u32(max(n + 253, 1)) << 23u);
    }
    return x * bitcast<f32>(u32(n + 127) << 23u);
}

fn flog2(x: f32) -> f32 {
    if (!(x > 0.0)) {
        if (x == 0.0) { return bitcast<f32>(0xff800000u); }
        return bitcast<f32>(0x7fc00000u);
    }
    var xs = x;
    var e0 = 0;
    if (x < 1.17549435e-38) {
        // Subnormal: normalise first.
        xs = x * 33554432.0;
        e0 = -25;
    }
    var m = bfrexp_m(xs);
    var e = bfrexp_e(xs) + e0;
    if (m < 0.70710677) {
        m = m * 2.0;
        e = e - 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let p = 1.0 + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0))));
    return f32(e) + 2.8853900 * t * p;
}

fn fexp2(x: f32) -> f32 {
    if (x > 128.0) { return bitcast<f32>(0x7f800000u); }
    if (x < -150.0) { return 0.0; }
    let n = floor(x + 0.5);
    let f = x - n;
    let y = f * 0.6931472;
    let p = 1.0 + y * (1.0 + y * (1.0 / 2.0 + y * (1.0 / 6.0 + y * (1.0 / 24.0 + y * (1.0 / 120.0 + y * (1.0 / 720.0 + y * (1.0 / 5040.0)))))));
    return bldexp(p, i32(n));
}

fn fpow(a: f32, p: f32) -> f32 {
    if (a == 0.0) { return 0.0; }
    return fexp2(p * flog2(a));
}

// ---- transfer functions -------------------------------------------------

fn log10_(x: f32) -> f32 { return flog2(x) * LOG10_2; }
fn pow10_(x: f32) -> f32 { return fexp2(x * LOG2_10); }
fn ln_(x: f32) -> f32 { return flog2(x) * LN_2; }
fn exp_(x: f32) -> f32 { return fexp2(x * LOG2_E); }

fn upow(a: f32, p: f32) -> f32 {
    if (a == 0.0) { return 0.0; }
    return fexp2(p * flog2(a));
}

fn spow(x: f32, p: f32) -> f32 {
    if (x < 0.0) { return -upow(-x, p); }
    return upow(x, p);
}

fn signal_to_cv(s: f32) -> f32 { return (s * 876.0 + 64.0) / 1023.0; }
fn cv_to_signal(cv: f32) -> f32 { return (cv * 1023.0 - 64.0) / 876.0; }

fn srgb_decode(x: f32) -> f32 {
    let a = abs(x);
    var y: f32;
    if (a <= 0.04045) { y = a / 12.92; } else { y = upow((a + 0.055) / 1.055, 2.4); }
    return select(y, -y, x < 0.0);
}

fn srgb_encode(x: f32) -> f32 {
    let a = abs(x);
    var y: f32;
    if (a <= 0.0031308) { y = a * 12.92; } else { y = 1.055 * upow(a, 1.0 / 2.4) - 0.055; }
    return select(y, -y, x < 0.0);
}

const CCT_A: f32 = 10.5402377416545;
const CCT_B: f32 = 0.0729055341958355;

fn acescct_encode(x: f32) -> f32 {
    if (x <= 0.0078125) { return CCT_A * x + CCT_B; }
    return (flog2(x) + 9.72) / 17.52;
}

fn acescct_decode(y: f32) -> f32 {
    if (y <= 0.155251141552511) { return (y - CCT_B) / CCT_A; }
    return min(fexp2(y * 17.52 - 9.72), 65504.0);
}

fn cct3_decode(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(acescct_decode(v.x), acescct_decode(v.y), acescct_decode(v.z));
}

fn cct3_encode(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(acescct_encode(v.x), acescct_encode(v.y), acescct_encode(v.z));
}

fn slog3_decode(x: f32) -> f32 {
    if (x >= 171.21029 / 1023.0) { return pow10_((x * 1023.0 - 420.0) / 261.5) * 0.19 - 0.01; }
    return (x * 1023.0 - 95.0) * 0.01125 / (171.21029 - 95.0);
}
fn slog3_encode(y: f32) -> f32 {
    if (y >= 0.01125) { return (420.0 + log10_((y + 0.01) / 0.19) * 261.5) / 1023.0; }
    return (y * (171.21029 - 95.0) / 0.01125 + 95.0) / 1023.0;
}

fn vlog_decode(x: f32) -> f32 {
    if (x < 0.181) { return (x - 0.125) / 5.6; }
    return pow10_((x - 0.598206) / 0.241514) - 0.00873;
}
fn vlog_encode(y: f32) -> f32 {
    if (y < 0.01) { return 5.6 * y + 0.125; }
    return 0.241514 * log10_(y + 0.00873) + 0.598206;
}

fn clog3_decode(x: f32) -> f32 {
    var y: f32;
    if (x < 0.097465473) {
        y = -(pow10_((0.12783901 - x) / 0.36726845) - 1.0) / 14.98325;
    } else if (x <= 0.15277891) {
        y = (x - 0.12512219) / 1.9754798;
    } else {
        y = (pow10_((x - 0.12240537) / 0.36726845) - 1.0) / 14.98325;
    }
    return y * 0.9;
}
fn clog3_encode(y: f32) -> f32 {
    let x = y / 0.9;
    if (x < -0.014) { return -0.36726845 * log10_(-x * 14.98325 + 1.0) + 0.12783901; }
    if (x <= 0.014) { return 1.9754798 * x + 0.12512219; }
    return 0.36726845 * log10_(x * 14.98325 + 1.0) + 0.12240537;
}

fn logc3_decode(x: f32) -> f32 {
    if (x > 5.367655 * 0.010591 + 0.092809) { return (pow10_((x - 0.385537) / 0.24719) - 0.052272) / 5.555556; }
    return (x - 0.092809) / 5.367655;
}
fn logc3_encode(y: f32) -> f32 {
    if (y > 0.010591) { return 0.24719 * log10_(5.555556 * y + 0.052272) + 0.385537; }
    return 5.367655 * y + 0.092809;
}

const LC4_A: f32 = 2231.8263;
const LC4_B: f32 = 0.9071359;
const LC4_C: f32 = 0.092864125;
const LC4_S: f32 = 0.11359724;
const LC4_T: f32 = -0.01805677;

fn logc4_decode(x: f32) -> f32 {
    if (x >= 0.0) { return (fexp2(14.0 * (x - LC4_C) / LC4_B + 6.0) - 64.0) / LC4_A; }
    return x * LC4_S + LC4_T;
}
fn logc4_encode(y: f32) -> f32 {
    if (y >= LC4_T) { return (flog2(LC4_A * y + 64.0) - 6.0) / 14.0 * LC4_B + LC4_C; }
    return (y - LC4_T) / LC4_S;
}

const BMD_A: f32 = 0.08692876;
const BMD_B: f32 = 0.005494072;
const BMD_C: f32 = 0.53001334;
const BMD_D: f32 = 8.283606;
const BMD_E: f32 = 0.09246575;

fn bmd_decode(x: f32) -> f32 {
    if (x < BMD_D * 0.005 + BMD_E) { return (x - BMD_E) / BMD_D; }
    return exp_((x - BMD_C) / BMD_A) - BMD_B;
}
fn bmd_encode(y: f32) -> f32 {
    if (y < 0.005) { return BMD_D * y + BMD_E; }
    return BMD_A * ln_(y + BMD_B) + BMD_C;
}

const AL_R0: f32 = -0.05641088;
const AL_RT: f32 = 0.01;
const AL_C: f32 = 47.287113;
const AL_B: f32 = 0.00964052;
const AL_G: f32 = 0.08550479;
const AL_BETA: f32 = 0.69336945;

fn apple_decode(p: f32) -> f32 {
    let pt = AL_C * (AL_RT - AL_R0) * (AL_RT - AL_R0);
    if (p >= pt) { return fexp2((p - AL_BETA) / AL_G) - AL_B; }
    if (p > 0.0) { return sqrt(p / AL_C) + AL_R0; }
    return AL_R0;
}
fn apple_encode(x: f32) -> f32 {
    if (x >= AL_RT) { return AL_G * flog2(x + AL_B) + AL_BETA; }
    if (x >= AL_R0) { return AL_C * (x - AL_R0) * (x - AL_R0); }
    return 0.0;
}

// ---- HDR (mirrors facet_core::transfer) ---------------------------------

const REF_WHITE: f32 = 203.0;
const PQ_M1: f32 = 2610.0 / 16384.0;
const PQ_M2: f32 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f32 = 3424.0 / 4096.0;
const PQ_C2: f32 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f32 = 2392.0 / 4096.0 * 32.0;

fn pq_encode(x: f32) -> f32 {
    let y = abs(x) * (REF_WHITE / 10000.0);
    let ym = upow(y, PQ_M1);
    let v = upow((PQ_C1 + PQ_C2 * ym) / (1.0 + PQ_C3 * ym), PQ_M2);
    return select(v, -v, x < 0.0);
}

fn pq_decode(v: f32) -> f32 {
    let vp = upow(abs(v), 1.0 / PQ_M2);
    let num = max(vp - PQ_C1, 0.0);
    let den = max(PQ_C2 - PQ_C3 * vp, 1e-6);
    let y = upow(num / den, 1.0 / PQ_M1) * (10000.0 / REF_WHITE);
    return select(y, -y, v < 0.0);
}

const HLG_A: f32 = 0.17883277;
const HLG_B: f32 = 0.28466892;
const HLG_C: f32 = 0.55991073;
const HLG_REF: f32 = 0.26496256;

fn hlg_encode(x: f32) -> f32 {
    let e = abs(x) * HLG_REF;
    var v: f32;
    if (e <= 1.0 / 12.0) { v = sqrt(3.0 * e); } else { v = HLG_A * ln_(12.0 * e - HLG_B) + HLG_C; }
    return select(v, -v, x < 0.0);
}

fn hlg_decode(v: f32) -> f32 {
    let a = abs(v);
    var e: f32;
    if (a <= 0.5) { e = a * a / 3.0; } else { e = (exp_((a - HLG_C) / HLG_A) + HLG_B) / 12.0; }
    let y = e / HLG_REF;
    return select(y, -y, v < 0.0);
}

fn tf_decode(id: u32, x: f32) -> f32 {
    switch id {
        case 1u: { return spow(x, 2.4); }
        case 2u: { return srgb_decode(x); }
        case 3u: { return slog3_decode(x); }
        case 4u: { return vlog_decode(x); }
        case 5u: { return clog3_decode(x); }
        case 6u: { return logc3_decode(x); }
        case 7u: { return logc4_decode(x); }
        case 8u: { return bmd_decode(x); }
        case 9u: { return apple_decode(x); }
        case 10u: { return acescct_decode(x); }
        case 12u: { return pq_decode(x); }
        case 13u: { return hlg_decode(x); }
        default: { return x; }
    }
}

fn tf_encode(id: u32, x: f32) -> f32 {
    switch id {
        case 1u: { return spow(x, 1.0 / 2.4); }
        case 2u: { return srgb_encode(x); }
        case 3u: { return slog3_encode(x); }
        case 4u: { return vlog_encode(x); }
        case 5u: { return clog3_encode(x); }
        case 6u: { return logc3_encode(x); }
        case 7u: { return logc4_encode(x); }
        case 8u: { return bmd_encode(x); }
        case 9u: { return apple_encode(x); }
        case 10u: { return acescct_encode(x); }
        case 12u: { return pq_encode(x); }
        case 13u: { return hlg_encode(x); }
        default: { return x; }
    }
}

// ---- stages ---------------------------------------------------------------

// Mirrors SampledCurves::eval.
fn table_eval(c: u32, x: f32) -> f32 {
    let n = u32(P[H.in_table]);
    let t = x * f32(n - 1u);
    let i = min(u32(max(floor(t), 0.0)), n - 2u);
    let f = t - f32(i);
    let a = P[H.in_table + 1u + c * n + i];
    let b = P[H.in_table + 1u + c * n + i + 1u];
    return a + (b - a) * f;
}

fn input_linear(s: vec3<f32>) -> vec3<f32> {
    if (H.in_curve == 11u) {
        let lin = vec3<f32>(table_eval(0u, s.x), table_eval(1u, s.y), table_eval(2u, s.z));
        return mat_apply(H.in_m0, H.in_m1, H.in_m2, lin);
    }
    var t = s;
    if (H.in_uses_cv != 0u) {
        t = vec3<f32>(signal_to_cv(s.x), signal_to_cv(s.y), signal_to_cv(s.z));
    }
    let lin = vec3<f32>(tf_decode(H.in_curve, t.x), tf_decode(H.in_curve, t.y), tf_decode(H.in_curve, t.z));
    return mat_apply(H.in_m0, H.in_m1, H.in_m2, lin);
}

fn input_stage(s: vec3<f32>) -> vec3<f32> {
    return cct3_encode(input_linear(s));
}

fn output_stage(cct: vec3<f32>) -> vec3<f32> {
    var lin: vec3<f32>;
    if (H.out_lut != 0u) {
        lin = lut_apply(H.out_lut, cct);
    } else {
        lin = mat_apply(H.out_m0, H.out_m1, H.out_m2, cct3_decode(cct));
    }
    lin = min(lin, vec3<f32>(H.out_peak));
    return vec3<f32>(tf_encode(H.out_curve, lin.x), tf_encode(H.out_curve, lin.y), tf_encode(H.out_curve, lin.z));
}

// Mirrors OutputStage::preview: HDR output shown on an SDR viewer.
fn preview(out: vec3<f32>) -> vec3<f32> {
    if (H.preview == 0u) { return out; }
    let dec = vec3<f32>(tf_decode(H.out_curve, out.x), tf_decode(H.out_curve, out.y), tf_decode(H.out_curve, out.z));
    let lin = clamp(mat_apply(H.disp_m0, H.disp_m1, H.disp_m2, dec), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec3<f32>(srgb_encode(lin.x), srgb_encode(lin.y), srgb_encode(lin.z));
}

// ---- splines --------------------------------------------------------------

fn spline_len(o: u32) -> u32 {
    return 1u + 3u * u32(P[o]);
}

fn spline_eval(o: u32, x: f32) -> f32 {
    let n = u32(P[o]);
    let xs = o + 1u;
    let ys = xs + n;
    let ms = ys + n;
    if (x <= P[xs]) { return P[ys] + (x - P[xs]) * P[ms]; }
    let l = n - 1u;
    if (x >= P[xs + l]) { return P[ys + l] + (x - P[xs + l]) * P[ms + l]; }
    var i = 0u;
    loop {
        if (i + 2u < n && x >= P[xs + i + 1u]) { i = i + 1u; } else { break; }
    }
    let x0 = P[xs + i];
    let h = P[xs + i + 1u] - x0;
    let t = (x - x0) / h;
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    return h00 * P[ys + i] + h10 * h * P[ms + i] + h01 * P[ys + i + 1u] + h11 * h * P[ms + i + 1u];
}

// ---- operations -------------------------------------------------------------

fn op_primaries(o: u32, x: vec3<f32>) -> vec3<f32> {
    let lin = mat_at(o, cct3_decode(x));
    var y = cct3_encode(lin);
    let off = v3_at(o + 9u);
    let lift = v3_at(o + 12u);
    let gain = v3_at(o + 15u);
    let gexp = v3_at(o + 18u);
    let contrast = P[o + 21u];
    let pivot = P[o + 22u];
    let sat = P[o + 23u];
    let luma = v3_at(o + 24u);
    let toe = v3_at(o + 27u);
    for (var c = 0; c < 3; c = c + 1) {
        var v = y[c] + off[c];
        v = lift[c] + v * (gain[c] - lift[c]);
        if (v > GAMMA_TOE) { v = fpow(v, gexp[c]); } else { v = v * toe[c]; }
        v = (v - pivot) * contrast + pivot;
        y[c] = v;
    }
    let l = dot3(y, luma);
    return vec3<f32>(l + (y.x - l) * sat, l + (y.y - l) * sat, l + (y.z - l) * sat);
}

fn op_curves(o: u32, x: vec3<f32>) -> vec3<f32> {
    let m = o;
    let r = m + spline_len(m);
    let g = r + spline_len(r);
    let b = g + spline_len(g);
    return vec3<f32>(
        spline_eval(r, spline_eval(m, x.x)),
        spline_eval(g, spline_eval(m, x.y)),
        spline_eval(b, spline_eval(m, x.z)));
}

fn hue_of(a: f32, b: f32) -> f32 {
    let h = atan2(b, a) / TAU;
    return select(h, h + 1.0, h < 0.0);
}

fn op_hue_curves(o: u32, x: vec3<f32>) -> vec3<f32> {
    let luma_w = v3_at(o);
    let hvh = o + 3u;
    let hvs = hvh + spline_len(hvh);
    let lvs = hvs + spline_len(hvs);
    let svs = lvs + spline_len(lvs);
    let a = x.x - 0.5 * (x.y + x.z);
    let b = SQRT3_2 * (x.y - x.z);
    let hue = hue_of(a, b);
    let sat = sqrt(a * a + b * b);
    let luma = dot3(x, luma_w);
    let angle = spline_eval(hvh, hue) * TAU;
    let gain = max(1.0 + spline_eval(hvs, hue), 0.0)
        * max(1.0 + spline_eval(lvs, luma), 0.0)
        * max(1.0 + spline_eval(svs, sat), 0.0);
    let s = sin(angle);
    let c = cos(angle);
    let a2 = (a * c - b * s) * gain;
    let b2 = (a * s + b * c) * gain;
    let m = (x.x + x.y + x.z) / 3.0;
    let y = vec3<f32>(m + 2.0 * a2 / 3.0, m - a2 / 3.0 + b2 / SQRT3, m - a2 / 3.0 - b2 / SQRT3);
    let d = luma - dot3(y, luma_w);
    return vec3<f32>(y.x + d, y.y + d, y.z + d);
}

fn lut_at(d: u32, i: u32) -> vec3<f32> {
    return v3_at(d + i * 3u);
}

fn lut_apply(o: u32, rgb: vec3<f32>) -> vec3<f32> {
    let kind = u32(P[o]);
    let size = u32(P[o + 1u]);
    let dmin = v3_at(o + 3u);
    let dmax = v3_at(o + 6u);
    let d = o + 27u;
    let s = f32(size - 1u);
    let n2 = f32(size) - 2.0;
    var p: vec3<f32>;
    for (var c = 0; c < 3; c = c + 1) {
        let t = (rgb[c] - dmin[c]) / (dmax[c] - dmin[c]);
        p[c] = clamp(t, 0.0, 1.0) * s;
    }
    if (kind == 1u) {
        var out: vec3<f32>;
        for (var c = 0; c < 3; c = c + 1) {
            let fi = min(floor(p[c]), n2);
            let f = p[c] - fi;
            let i = u32(fi);
            let lo = P[d + i * 3u + u32(c)];
            let hi = P[d + (i + 1u) * 3u + u32(c)];
            out[c] = lo + (hi - lo) * f;
        }
        return out;
    }
    let fir = min(floor(p.x), n2);
    let fig = min(floor(p.y), n2);
    let fib = min(floor(p.z), n2);
    let fr = p.x - fir;
    let fg = p.y - fig;
    let fb = p.z - fib;
    let n = size;
    let base = u32(fir) + u32(fig) * n + u32(fib) * n * n;
    let sr = 1u;
    let sg = n;
    let sb = n * n;
    let c000 = lut_at(d, base);
    let c111 = lut_at(d, base + sr + sg + sb);
    var w0: f32; var w1: f32; var w2: f32; var w3: f32;
    var c1: vec3<f32>; var c2: vec3<f32>;
    if (fr > fg) {
        if (fg > fb) {
            w0 = 1.0 - fr; w1 = fr - fg; w2 = fg - fb; w3 = fb;
            c1 = lut_at(d, base + sr); c2 = lut_at(d, base + sr + sg);
        } else if (fr > fb) {
            w0 = 1.0 - fr; w1 = fr - fb; w2 = fb - fg; w3 = fg;
            c1 = lut_at(d, base + sr); c2 = lut_at(d, base + sr + sb);
        } else {
            w0 = 1.0 - fb; w1 = fb - fr; w2 = fr - fg; w3 = fg;
            c1 = lut_at(d, base + sb); c2 = lut_at(d, base + sr + sb);
        }
    } else if (fb > fg) {
        w0 = 1.0 - fb; w1 = fb - fg; w2 = fg - fr; w3 = fr;
        c1 = lut_at(d, base + sb); c2 = lut_at(d, base + sg + sb);
    } else if (fb > fr) {
        w0 = 1.0 - fg; w1 = fg - fb; w2 = fb - fr; w3 = fr;
        c1 = lut_at(d, base + sg); c2 = lut_at(d, base + sg + sb);
    } else {
        w0 = 1.0 - fg; w1 = fg - fr; w2 = fr - fb; w3 = fb;
        c1 = lut_at(d, base + sg); c2 = lut_at(d, base + sr + sg);
    }
    return vec3<f32>(
        w0 * c000.x + w1 * c1.x + w2 * c2.x + w3 * c111.x,
        w0 * c000.y + w1 * c1.y + w2 * c2.y + w3 * c111.y,
        w0 * c000.z + w1 * c1.z + w2 * c2.z + w3 * c111.z);
}

fn op_lut(o: u32, x: vec3<f32>) -> vec3<f32> {
    let space = u32(P[o + 2u]);
    if (space == 0u) { return lut_apply(o, x); }
    let lin = mat_at(o + 9u, cct3_decode(x));
    let dsp = vec3<f32>(spow(lin.x, 1.0 / 2.4), spow(lin.y, 1.0 / 2.4), spow(lin.z, 1.0 / 2.4));
    let r = lut_apply(o, dsp);
    let back = mat_at(o + 18u, vec3<f32>(spow(r.x, 2.4), spow(r.y, 2.4), spow(r.z, 2.4)));
    return cct3_encode(back);
}

// ---- blur pyramid (mirror facet_core::pyramid) ------------------------------

var<private> PIXEL: vec2<u32>;
var<private> SRC_CCT: vec3<f32>;

fn pyr_sample(k: u32) -> vec3<f32> {
    let d = textureDimensions(PYR, k - 1u);
    let u = (f32(PIXEL.x) + 0.5) * f32(d.x) / f32(H.width) - 0.5;
    let v = (f32(PIXEL.y) + 0.5) * f32(d.y) / f32(H.height) - 0.5;
    let iu = floor(u);
    let iv = floor(v);
    let fu = u - iu;
    let fv = v - iv;
    let mx = i32(d.x) - 1;
    let my = i32(d.y) - 1;
    let x0 = clamp(i32(iu), 0, mx);
    let x1 = clamp(i32(iu) + 1, 0, mx);
    let y0 = clamp(i32(iv), 0, my);
    let y1 = clamp(i32(iv) + 1, 0, my);
    let p00 = textureLoad(PYR, vec2<i32>(x0, y0), i32(k) - 1).xyz;
    let p10 = textureLoad(PYR, vec2<i32>(x1, y0), i32(k) - 1).xyz;
    let p01 = textureLoad(PYR, vec2<i32>(x0, y1), i32(k) - 1).xyz;
    let p11 = textureLoad(PYR, vec2<i32>(x1, y1), i32(k) - 1).xyz;
    let top = p00 + (p10 - p00) * fu;
    let bot = p01 + (p11 - p01) * fu;
    return top + (bot - top) * fv;
}

fn blur_at(r: f32) -> vec3<f32> {
    let n = H.pyr_levels;
    if (r <= 1.0 || n == 0u) { return SRC_CCT; }
    let t = min(flog2(r), f32(n));
    let k0f = floor(t);
    let f = t - k0f;
    let k0 = u32(k0f);
    var a = SRC_CCT;
    if (k0 > 0u) { a = pyr_sample(k0); }
    if (f == 0.0 || k0 >= n) { return a; }
    let b = pyr_sample(k0 + 1u);
    return a + (b - a) * f;
}

// ---- photo controls (mirror facet_core::photo) ------------------------------

fn hash3(x: u32, y: u32, s: u32) -> u32 {
    var h = (x * 0x8da6b343u) ^ (y * 0xd8163841u) ^ (s * 0xcb1ab31fu);
    h = h ^ (h >> 15u);
    h = h * 0x2c1b3c6du;
    h = h ^ (h >> 12u);
    h = h * 0x297a2d39u;
    h = h ^ (h >> 15u);
    return h;
}

fn rand3(x: u32, y: u32, s: u32) -> f32 {
    return f32(hash3(x, y, s) >> 8u) * (2.0 / 16777216.0) - 1.0;
}

fn value_noise(gx: f32, gy: f32, seed: u32) -> f32 {
    let fx = floor(gx);
    let fy = floor(gy);
    let ix = u32(fx);
    let iy = u32(fy);
    let tx = gx - fx;
    let ty = gy - fy;
    let sx = tx * tx * (3.0 - 2.0 * tx);
    let sy = ty * ty * (3.0 - 2.0 * ty);
    let a = rand3(ix, iy, seed);
    let b = rand3(ix + 1u, iy, seed);
    let c = rand3(ix, iy + 1u, seed);
    let d = rand3(ix + 1u, iy + 1u, seed);
    let top = a + (b - a) * sx;
    let bot = c + (d - c) * sx;
    return top + (bot - top) * sy;
}

const STOP: f32 = 0.05707763;

fn op_photo(o: u32, xin: vec3<f32>, pos: vec2<f32>) -> vec3<f32> {
    let w = v3_at(o + 13u);
    var x = xin;
    let l = dot3(x, w);
    let ws = 1.0 - soft_step(0.15, 0.45, l);
    let wh = soft_step(0.38, 0.65, l);
    let ww = soft_step(0.5, 0.8, l);
    let wb = 1.0 - soft_step(0.0, 0.3, l);
    x = x + vec3<f32>(STOP * (1.5 * (P[o + 1u] * ws + P[o] * wh) + P[o + 2u] * ww + P[o + 3u] * wb));
    let h = f32(H.height);
    if (P[o + 4u] != 0.0) {
        let d = dot3(SRC_CCT, w) - dot3(blur_at(0.02 * h), w);
        let u = clamp((dot3(x, w) - 0.1) / 0.7, 0.0, 1.0);
        x = x + vec3<f32>(P[o + 4u] * 0.8 * d * (4.0 * u * (1.0 - u)));
    }
    if (P[o + 5u] != 0.0) {
        let d = dot3(SRC_CCT, w) - dot3(blur_at(0.0025 * h), w);
        x = x + vec3<f32>(P[o + 5u] * d);
    }
    if (P[o + 6u] != 0.0) {
        let b = blur_at(0.05 * h);
        let dark = clamp(min(min(acescct_decode(b.x), acescct_decode(b.y)), acescct_decode(b.z)), 0.0, 0.95);
        let hz = P[o + 6u] * 0.8 * dark;
        let lin = cct3_decode(x);
        x = cct3_encode(max(lin - vec3<f32>(hz), lin * 0.1) / (1.0 - hz));
    }
    if (P[o + 7u] != 0.0) {
        let a = x.x - 0.5 * (x.y + x.z);
        let b = SQRT3_2 * (x.y - x.z);
        let sat = sqrt(a * a + b * b);
        var g: f32;
        if (P[o + 7u] > 0.0) { g = 1.0 + P[o + 7u] * (1.0 - soft_step(0.0, 0.3, sat)); } else { g = 1.0 + P[o + 7u]; }
        let l2 = dot3(x, w);
        x = vec3<f32>(l2) + (x - vec3<f32>(l2)) * g;
    }
    if (P[o + 8u] != 0.0) {
        let q = vec2<f32>((pos.x - 0.5) * 2.0, (pos.y - 0.5) * 2.0);
        let d = sqrt(q.x * q.x + q.y * q.y) * 0.70710677;
        x = x + vec3<f32>(P[o + 8u] * 2.0 * STOP * soft_step(P[o + 9u], P[o + 9u] + P[o + 10u], d));
    }
    if (P[o + 11u] > 0.0) {
        let n = value_noise((f32(PIXEL.x) + 0.5) * P[o + 12u], (f32(PIXEL.y) + 0.5) * P[o + 12u], H.frame);
        let t = clamp(dot3(x, w), 0.0, 1.0);
        x = x + vec3<f32>(P[o + 11u] * 0.05 * n * (0.3 + 2.8 * t * (1.0 - t)));
    }
    return x;
}

// ---- masks (mirror facet_core::mask) -----------------------------------------

fn soft_step(lo: f32, hi: f32, x: f32) -> f32 {
    if (hi <= lo) {
        if (x >= lo) { return 1.0; }
        return 0.0;
    }
    let t = clamp((x - lo) / (hi - lo), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn band(v: f32, lo: f32, hi: f32, soft: f32) -> f32 {
    return soft_step(lo - soft, lo, v) * (1.0 - soft_step(hi, hi + soft, v));
}

fn qualifier(o: u32, x: vec3<f32>) -> f32 {
    let a = x.x - 0.5 * (x.y + x.z);
    let b = SQRT3_2 * (x.y - x.z);
    var k = 1.0;
    if (P[o] != 0.0) {
        let h = hue_of(a, b) - P[o + 1u] + 0.5;
        let d = abs(h - floor(h) - 0.5);
        k = k * (1.0 - soft_step(P[o + 2u], P[o + 2u] + P[o + 3u], d));
    }
    if (P[o + 4u] != 0.0) {
        k = k * band(sqrt(a * a + b * b), P[o + 5u], P[o + 6u], P[o + 7u]);
    }
    if (P[o + 8u] != 0.0) {
        k = k * band(dot3(x, v3_at(o + 14u)), P[o + 9u], P[o + 10u], P[o + 11u]);
    }
    let range = max(1.0 - P[o + 13u] - P[o + 12u], 1e-4);
    return clamp((k - P[o + 12u]) / range, 0.0, 1.0);
}

fn to_local(p: vec2<f32>, o: u32, aspect: f32) -> vec2<f32> {
    let d = vec2<f32>(p.x - P[o] * aspect, p.y - P[o + 1u]);
    let c = P[o + 4u];
    let s = P[o + 5u];
    return vec2<f32>(d.x * c + d.y * s, -d.x * s + d.y * c);
}

fn window_distance(kind: u32, o: u32, pos: vec2<f32>, aspect: f32) -> f32 {
    let p = vec2<f32>(pos.x * aspect, pos.y);
    switch kind {
        case 2u: {
            let q = to_local(p, o, aspect);
            let r = vec2<f32>(P[o + 2u], P[o + 3u]);
            let k0 = sqrt((q.x / r.x) * (q.x / r.x) + (q.y / r.y) * (q.y / r.y));
            let k1 = sqrt((q.x / (r.x * r.x)) * (q.x / (r.x * r.x)) + (q.y / (r.y * r.y)) * (q.y / (r.y * r.y)));
            if (k1 < 1e-12) { return -min(r.x, r.y); }
            return k0 * (k0 - 1.0) / k1;
        }
        case 3u: {
            let q = to_local(p, o, aspect);
            let b = vec2<f32>(P[o + 2u], P[o + 3u]);
            let rr = P[o + 6u] * min(b.x, b.y);
            let qa = vec2<f32>(abs(q.x) - b.x + rr, abs(q.y) - b.y + rr);
            let outside = sqrt(max(qa.x, 0.0) * max(qa.x, 0.0) + max(qa.y, 0.0) * max(qa.y, 0.0));
            return outside + min(max(qa.x, qa.y), 0.0) - rr;
        }
        case 4u: {
            let n = u32(P[o]);
            if (n < 3u) { return 1.0; }
            let v0 = vec2<f32>(P[o + 1u] * aspect, P[o + 2u]);
            var d = (p.x - v0.x) * (p.x - v0.x) + (p.y - v0.y) * (p.y - v0.y);
            var s = 1.0;
            var j = n - 1u;
            for (var i = 0u; i < n; i = i + 1u) {
                let vi = vec2<f32>(P[o + 1u + 2u * i] * aspect, P[o + 2u + 2u * i]);
                let vj = vec2<f32>(P[o + 1u + 2u * j] * aspect, P[o + 2u + 2u * j]);
                let e = vj - vi;
                let w = p - vi;
                let t = clamp((w.x * e.x + w.y * e.y) / max(e.x * e.x + e.y * e.y, 1e-12), 0.0, 1.0);
                let bb = vec2<f32>(w.x - e.x * t, w.y - e.y * t);
                d = min(d, bb.x * bb.x + bb.y * bb.y);
                let c1 = p.y >= vi.y;
                let c2 = p.y < vj.y;
                let c3 = e.x * w.y > e.y * w.x;
                if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) { s = -s; }
                j = i;
            }
            return s * sqrt(d);
        }
        default: {
            return -((p.x - P[o] * aspect) * P[o + 2u] + (p.y - P[o + 1u]) * P[o + 3u]);
        }
    }
}

fn qualifier_input(o: u32, x: vec3<f32>) -> vec3<f32> {
    let dn = P[o + 17u];
    if (dn <= 0.0) { return x; }
    let b = blur_at(dn * f32(H.height) / 1080.0);
    return x - (SRC_CCT - b);
}

// Mirrors facet_core::matte::Mattes::sample (exact loads, same order).
fn smart_sample(layer: u32, pos: vec2<f32>) -> f32 {
    let size = vec2<i32>(textureDimensions(SMART));
    let f = pos * vec2<f32>(size) - 0.5;
    let p0 = floor(f);
    let t = f - p0;
    let i = vec2<i32>(p0);
    let hi = size - vec2<i32>(1, 1);
    let a = textureLoad(SMART, clamp(i, vec2<i32>(0, 0), hi), i32(layer), 0).r;
    let b = textureLoad(SMART, clamp(i + vec2<i32>(1, 0), vec2<i32>(0, 0), hi), i32(layer), 0).r;
    let c = textureLoad(SMART, clamp(i + vec2<i32>(0, 1), vec2<i32>(0, 0), hi), i32(layer), 0).r;
    let d = textureLoad(SMART, clamp(i + vec2<i32>(1, 1), vec2<i32>(0, 0), hi), i32(layer), 0).r;
    let top = a + (b - a) * t.x;
    let bottom = c + (d - c) * t.x;
    return top + (bottom - top) * t.y;
}

// Mirrors facet_core::mask::smart_value. Params [layer, inverted, low, high].
fn smart_value(o: u32, pos: vec2<f32>) -> f32 {
    let layer = u32(P[o]);
    if ((H.smart & (1u << layer)) == 0u) { return 0.0; }
    var v = smart_sample(layer, pos);
    if (P[o + 1u] != 0.0) { v = 1.0 - v; }
    return soft_step(P[o + 2u], P[o + 3u], v);
}

fn mask_value(o: u32, x: vec3<f32>, pos: vec2<f32>, aspect: f32) -> f32 {
    let n = u32(P[o]);
    var c = o + 2u;
    var m = 0.0;
    if (n > 0u && P[c + 1u] != 0.0) { m = 1.0; }
    for (var i = 0u; i < n; i = i + 1u) {
        let kind = u32(P[c]);
        let body = c + 4u;
        var v: f32;
        if (kind == 1u) {
            v = qualifier(body, qualifier_input(body, x));
        } else if (kind == 6u) {
            v = smart_value(body, pos);
        } else {
            v = 1.0 - soft_step(-P[body], P[body + 1u], window_distance(kind, body + 2u, pos, aspect));
        }
        if (P[c + 2u] != 0.0) { v = 1.0 - v; }
        let combine = u32(P[c + 1u]);
        if (combine == 0u) { m = max(m, v); }
        else if (combine == 1u) { m = m * (1.0 - v); }
        else { m = min(m, v); }
        c = body + u32(P[c + 3u]);
    }
    if (P[o + 1u] != 0.0) { m = 1.0 - m; }
    return m;
}

var<private> MATTE: f32 = 1.0;

// ---- Skin (mirrors facet_core::skin) --------------------------------------

fn m3_at(o: u32, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot3(v3_at(o), v), dot3(v3_at(o + 3u), v), dot3(v3_at(o + 6u), v));
}

fn cct_to_lab(x: vec3<f32>, to_lms: u32) -> vec3<f32> {
    let lms = m3_at(to_lms, cct3_decode(x));
    let c = vec3<f32>(spow(lms.x, 1.0 / 3.0), spow(lms.y, 1.0 / 3.0), spow(lms.z, 1.0 / 3.0));
    return vec3<f32>(
        0.21045426 * c.x + 0.7936178 * c.y - 0.004072047 * c.z,
        1.9779985 * c.x - 2.4285922 * c.y + 0.4505937 * c.z,
        0.025904037 * c.x + 0.78277177 * c.y - 0.80867577 * c.z);
}

fn lab_to_cct(lab: vec3<f32>, from_lms: u32) -> vec3<f32> {
    let l = lab.x + 0.39633778 * lab.y + 0.21580376 * lab.z;
    let m = lab.x - 0.105561346 * lab.y - 0.06385417 * lab.z;
    let s = lab.x - 0.08948418 * lab.y - 1.2914855 * lab.z;
    return cct3_encode(m3_at(from_lms, vec3<f32>(l * l * l, m * m * m, s * s * s)));
}

const SKIN_HUE_CENTRE: f32 = 68.0;
const SKIN_HUE_HALF: f32 = 34.0;
const SKIN_HUE_SOFT: f32 = 16.0;
const DEG: f32 = 57.29577951308232;

fn skin_matte(lab: vec3<f32>) -> f32 {
    let c = sqrt(lab.y * lab.y + lab.z * lab.z);
    let h = atan2(lab.z, lab.y) * DEG;
    var d = abs(h - SKIN_HUE_CENTRE);
    if (d > 180.0) { d = 360.0 - d; }
    let mh = 1.0 - soft_step(SKIN_HUE_HALF, SKIN_HUE_HALF + SKIN_HUE_SOFT, d);
    let k = clamp(lab.x / 0.3, 0.1, 1.0);
    let mc = soft_step(0.0015 * k, 0.004 * k, c) * (1.0 - soft_step(0.17, 0.25, c));
    let ml = soft_step(0.01, 0.04, lab.x);
    return soft_step(0.0, 0.7, mh * mc * ml);
}

// Mirrors skin::denoised: the layer input minus the source's fine detail.
fn skin_denoised(x: vec3<f32>) -> vec3<f32> {
    return x - (SRC_CCT - blur_at(8.0 * f32(H.height) / 1080.0));
}

fn hue_delta(h0: f32, h1: f32) -> f32 {
    var d = h1 - h0;
    if (d > 180.0) { d = d - 360.0; }
    if (d < -180.0) { d = d + 360.0; }
    return d;
}

fn op_skin(o: u32, x: vec3<f32>) -> vec3<f32> {
    let m = skin_matte(cct_to_lab(skin_denoised(x), o + 4u));
    if (m == 0.0) { return x; }
    let lab = cct_to_lab(x, o + 4u);
    var l = lab.x;
    var a = lab.y;
    var b = lab.z;
    let shadow = 1.0 - soft_step(0.15, 0.55, l);
    let ash = P[o + 3u] * m * shadow;
    let g = 1.0 + 0.8 * ash;
    let hr = SKIN_HUE_CENTRE / DEG;
    a = a * g + 0.012 * ash * cos(hr);
    b = b * g + 0.012 * ash * sin(hr);
    let gain = max(1.0 + 0.5 * P[o] * m, 0.0);
    let w = P[o + 1u];
    let goal = select(38.0, 78.0, w >= 0.0);
    let d = clamp(hue_delta(atan2(lab.z, lab.y) * DEG, goal), -12.0, 12.0);
    let ang = d * abs(w) * m / DEG;
    let s = sin(ang);
    let c = cos(ang);
    let a2 = (a * c - b * s) * gain;
    let b2 = (a * s + b * c) * gain;
    l = l + 0.06 * P[o + 2u] * m;
    return lab_to_cct(vec3<f32>(l, a2, b2), o + 13u);
}

fn op_skin_protect(o: u32, y: vec3<f32>, x: vec3<f32>) -> vec3<f32> {
    let t = P[o] * skin_matte(cct_to_lab(skin_denoised(x), o + 1u));
    if (t == 0.0) { return y; }
    let lx = cct_to_lab(x, o + 1u);
    let ly = cct_to_lab(y, o + 1u);
    return lab_to_cct(vec3<f32>(ly.x, ly.y + (lx.y - ly.y) * t, ly.z + (lx.z - ly.z) * t), o + 10u);
}

// Mirrors facet_core::cpu::blend (codes: BlendMode::code).
fn blend(mode: u32, base: vec3<f32>, top: vec3<f32>, luma: vec3<f32>) -> vec3<f32> {
    let b = cct3_decode(base);
    let t = cct3_decode(top);
    switch mode {
        case 1u: { return cct3_encode(b + t); }
        case 2u: { return cct3_encode(b * t); }
        case 3u: { return cct3_encode(b + t - clamp(b, vec3<f32>(0.0), vec3<f32>(1.0)) * clamp(t, vec3<f32>(0.0), vec3<f32>(1.0))); }
        case 4u: { return max(base, top); }
        case 5u: { return min(base, top); }
        case 6u: { return top + vec3<f32>(dot3(base, luma) - dot3(top, luma)); }
        case 7u: { return base + vec3<f32>(dot3(top, luma) - dot3(base, luma)); }
        default: { return top; }
    }
}

fn grade(cct: vec3<f32>, pos: vec2<f32>, aspect: f32) -> vec3<f32> {
    var x = cct;
    var layer_in = cct;
    var layer_index = 0u;
    for (var i = 0u; i < H.op_count; i = i + 1u) {
        let op = OPS[i];
        switch op.x {
            case 1u: { layer_in = x; }
            case 2u: {
                var t = P[op.y];
                var m = 1.0;
                if (P[op.y + 5u] != 0.0) {
                    m = mask_value(op.y + 6u, layer_in, pos, aspect);
                    t = t * m;
                }
                if (layer_index == H.matte_layer) { MATTE = m; }
                layer_index = layer_index + 1u;
                let luma = vec3<f32>(P[op.y + 2u], P[op.y + 3u], P[op.y + 4u]);
                x = layer_in + (blend(u32(P[op.y + 1u]), layer_in, x, luma) - layer_in) * t;
            }
            case 3u: { x = op_primaries(op.y, x); }
            case 4u: { x = op_curves(op.y, x); }
            case 5u: { x = op_hue_curves(op.y, x); }
            case 6u: { x = op_lut(op.y, x); }
            case 7u: { x = op_photo(op.y, x, pos); }
            case 8u: { x = op_skin(op.y, x); }
            case 9u: { x = op_skin_protect(op.y, x, layer_in); }
            default: {}
        }
    }
    return x;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= H.width || gid.y >= H.height) { return; }
    let px = vec2<i32>(gid.xy);
    let code = vec3<f32>(textureLoad(SRC, px, 0).xyz);
    let s = mat_apply(H.dec_m0, H.dec_m1, H.dec_m2, code * H.dec_scale.xyz + H.dec_offset.xyz);
    let cct = input_stage(s);
    PIXEL = gid.xy;
    SRC_CCT = cct;
    let pos = vec2<f32>((f32(gid.x) + 0.5) / f32(H.width), (f32(gid.y) + 0.5) / f32(H.height));
    let aspect = f32(H.width) / f32(H.height);
    var graded = cct;
    if ((H.flags & 4u) == 0u) { graded = grade(cct, pos, aspect); }
    var out: vec3<f32>;
    if ((H.flags & 2u) != 0u) { out = graded; } else { out = output_stage(graded); }
    textureStore(OUT, px, vec4<f32>(out, 1.0));
    var disp = out;
    if ((H.flags & 1u) != 0u || i32(gid.x) < H.wipe_x) { disp = output_stage(cct); }
    if ((H.flags & 2u) == 0u) { disp = preview(disp); }
    if (H.matte_layer != 0xffffffffu) { disp = vec3<f32>(MATTE); }
    textureStore(DISP, px, vec4<f32>(clamp(disp, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}

// ---- pyramid build passes ----------------------------------------------------

fn source_cct(p: vec2<i32>) -> vec3<f32> {
    let code = vec3<f32>(textureLoad(SRC, p, 0).xyz);
    let s = mat_apply(H.dec_m0, H.dec_m1, H.dec_m2, code * H.dec_scale.xyz + H.dec_offset.xyz);
    return input_stage(s);
}

@compute @workgroup_size(16, 16)
fn pyr_first(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = textureDimensions(POUT);
    if (gid.x >= d.x || gid.y >= d.y) { return; }
    let mx = i32(H.width) - 1;
    let my = i32(H.height) - 1;
    let x0 = min(2 * i32(gid.x), mx);
    let x1 = min(2 * i32(gid.x) + 1, mx);
    let y0 = min(2 * i32(gid.y), my);
    let y1 = min(2 * i32(gid.y) + 1, my);
    let v = ((source_cct(vec2<i32>(x0, y0)) + source_cct(vec2<i32>(x1, y0))) + (source_cct(vec2<i32>(x0, y1)) + source_cct(vec2<i32>(x1, y1)))) * 0.25;
    textureStore(POUT, vec2<i32>(gid.xy), vec4<f32>(v, 1.0));
}

fn pin_at(x: i32, y: i32) -> vec3<f32> {
    let d = vec2<i32>(textureDimensions(PIN));
    return textureLoad(PIN, vec2<i32>(clamp(x, 0, d.x - 1), clamp(y, 0, d.y - 1)), 0).xyz;
}

@compute @workgroup_size(16, 16)
fn pyr_down(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = textureDimensions(POUT);
    if (gid.x >= d.x || gid.y >= d.y) { return; }
    let x = 2 * i32(gid.x);
    let y = 2 * i32(gid.y);
    let v = ((pin_at(x, y) + pin_at(x + 1, y)) + (pin_at(x, y + 1) + pin_at(x + 1, y + 1))) * 0.25;
    textureStore(POUT, vec2<i32>(gid.xy), vec4<f32>(v, 1.0));
}

fn tap5(m2: vec3<f32>, m1: vec3<f32>, c: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>) -> vec3<f32> {
    return (m2 + p2) * 0.0625 + (m1 + p1) * 0.25 + c * 0.375;
}

@compute @workgroup_size(16, 16)
fn pyr_blur_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = textureDimensions(POUT);
    if (gid.x >= d.x || gid.y >= d.y) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let v = tap5(pin_at(x - 2, y), pin_at(x - 1, y), pin_at(x, y), pin_at(x + 1, y), pin_at(x + 2, y));
    textureStore(POUT, vec2<i32>(gid.xy), vec4<f32>(v, 1.0));
}

@compute @workgroup_size(16, 16)
fn pyr_blur_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = textureDimensions(POUT);
    if (gid.x >= d.x || gid.y >= d.y) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let v = tap5(pin_at(x, y - 2), pin_at(x, y - 1), pin_at(x, y), pin_at(x, y + 1), pin_at(x, y + 2));
    textureStore(POUT, vec2<i32>(gid.xy), vec4<f32>(v, 1.0));
}

// ---- geometry resample (mirror facet_core::geometry) -------------------------
// P[0..24]: affine (6), centre (2), norm, distortion (5), tca red (3),
// tca blue (3), vignetting (3), vignetting scale. Writes linear AP1.

fn signal_px(x: u32, y: u32) -> vec3<f32> {
    let code = vec3<f32>(textureLoad(SRC, vec2<i32>(i32(x), i32(y)), 0).xyz);
    return mat_apply(H.dec_m0, H.dec_m1, H.dec_m2, code * H.dec_scale.xyz + H.dec_offset.xyz);
}

fn clamp_index(i: f32, n: u32) -> u32 {
    return min(u32(max(i, 0.0)), n - 1u);
}

fn bilinear_ch(p: vec2<f32>, c: u32) -> f32 {
    let u = p.x - 0.5;
    let v = p.y - 0.5;
    let iu = floor(u);
    let iv = floor(v);
    let fu = u - iu;
    let fv = v - iv;
    let x0 = clamp_index(iu, H.width);
    let x1 = clamp_index(iu + 1.0, H.width);
    let y0 = clamp_index(iv, H.height);
    let y1 = clamp_index(iv + 1.0, H.height);
    let p00 = signal_px(x0, y0)[c];
    let p10 = signal_px(x1, y0)[c];
    let p01 = signal_px(x0, y1)[c];
    let p11 = signal_px(x1, y1)[c];
    let top = p00 + (p10 - p00) * fu;
    let bot = p01 + (p11 - p01) * fu;
    return top + (bot - top) * fv;
}

fn poly5(o: u32, r: f32) -> f32 {
    return (((P[o + 4u] * r + P[o + 3u]) * r + P[o + 2u]) * r + P[o + 1u]) * r + P[o];
}

fn poly3(o: u32, r: f32) -> f32 {
    return (P[o + 2u] * r + P[o + 1u]) * r + P[o];
}

@compute @workgroup_size(16, 16)
fn resample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = textureDimensions(POUT);
    if (gid.x >= d.x || gid.y >= d.y) { return; }
    let px = f32(gid.x) + 0.5;
    let py = f32(gid.y) + 0.5;
    let sx = P[0] * px + P[1] * py + P[2];
    let sy = P[3] * px + P[4] * py + P[5];
    let norm = P[8];
    let nx = (sx - P[6]) * norm;
    let ny = (sy - P[7]) * norm;
    let r = sqrt(nx * nx + ny * ny);
    let fd = poly5(9u, r);
    let gx = nx * fd;
    let gy = ny * fd;
    let rd = r * fd;
    let fr = poly3(14u, rd);
    let fb = poly3(17u, rd);
    let pr = vec2<f32>(gx * fr / norm + P[6], gy * fr / norm + P[7]);
    let pg = vec2<f32>(gx / norm + P[6], gy / norm + P[7]);
    let pb = vec2<f32>(gx * fb / norm + P[6], gy * fb / norm + P[7]);
    let s = vec3<f32>(bilinear_ch(pr, 0u), bilinear_ch(pg, 1u), bilinear_ch(pb, 2u));
    let rv = rd * P[23];
    let r2 = rv * rv;
    let v = 1.0 + r2 * (P[20] + r2 * (P[21] + r2 * P[22]));
    let gain = 1.0 / max(v, 0.05);
    textureStore(POUT, vec2<i32>(gid.xy), vec4<f32>(input_linear(s) * gain, 1.0));
}
