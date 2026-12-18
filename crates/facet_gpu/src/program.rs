//! Flattens a prepared pipeline into GPU buffers.
//!
//! The shader is a small interpreter: `ops` is a list of (opcode, offset)
//! pairs and `params` a flat f32 array that holds every parameter, curve knot
//! and LUT entry. The same prepared f32 values drive the CPU reference, so the
//! two can only differ by float rounding inside the formulas.

use bytemuck::{Pod, Zeroable};
use facet_colour::{InputStage, OutputStage};
use facet_core::cpu::{PreparedOp, PreparedPrimaries};
use facet_core::curve::Spline;
use facet_core::frame::SignalDecode;
use facet_core::grade::LutSpace;
use facet_core::lut::LutKind;
use facet_core::math::M3;
use facet_core::PreparedGrade;

pub const OP_LAYER_BEGIN: u32 = 1;
pub const OP_LAYER_END: u32 = 2;
pub const OP_PRIMARIES: u32 = 3;
pub const OP_CURVES: u32 = 4;
pub const OP_HUE_CURVES: u32 = 5;
pub const OP_LUT: u32 = 6;
pub const OP_PHOTO: u32 = 7;
pub const OP_SKIN: u32 = 8;
/// Skin Protect of the current layer: params [strength, to_lms (9), from_lms (9)].
pub const OP_SKIN_PROTECT: u32 = 9;

/// `in_curve` value meaning: sample the input table at `in_table` in params.
pub const CURVE_TABLE: u32 = 11;

/// Display shows the ungraded image everywhere.
pub const FLAG_BEFORE: u32 = 1;
/// Output texture holds graded ACEScct instead of display values (tests, LUT bake).
pub const FLAG_WORKING_OUTPUT: u32 = 2;
/// Skip the grade entirely (ungraded output).
pub const FLAG_BYPASS: u32 = 4;

/// Uniform header. Layout matches `Header` in grade.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Header {
    pub dec_m: [f32; 12],
    pub dec_scale: [f32; 4],
    pub dec_offset: [f32; 4],
    pub in_m: [f32; 12],
    pub out_m: [f32; 12],
    pub width: u32,
    pub height: u32,
    pub in_curve: u32,
    pub out_curve: u32,
    pub op_count: u32,
    pub in_uses_cv: u32,
    pub wipe_x: i32,
    pub flags: u32,
    /// Params offset of the input table: n, then 3 * n samples.
    pub in_table: u32,
    /// Index of the layer whose mask the display shows (matte view), or NO_MATTE.
    pub matte_layer: u32,
    /// Blur pyramid levels bound (0: none).
    pub pyr_levels: u32,
    /// Frame number within the clip (seeds grain).
    pub frame: u32,
    /// Params offset of the output LUT (a display transform), 0 for none.
    pub out_lut: u32,
    /// Linear light clip before the output curve (the mastering peak).
    pub out_peak: f32,
    /// 1: the display texture shows an SDR preview of HDR output (`disp_m`).
    pub preview: u32,
    /// Bit per smart matte layer present this frame (set by the engine).
    pub smart: u32,
    /// Output gamut to Rec.709, for the preview.
    pub disp_m: [f32; 12],
}

pub const NO_MATTE: u32 = u32::MAX;

/// The parts of a render that depend on the grade (not on the frame).
#[derive(Clone, Debug)]
pub struct Program {
    pub input: InputStage,
    pub output: OutputStage,
    pub ops: Vec<[u32; 2]>,
    pub params: Vec<f32>,
    in_table: u32,
    out_lut: u32,
    /// The grade reads the blur pyramid (the engine builds it each frame).
    pub needs_pyramid: bool,
}

impl Program {
    pub fn new(input: &InputStage, grade: &PreparedGrade, output: &OutputStage) -> Program {
        let mut ops = Vec::new();
        let mut params: Vec<f32> = Vec::new();
        for layer in &grade.layers {
            ops.push([OP_LAYER_BEGIN, 0]);
            for op in &layer.ops {
                let off = params.len() as u32;
                match op {
                    PreparedOp::Primaries(p) => {
                        push_primaries(&mut params, p);
                        ops.push([OP_PRIMARIES, off]);
                    }
                    PreparedOp::Curves(c) => {
                        push_spline(&mut params, &c.master);
                        for s in &c.channels {
                            push_spline(&mut params, s);
                        }
                        ops.push([OP_CURVES, off]);
                    }
                    PreparedOp::HueCurves(h) => {
                        params.extend_from_slice(&h.luma);
                        push_spline(&mut params, &h.hue_vs_hue);
                        push_spline(&mut params, &h.hue_vs_sat);
                        push_spline(&mut params, &h.luma_vs_sat);
                        push_spline(&mut params, &h.sat_vs_sat);
                        ops.push([OP_HUE_CURVES, off]);
                    }
                    PreparedOp::Lut(l) => {
                        let kind = match l.lut.kind {
                            LutKind::OneD => 1.0,
                            LutKind::ThreeD => 3.0,
                        };
                        let space = match l.space {
                            LutSpace::Working | LutSpace::Display => 0.0,
                            LutSpace::Rec709 => 1.0,
                        };
                        push_lut(&mut params, &l.lut, kind, space, &l.to_display, &l.from_display);
                        ops.push([OP_LUT, off]);
                    }
                    PreparedOp::Photo(ph) => {
                        params.extend_from_slice(&ph.p);
                        params.extend_from_slice(&ph.luma);
                        ops.push([OP_PHOTO, off]);
                    }
                    PreparedOp::Skin(k) => {
                        params.extend_from_slice(&k.p);
                        params.extend(k.to_lms.0.iter().flatten());
                        params.extend(k.from_lms.0.iter().flatten());
                        ops.push([OP_SKIN, off]);
                    }
                }
            }
            if let Some(p) = &layer.protect {
                let off = params.len() as u32;
                params.push(p.strength);
                params.extend(p.to_lms.0.iter().flatten());
                params.extend(p.from_lms.0.iter().flatten());
                ops.push([OP_SKIN_PROTECT, off]);
            }
            // Layer end: opacity, blend mode, AP1 luma (Color and Luminosity),
            // then the mask flag and mask.
            let off = params.len() as u32;
            params.push(layer.opacity);
            params.push(layer.blend.code() as f32);
            params.extend(facet_core::gamut::ap1_luma());
            match &layer.mask {
                Some(m) => {
                    params.push(1.0);
                    push_mask(&mut params, m);
                }
                None => params.push(0.0),
            }
            ops.push([OP_LAYER_END, off]);
        }
        let in_table = match &input.table {
            Some(t) => {
                let off = params.len() as u32;
                params.push(t.n as f32);
                params.extend_from_slice(&t.data);
                off
            }
            None => 0,
        };
        // Never at offset 0: the params start with the first layer.
        let out_lut = match &output.lut {
            Some(l) => {
                let off = params.len().max(1) as u32;
                params.resize(off as usize, 0.0);
                let kind = if l.kind == LutKind::OneD { 1.0 } else { 3.0 };
                push_lut(&mut params, l, kind, 0.0, &M3::IDENTITY, &M3::IDENTITY);
                off
            }
            None => 0,
        };
        Program { input: input.clone(), output: output.clone(), ops, params, in_table, out_lut, needs_pyramid: grade.needs_pyramid() }
    }

    pub fn header(&self, width: u32, height: u32, decode: &SignalDecode, wipe_x: i32, flags: u32) -> Header {
        let v4 = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
        Header {
            dec_m: decode.matrix.to_padded_rows(),
            dec_scale: v4(decode.scale, 0.0),
            dec_offset: v4(decode.offset, 0.0),
            in_m: self.input.to_ap1.to_padded_rows(),
            out_m: self.output.from_ap1.to_padded_rows(),
            width,
            height,
            in_curve: if self.input.table.is_some() { CURVE_TABLE } else { self.input.curve.id() },
            out_curve: self.output.curve.id(),
            op_count: self.ops.len() as u32,
            in_uses_cv: (self.input.table.is_none() && self.input.curve.uses_code_values()) as u32,
            wipe_x,
            flags,
            in_table: self.in_table,
            matte_layer: NO_MATTE,
            pyr_levels: if self.needs_pyramid { facet_core::pyramid::level_count(width, height) } else { 0 },
            frame: 0,
            out_lut: self.out_lut,
            out_peak: self.output.peak,
            preview: self.output.preview.is_some() as u32,
            smart: 0,
            disp_m: self.output.preview.unwrap_or(M3::IDENTITY).to_padded_rows(),
        }
    }
}

/// LUT layout: [kind, size, space, domain min (3), domain max (3), to display
/// (9), from display (9), data].
fn push_lut(p: &mut Vec<f32>, lut: &facet_core::lut::Lut, kind: f32, space: f32, to_display: &M3, from_display: &M3) {
    p.extend_from_slice(&[kind, lut.size as f32, space]);
    p.extend_from_slice(&lut.domain_min);
    p.extend_from_slice(&lut.domain_max);
    p.extend(to_display.0.iter().flatten());
    p.extend(from_display.0.iter().flatten());
    p.extend_from_slice(&lut.data);
}

/// Mask layout: [count, invert] then per component
/// [kind, combine, invert, len, params(len)]. Kinds: 1 qualifier, 2 ellipse,
/// 3 rectangle, 4 polygon, 5 half plane, 6 smart [layer, inverted, low, high].
fn push_mask(p: &mut Vec<f32>, m: &facet_core::mask::PreparedMask) {
    use facet_core::grade::Combine;
    use facet_core::mask::{PreparedShape, PreparedSource};
    p.extend_from_slice(&[m.components.len() as f32, m.invert as u32 as f32]);
    for c in &m.components {
        let mut body: Vec<f32> = Vec::new();
        let kind = match &c.source {
            PreparedSource::Qualifier(q) => {
                body.extend_from_slice(&q.hue);
                body.extend_from_slice(&q.sat);
                body.extend_from_slice(&q.luma);
                body.extend_from_slice(&[q.clean_black, q.clean_white]);
                body.extend_from_slice(&q.luma_w);
                body.push(q.denoise);
                1.0
            }
            PreparedSource::Smart(sm) => {
                body.extend_from_slice(&[sm.kind.layer() as f32, sm.kind.inverted() as u32 as f32, sm.low, sm.high]);
                6.0
            }
            PreparedSource::Window(w) => {
                body.extend_from_slice(&[w.feather_in, w.feather_out]);
                match &w.shape {
                    PreparedShape::Ellipse { c, r, cs } => {
                        body.extend_from_slice(&[c[0], c[1], r[0], r[1], cs[0], cs[1]]);
                        2.0
                    }
                    PreparedShape::Rect { c, b, cs, round } => {
                        body.extend_from_slice(&[c[0], c[1], b[0], b[1], cs[0], cs[1], *round]);
                        3.0
                    }
                    PreparedShape::Polygon { pts } => {
                        body.push(pts.len() as f32);
                        body.extend(pts.iter().flatten());
                        4.0
                    }
                    PreparedShape::HalfPlane { c, dir } => {
                        body.extend_from_slice(&[c[0], c[1], dir[0], dir[1]]);
                        5.0
                    }
                }
            }
        };
        let combine = match c.combine {
            Combine::Add => 0.0,
            Combine::Subtract => 1.0,
            Combine::Intersect => 2.0,
        };
        p.extend_from_slice(&[kind, combine, c.invert as u32 as f32, body.len() as f32]);
        p.extend(body);
    }
}

fn push_primaries(p: &mut Vec<f32>, pr: &PreparedPrimaries) {
    p.extend(pr.linear.0.iter().flatten()); // 0..9
    p.extend_from_slice(&pr.offset); // 9
    p.extend_from_slice(&pr.lift); // 12
    p.extend_from_slice(&pr.gain); // 15
    p.extend_from_slice(&pr.gamma_exp); // 18
    p.extend_from_slice(&[pr.contrast, pr.pivot, pr.saturation]); // 21
    p.extend_from_slice(&pr.luma); // 24
    p.extend_from_slice(&pr.gamma_toe_slope); // 27
}

/// Layout: n, xs[n], ys[n], ms[n].
fn push_spline(p: &mut Vec<f32>, s: &Spline) {
    p.push(s.xs.len() as f32);
    p.extend_from_slice(&s.xs);
    p.extend_from_slice(&s.ys);
    p.extend_from_slice(&s.ms);
}

/// Floats one spline occupies (the shader computes the same to skip ahead).
pub fn spline_len(s: &Spline) -> usize {
    1 + 3 * s.xs.len()
}
