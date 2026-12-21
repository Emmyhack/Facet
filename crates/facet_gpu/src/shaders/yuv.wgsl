// Display RGB (the graded output) to limited range Y'CbCr planes, packed two
// 16 bit samples to a u32: Y, then Cb, then Cr, one after another. The same
// arithmetic as facet_io::convert::rgb_to_yuv_planes: clamp to 0..1, the
// matrix, [1 2 1] / 4 co-sited chroma horizontally, a pair average
// vertically, rounded to the nearest code.

struct Params {
    w: u32,
    h: u32,
    sub_x: u32,
    sub_y: u32,
    cw: u32,
    ch: u32,
    pairs: u32,
    // Invocations per row of workgroups (large frames dispatch in 2D).
    row: u32,
    m0: vec4<f32>,
    m1: vec4<f32>,
    m2: vec4<f32>,
    // Code scale (2^(bits - 8)) and the largest code.
    k: f32,
    max_code: f32,
    pad0: f32,
    pad1: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var SRC: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<u32>;

fn rgb(x: i32, y: u32) -> vec3<f32> {
    let c = textureLoad(SRC, vec2<i32>(clamp(x, 0, i32(p.w) - 1), i32(y)), 0).rgb;
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn code(v: f32, offset: f32, range: f32) -> u32 {
    return u32(clamp(floor(offset * p.k + range * p.k * v + 0.5), 0.0, p.max_code));
}

fn chroma(m: vec3<f32>, cx: u32, cy: u32) -> f32 {
    var rows = 1u;
    if (p.sub_y == 1u) {
        rows = 2u;
    }
    var acc = 0.0;
    for (var r = 0u; r < rows; r = r + 1u) {
        var y = cy;
        if (p.sub_y == 1u) {
            y = min(cy * 2u + r, p.h - 1u);
        }
        if (p.sub_x == 0u) {
            acc = acc + dot(m, rgb(i32(cx), y));
        } else {
            let x = i32(cx * 2u);
            acc = acc + 0.25 * dot(m, rgb(x - 1, y)) + 0.5 * dot(m, rgb(x, y)) + 0.25 * dot(m, rgb(x + 1, y));
        }
    }
    return acc / f32(rows);
}

fn sample(i: u32) -> u32 {
    let n = p.w * p.h;
    if (i < n) {
        return code(dot(p.m0.xyz, rgb(i32(i % p.w), i / p.w)), 16.0, 219.0);
    }
    let c = p.cw * p.ch;
    var j = i - n;
    var m = p.m1.xyz;
    if (j >= c) {
        j = j - c;
        m = p.m2.xyz;
    }
    if (j >= c) {
        return 0u; // padding to a whole u32
    }
    return code(chroma(m, j % p.cw, j / p.cw), 128.0, 224.0);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let k = g.x + g.y * p.row;
    if (k >= p.pairs) {
        return;
    }
    OUT[k] = sample(2u * k) | (sample(2u * k + 1u) << 16u);
}
