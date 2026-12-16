// Facet scopes. Accumulation mirrors facet_scopes::cpu exactly.

struct Settings {
    width: u32, height: u32, wave_w: u32, wave_h: u32,
    parade_w: u32, vec_n: u32, hist_n: u32, pad0: u32,
    wave_scale: f32, hist_scale: f32, vec_scale: f32, gain: f32,
    y_row: vec4<f32>, cb_row: vec4<f32>, cr_row: vec4<f32>,
};

@group(0) @binding(0) var<uniform> S: Settings;
@group(0) @binding(1) var SRC: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<atomic<u32>>;
@group(0) @binding(3) var WAVE: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(4) var PARADE: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(5) var VEC: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(6) var HIST: texture_storage_2d<rgba8unorm, write>;

const LO: f32 = -0.0625;

fn vbin(v: f32, scale: f32, n: u32) -> u32 {
    let b = floor((v - LO) * scale);
    if (b < 0.0) { return 0u; }
    if (b >= f32(n)) { return n - 1u; }
    return u32(b);
}

fn cbin(c: f32, scale: f32, n: u32) -> u32 {
    let b = floor((c + 0.5) * scale);
    if (b < 0.0) { return 0u; }
    if (b >= f32(n)) { return n - 1u; }
    return u32(b);
}

// NaN/inf test that survives fast math.
fn finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn parade_off() -> u32 { return S.wave_w * S.wave_h; }
fn vec_off() -> u32 { return parade_off() + 3u * S.parade_w * S.wave_h; }
fn hist_off() -> u32 { return vec_off() + S.vec_n * S.vec_n; }

@compute @workgroup_size(16, 16)
fn accumulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= S.width || gid.y >= S.height) { return; }
    let p = textureLoad(SRC, vec2<i32>(gid.xy), 0);
    let r = p.x;
    let g = p.y;
    let b = p.z;
    if (!(finite(r) && finite(g) && finite(b))) { return; }
    let luma = S.y_row.x * r + S.y_row.y * g + S.y_row.z * b;
    let cb = S.cb_row.x * r + S.cb_row.y * g + S.cb_row.z * b;
    let cr = S.cr_row.x * r + S.cr_row.y * g + S.cr_row.z * b;
    let wc = gid.x * S.wave_w / S.width;
    atomicAdd(&C[vbin(luma, S.wave_scale, S.wave_h) * S.wave_w + wc], 1u);
    let pc = gid.x * S.parade_w / S.width;
    let po = parade_off();
    atomicAdd(&C[po + (0u * S.wave_h + vbin(r, S.wave_scale, S.wave_h)) * S.parade_w + pc], 1u);
    atomicAdd(&C[po + (1u * S.wave_h + vbin(g, S.wave_scale, S.wave_h)) * S.parade_w + pc], 1u);
    atomicAdd(&C[po + (2u * S.wave_h + vbin(b, S.wave_scale, S.wave_h)) * S.parade_w + pc], 1u);
    atomicAdd(&C[vec_off() + cbin(cr, S.vec_scale, S.vec_n) * S.vec_n + cbin(cb, S.vec_scale, S.vec_n)], 1u);
    let ho = hist_off();
    atomicAdd(&C[ho + 0u * S.hist_n + vbin(r, S.hist_scale, S.hist_n)], 1u);
    atomicAdd(&C[ho + 1u * S.hist_n + vbin(g, S.hist_scale, S.hist_n)], 1u);
    atomicAdd(&C[ho + 2u * S.hist_n + vbin(b, S.hist_scale, S.hist_n)], 1u);
    atomicAdd(&C[ho + 3u * S.hist_n + vbin(luma, S.hist_scale, S.hist_n)], 1u);
}

// ---- images -------------------------------------------------------------
// Intensity is 1 - exp(-gain * density): a soft, phosphor like response.

fn glow(count: u32, norm: f32) -> f32 {
    return 1.0 - exp(-S.gain * f32(count) / norm);
}

@compute @workgroup_size(16, 16)
fn render_wave(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= S.wave_w || gid.y >= S.wave_h) { return; }
    let row = S.wave_h - 1u - gid.y;
    let n = atomicLoad(&C[row * S.wave_w + gid.x]);
    let per_col = f32(S.width * S.height) / f32(S.wave_w);
    let i = glow(n, per_col);
    textureStore(WAVE, vec2<i32>(gid.xy), vec4<f32>(i * 0.85, i, i * 0.85, 1.0));
}

@compute @workgroup_size(16, 16)
fn render_parade(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 3u * S.parade_w || gid.y >= S.wave_h) { return; }
    let ch = gid.x / S.parade_w;
    let col = gid.x % S.parade_w;
    let row = S.wave_h - 1u - gid.y;
    let n = atomicLoad(&C[parade_off() + (ch * S.wave_h + row) * S.parade_w + col]);
    let per_col = f32(S.width * S.height) / f32(S.parade_w);
    let i = glow(n, per_col);
    var c = vec3<f32>(0.25 * i);
    c[ch] = i;
    textureStore(PARADE, vec2<i32>(gid.xy), vec4<f32>(c, 1.0));
}

@compute @workgroup_size(16, 16)
fn render_vec(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= S.vec_n || gid.y >= S.vec_n) { return; }
    let crb = S.vec_n - 1u - gid.y;
    let n = atomicLoad(&C[vec_off() + crb * S.vec_n + gid.x]);
    let i = glow(n, f32(S.width * S.height) / f32(S.vec_n * 4u));
    textureStore(VEC, vec2<i32>(gid.xy), vec4<f32>(i * 0.85, i, i * 0.85, 1.0));
}

@compute @workgroup_size(16, 16)
fn render_hist(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = textureDimensions(HIST).y;
    if (gid.x >= S.hist_n || gid.y >= h) { return; }
    let level = f32(h - 1u - gid.y) / f32(h);
    var c = vec3<f32>(0.0);
    for (var ch = 0u; ch < 4u; ch = ch + 1u) {
        var mx = 1u;
        for (var k = 0u; k < S.hist_n; k = k + 1u) {
            mx = max(mx, atomicLoad(&C[hist_off() + ch * S.hist_n + k]));
        }
        let v = f32(atomicLoad(&C[hist_off() + ch * S.hist_n + gid.x])) / f32(mx);
        if (v > level) {
            if (ch == 3u) { c = c + vec3<f32>(0.25); } else { c[ch] = c[ch] + 0.75; }
        }
    }
    textureStore(HIST, vec2<i32>(gid.xy), vec4<f32>(min(c, vec3<f32>(1.0)), 1.0));
}
