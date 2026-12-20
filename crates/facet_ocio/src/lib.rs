//! OpenColorIO configs for Facet.
//!
//! Facet grades in ACEScct (AP1) with its own GPU pipeline, so OCIO
//! transforms are baked to LUTs that slot into it:
//!
//! * an input colourspace becomes a LUT from the clip's signal to ACEScct,
//!   applied first (the clip's input stage passes the signal through);
//! * a display/view becomes a LUT from ACEScct to linear display light, the
//!   grade's last layer; Facet's pipeline makes it the output transform (its
//!   curve encodes after interpolation), so it also applies to the before
//!   view.
//!
//! OCIO and Facet meet at the config's ACES interchange space (ACES2065-1).

use facet_colour::OutputTransform;
use facet_core::gamut::{self, AP0, AP1};
use facet_core::lut::{Lut, LutKind};
use facet_core::transfer::{acescct_decode, acescct_encode};
use std::ffi::{c_char, c_int, c_long, CStr, CString};
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum OcioError {
    #[error("OCIO: {0}")]
    Ocio(String),
    #[error("{0}")]
    Other(String),
}

#[repr(C)]
struct Handle {
    _private: [u8; 0],
}

extern "C" {
    fn facet_ocio_load(path: *const c_char, err: *mut c_char, len: c_int) -> *mut Handle;
    fn facet_ocio_free(h: *mut Handle);
    fn facet_ocio_num_spaces(h: *mut Handle) -> c_int;
    fn facet_ocio_space(h: *mut Handle, i: c_int) -> *const c_char;
    fn facet_ocio_space_family(h: *mut Handle, name: *const c_char) -> *const c_char;
    fn facet_ocio_num_displays(h: *mut Handle) -> c_int;
    fn facet_ocio_display(h: *mut Handle, i: c_int) -> *const c_char;
    fn facet_ocio_num_views(h: *mut Handle, display: *const c_char) -> c_int;
    fn facet_ocio_view(h: *mut Handle, display: *const c_char, i: c_int) -> *const c_char;
    fn facet_ocio_role(h: *mut Handle, role: *const c_char) -> *const c_char;
    fn facet_ocio_has_space(h: *mut Handle, name: *const c_char) -> c_int;
    fn facet_ocio_convert(h: *mut Handle, src: *const c_char, dst: *const c_char, rgb: *mut f32, n: c_long, err: *mut c_char, len: c_int) -> c_int;
    fn facet_ocio_display_view(h: *mut Handle, src: *const c_char, display: *const c_char, view: *const c_char, rgb: *mut f32, n: c_long, err: *mut c_char, len: c_int) -> c_int;
}

fn cstr(s: &str) -> Result<CString, OcioError> {
    CString::new(s).map_err(|_| OcioError::Other(format!("{s:?} contains a NUL")))
}

/// Copies a string the shim returned: NULL or NUL-terminated, and valid
/// until the next call on the handle (it lives in the config or the
/// handle's scratch string), so it must be copied before any other call.
fn text(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        // SAFETY: not null, and per the shim contract above, NUL-terminated
        // and alive for the duration of this copy.
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

/// A loaded OCIO config. Not thread safe to share; load one per thread.
pub struct Config {
    h: *mut Handle,
    /// The ACES2065-1 colourspace Facet exchanges pixels through.
    pub reference: String,
}

impl Drop for Config {
    fn drop(&mut self) {
        // SAFETY: `h` came from facet_ocio_load (never null in a Config) and
        // is freed once, here.
        unsafe { facet_ocio_free(self.h) }
    }
}

// SAFETY: the handle owns its OCIO config and scratch string outright, with
// no thread affinity; moving it to another thread is fine. Config is not
// Sync, so two threads never call into one handle at once.
unsafe impl Send for Config {}

/// LUT size: display views turn sharply near the display gamut's edges.
pub const LUT_SIZE: u32 = 65;
/// Input LUT domain: the signal, with room for super blacks and whites.
pub const INPUT_DOMAIN: (f32, f32) = (-0.07, 1.1);
/// Display LUT domain in ACEScct: a little below linear 0 (0.0729) up to
/// linear 222 (1.0), far past any display's white.
pub const DISPLAY_DOMAIN: (f32, f32) = (0.0, 1.0);

impl Config {
    pub fn load(path: &Path) -> Result<Config, OcioError> {
        let p = cstr(&path.to_string_lossy())?;
        let mut err = [0 as c_char; 512];
        // SAFETY: `p` is NUL-terminated and outlives the call; `err` is
        // writable for the length passed (set_err terminates within it).
        let h = unsafe { facet_ocio_load(p.as_ptr(), err.as_mut_ptr(), err.len() as c_int) };
        if h.is_null() {
            return Err(OcioError::Ocio(text(err.as_ptr())));
        }
        let mut c = Config { h, reference: String::new() };
        let role = c.role("aces_interchange");
        c.reference = if !role.is_empty() {
            role
        } else {
            ["ACES2065-1", "ACES - ACES2065-1", "aces2065_1"]
                .iter()
                .find(|n| c.has_space(n))
                .map(|s| s.to_string())
                .ok_or_else(|| OcioError::Other("the config has no aces_interchange role or ACES2065-1 colourspace".into()))?
        };
        Ok(c)
    }

    fn role(&self, role: &str) -> String {
        let Ok(r) = CString::new(role) else { return String::new() };
        // SAFETY: a live handle and a NUL-terminated name; text copies the
        // result before the next call.
        text(unsafe { facet_ocio_role(self.h, r.as_ptr()) })
    }

    pub fn has_space(&self, name: &str) -> bool {
        // SAFETY: a live handle and a NUL-terminated name.
        CString::new(name).map(|n| unsafe { facet_ocio_has_space(self.h, n.as_ptr()) } != 0).unwrap_or(false)
    }

    /// Active scene referred colourspaces as (name, family).
    pub fn spaces(&self) -> Vec<(String, String)> {
        // SAFETY: a live handle, an index below the count the config
        // reports, a NUL-terminated name; text copies each result before
        // the next call. The same holds for the two calls below.
        (0..unsafe { facet_ocio_num_spaces(self.h) })
            .map(|i| {
                // SAFETY: as above.
                let name = text(unsafe { facet_ocio_space(self.h, i) });
                let n = CString::new(name.clone()).unwrap_or_default();
                // SAFETY: as above.
                let family = text(unsafe { facet_ocio_space_family(self.h, n.as_ptr()) });
                (name, family)
            })
            .collect()
    }

    pub fn displays(&self) -> Vec<String> {
        // SAFETY: a live handle and indices below the count it reports; text
        // copies each name before the next call.
        (0..unsafe { facet_ocio_num_displays(self.h) })
            // SAFETY: as above.
            .map(|i| text(unsafe { facet_ocio_display(self.h, i) }))
            .collect()
    }

    pub fn views(&self, display: &str) -> Vec<String> {
        let Ok(d) = CString::new(display) else { return Vec::new() };
        // SAFETY: a live handle, a NUL-terminated display name and indices
        // below the count it reports; text copies each name at once.
        (0..unsafe { facet_ocio_num_views(self.h, d.as_ptr()) })
            // SAFETY: as above.
            .map(|i| text(unsafe { facet_ocio_view(self.h, d.as_ptr(), i) }))
            .collect()
    }

    /// Convert packed RGB in place from `src` to `dst`.
    pub fn convert(&self, src: &str, dst: &str, rgb: &mut [f32]) -> Result<(), OcioError> {
        let (s, d) = (cstr(src)?, cstr(dst)?);
        let mut err = [0 as c_char; 512];
        // SAFETY: NUL-terminated names; `rgb` is writable for the
        // len / 3 whole triples passed; `err` is writable for its length.
        let rc = unsafe { facet_ocio_convert(self.h, s.as_ptr(), d.as_ptr(), rgb.as_mut_ptr(), (rgb.len() / 3) as c_long, err.as_mut_ptr(), err.len() as c_int) };
        if rc != 0 {
            return Err(OcioError::Ocio(text(err.as_ptr())));
        }
        Ok(())
    }

    /// Render packed RGB in `src` in place through a display/view.
    pub fn display_view(&self, src: &str, display: &str, view: &str, rgb: &mut [f32]) -> Result<(), OcioError> {
        let (s, d, v) = (cstr(src)?, cstr(display)?, cstr(view)?);
        let mut err = [0 as c_char; 512];
        // SAFETY: as in convert.
        let rc = unsafe { facet_ocio_display_view(self.h, s.as_ptr(), d.as_ptr(), v.as_ptr(), rgb.as_mut_ptr(), (rgb.len() / 3) as c_long, err.as_mut_ptr(), err.len() as c_int) };
        if rc != 0 {
            return Err(OcioError::Ocio(text(err.as_ptr())));
        }
        Ok(())
    }

    /// A LUT from a clip's signal in colourspace `space` to ACEScct.
    pub fn bake_input(&self, space: &str) -> Result<Lut, OcioError> {
        let (lo, hi) = INPUT_DOMAIN;
        let mut rgb = lattice(LUT_SIZE, lo, hi);
        self.convert(space, &self.reference, &mut rgb)?;
        let to_ap1 = gamut::conversion(&AP0, &AP1).to_f32();
        for p in rgb.chunks_exact_mut(3) {
            let ap1 = to_ap1.apply([p[0], p[1], p[2]]);
            p.copy_from_slice(&ap1.map(acescct_encode));
        }
        Ok(Lut { kind: LutKind::ThreeD, size: LUT_SIZE, domain_min: [lo; 3], domain_max: [hi; 3], title: format!("OCIO input: {space}"), data: rgb })
    }

    /// A display transform LUT: ACEScct in, `display`/`view` as linear light
    /// out (OCIO's code values decoded with `output`'s curve, which encodes
    /// them again after interpolation). Placed as the last layer
    /// (LutSpace::Display), it replaces Facet's output transform. `output`
    /// should be the encoding the display expects.
    pub fn bake_display(&self, display: &str, view: &str, output: OutputTransform) -> Result<Lut, OcioError> {
        let (lo, hi) = DISPLAY_DOMAIN;
        let mut rgb = lattice(LUT_SIZE, lo, hi);
        let to_ap0 = gamut::conversion(&AP1, &AP0).to_f32();
        for p in rgb.chunks_exact_mut(3) {
            let ap0 = to_ap0.apply([acescct_decode(p[0]), acescct_decode(p[1]), acescct_decode(p[2])]);
            p.copy_from_slice(&ap0);
        }
        self.display_view(&self.reference, display, view, &mut rgb)?;
        let curve = output.prepare().curve;
        // Below zero OCIO extends the sRGB curve's linear toe, and a pure
        // power by symmetry; decode the same way so the linear field stays
        // smooth across zero (it is interpolated there).
        let toe = match curve {
            facet_core::transfer::TransferFn::Srgb => Some(1.0 / 12.92),
            _ => None,
        };
        rgb.iter_mut().for_each(|v| {
            *v = match toe {
                Some(k) if *v < 0.0 => *v * k,
                _ => v.signum() * curve.decode(v.abs()),
            }
        });
        Ok(Lut { kind: LutKind::ThreeD, size: LUT_SIZE, domain_min: [lo; 3], domain_max: [hi; 3], title: format!("OCIO display: {display} / {view}"), data: rgb })
    }
}

/// Lattice points, red fastest (the .cube order Facet's LUTs use).
fn lattice(n: u32, lo: f32, hi: f32) -> Vec<f32> {
    let n = n as usize;
    let v = |i: usize| lo + (hi - lo) * i as f32 / (n - 1) as f32;
    let mut out = Vec::with_capacity(n * n * n * 3);
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                out.extend_from_slice(&[v(r), v(g), v(b)]);
            }
        }
    }
    out
}
