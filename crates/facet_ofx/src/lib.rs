//! An OpenFX image effect host: loads .ofx bundles, describes their
//! plugins in the Filter context (or General, with one Source clip), and
//! renders RGBA float frames through them on the CPU.
//!
//! What Facet hosts, the simplest useful set:
//! - Filter / General effects with a Source and an Output clip.
//! - RGBA 32-bit float pixels, full frames (no tiles, no multi-resolution),
//!   render scale 1, one field.
//! - Double, integer, boolean, choice, colour and string parameters, each
//!   with one value (no animation). Other types are listed but not shown.
//! - Property, image effect, parameter, memory, multithread and message
//!   suites.
//! - Metal rendering (OpenFX 1.5: buffers or textures) on macOS, for
//!   plugins that cannot render on the CPU ([`metal`]). No interacts,
//!   OpenGL, CUDA or OpenCL.
//!
//! Facet animates parameters itself: each render sets the values at its
//! frame.
//!
//! TODO: tiles, OpenGL, CUDA and OpenCL render suites, overlays.
//!
//! The suite tables are C (src/shim.c, laid out by the official OpenFX
//! headers in openfx/include); their functions are Rust (host.rs).

pub mod effects;
pub mod host;
pub mod metal;

use host::{Buffer, Clip, Effect, Param, PropSet, Value};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

extern "C" {
    fn facet_fetch_suite(host: *mut c_void, name: *const c_char, version: c_int) -> *const c_void;
}

#[repr(C)]
struct OfxHost {
    host: *mut c_void,
    fetch_suite: unsafe extern "C" fn(*mut c_void, *const c_char, c_int) -> *const c_void,
}

#[repr(C)]
struct OfxPlugin {
    plugin_api: *const c_char,
    api_version: c_int,
    plugin_identifier: *const c_char,
    version_major: u32,
    version_minor: u32,
    set_host: Option<unsafe extern "C" fn(*mut OfxHost)>,
    main_entry: Option<unsafe extern "C" fn(*const c_char, *const c_void, *mut c_void, *mut c_void) -> c_int>,
}

struct Host(OfxHost, #[allow(dead_code)] Box<PropSet>);
// SAFETY: built once and never changed; its pointers are the host's own
// property set (boxed, kept alive alongside) and the static fetchSuite
// function, both of which every thread may use.
unsafe impl Send for Host {}
// SAFETY: as for Send.
unsafe impl Sync for Host {}

/// Facet's host description, shared by every plugin.
fn host() -> *mut OfxHost {
    static HOST: OnceLock<Box<Host>> = OnceLock::new();
    let h = HOST.get_or_init(|| {
        let p = PropSet::default();
        p.set_str("OfxPropType", &["OfxTypeImageEffectHost"]);
        p.set_str("OfxPropName", &["org.facet.Facet"]);
        p.set_str("OfxPropLabel", &["Facet"]);
        p.set_int("OfxPropAPIVersion", &[1, 4]);
        p.set_int("OfxPropVersion", &[0, 5, 0]);
        p.set_str("OfxPropVersionLabel", &["0.5"]);
        p.set_int("OfxImageEffectHostPropIsBackground", &[0]);
        p.set_int("OfxImageEffectPropSupportsOverlays", &[0]);
        p.set_int("OfxImageEffectPropSupportsMultiResolution", &[0]);
        p.set_int("OfxImageEffectPropSupportsTiles", &[0]);
        p.set_int("OfxImageEffectPropTemporalClipAccess", &[0]);
        p.set_str("OfxImageEffectPropSupportedComponents", &["OfxImageComponentRGBA"]);
        p.set_str("OfxImageEffectPropSupportedContexts", &["OfxImageEffectContextFilter", "OfxImageEffectContextGeneral"]);
        p.set_str("OfxImageEffectPropSupportedPixelDepths", &["OfxBitDepthFloat"]);
        p.set_int("OfxImageEffectPropSupportsMultipleClipDepths", &[0]);
        p.set_int("OfxImageEffectPropSupportsMultipleClipPARs", &[0]);
        p.set_int("OfxImageEffectPropSetableFrameRate", &[0]);
        p.set_int("OfxImageEffectPropSetableFielding", &[0]);
        p.set_int("OfxParamHostPropSupportsCustomInteract", &[0]);
        p.set_int("OfxParamHostPropSupportsStringAnimation", &[0]);
        p.set_int("OfxParamHostPropSupportsChoiceAnimation", &[0]);
        p.set_int("OfxParamHostPropSupportsBooleanAnimation", &[0]);
        p.set_int("OfxParamHostPropSupportsCustomAnimation", &[0]);
        p.set_int("OfxParamHostPropSupportsParametricAnimation", &[0]);
        p.set_int("OfxParamHostPropMaxParameters", &[-1]);
        p.set_int("OfxParamHostPropMaxPages", &[0]);
        p.set_int("OfxParamHostPropPageRowColumnCount", &[0, 0]);
        p.set_int("OfxImageEffectInstancePropSequentialRender", &[0]);
        p.set_str("OfxImageEffectPropOpenGLRenderSupported", &["false"]);
        p.set_str("OfxImageEffectPropCPURenderSupported", &["true"]);
        let metal = if metal::available() { "true" } else { "false" };
        p.set_str("OfxImageEffectPropMetalRenderSupported", &[metal]);
        p.set_str("OfxImageEffectPropMetalTextureSupported", &[metal]);
        p.set_int("OfxImageEffectPropRenderQualityDraft", &[0]);
        p.set_str("OfxImageEffectHostPropNativeOrigin", &["OfxImageEffectHostPropNativeOriginBottomLeft"]);
        p.set_ptr("OfxPropHostOSHandle", &[0]);
        let props = Box::new(p);
        let ptr = &*props as *const PropSet as *mut c_void;
        Box::new(Host(OfxHost { host: ptr, fetch_suite: facet_fetch_suite }, props))
    });
    &h.0 as *const OfxHost as *mut OfxHost
}

/// Messages plugins posted (warnings, errors), oldest first; clears them.
pub fn take_messages() -> Vec<String> {
    std::mem::take(&mut *host::MESSAGES.lock().unwrap_or_else(|e| e.into_inner()))
}

/// A parameter as the UI shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct ParamInfo {
    pub name: String,
    pub label: String,
    pub hint: String,
    pub kind: ParamKind,
    pub default: ParamValue,
    /// Slider range, per component (display min/max, or min/max).
    pub range: Vec<(f64, f64)>,
    /// Choice options.
    pub options: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamKind {
    Double(usize),
    Colour(usize),
    Int(usize),
    Bool,
    Choice,
    Text,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ParamValue {
    Numbers(Vec<f64>),
    Ints(Vec<i32>),
    Text(String),
}

fn value_of(v: &Value) -> Option<ParamValue> {
    match v {
        Value::Doubles(d) => Some(ParamValue::Numbers(d.clone())),
        Value::Ints(i) => Some(ParamValue::Ints(i.clone())),
        Value::Text(t) => Some(ParamValue::Text(t.to_string_lossy().into_owned())),
        Value::None => None,
    }
}

fn info(p: &Param) -> Option<ParamInfo> {
    let kind = match p.kind.as_str() {
        "OfxParamTypeDouble" => ParamKind::Double(1),
        "OfxParamTypeDouble2D" => ParamKind::Double(2),
        "OfxParamTypeDouble3D" => ParamKind::Double(3),
        "OfxParamTypeRGB" => ParamKind::Colour(3),
        "OfxParamTypeRGBA" => ParamKind::Colour(4),
        "OfxParamTypeInteger" => ParamKind::Int(1),
        "OfxParamTypeInteger2D" => ParamKind::Int(2),
        "OfxParamTypeInteger3D" => ParamKind::Int(3),
        "OfxParamTypeBoolean" => ParamKind::Bool,
        "OfxParamTypeChoice" => ParamKind::Choice,
        "OfxParamTypeString" => ParamKind::Text,
        _ => return None,
    };
    if p.props.ints("OfxParamPropSecret").first() == Some(&1) {
        return None;
    }
    let inst = p.instance();
    let default = value_of(&inst.value.into_inner().unwrap_or(Value::None))?;
    let (lo, hi) = (p.props.dbls("OfxParamPropDisplayMin"), p.props.dbls("OfxParamPropDisplayMax"));
    let (min, max) = (p.props.dbls("OfxParamPropMin"), p.props.dbls("OfxParamPropMax"));
    let n = match kind {
        ParamKind::Double(n) | ParamKind::Colour(n) | ParamKind::Int(n) => n,
        _ => 0,
    };
    let sane = |v: f64| v.abs() < 1e12;
    let range = (0..n)
        .map(|k| {
            let pick = |a: &[f64], b: &[f64]| a.get(k).copied().filter(|v| sane(*v)).or(b.get(k).copied().filter(|v| sane(*v)));
            let lo = pick(&lo, &min).unwrap_or(if matches!(kind, ParamKind::Colour(_)) { 0.0 } else { -1.0 });
            let hi = pick(&hi, &max).unwrap_or(1.0);
            (lo, hi.max(lo))
        })
        .collect();
    Some(ParamInfo {
        name: p.name.clone(),
        label: p.props.str("OfxPropLabel").unwrap_or_else(|| p.name.clone()),
        hint: p.props.str("OfxParamPropHint").unwrap_or_default(),
        kind,
        default,
        range,
        options: p.props.strs("OfxParamPropChoiceOption"),
    })
}

/// A loaded plugin, described in its context.
pub struct Plugin {
    pub id: String,
    pub label: String,
    pub group: String,
    pub version: (u32, u32),
    pub bundle: PathBuf,
    pub context: String,
    pub params: Vec<ParamInfo>,
    /// The plugin renders only through Metal (it cannot use the CPU).
    pub metal_only: bool,
    raw: *const OfxPlugin,
    descriptor: Box<Effect>,
    _lib: Arc<libloading::Library>,
}

// SAFETY: `raw` points into the plugin library, which `_lib` keeps loaded;
// OpenFX plugins are required to accept actions from any host thread, and
// the descriptor's own state is behind mutexes.
unsafe impl Send for Plugin {}
// SAFETY: as for Send.
unsafe impl Sync for Plugin {}

const SOURCE: &str = "Source";
const OUTPUT: &str = "Output";

impl Plugin {
    fn call(&self, action: &str, handle: *const c_void, in_args: Option<&PropSet>, out_args: Option<&PropSet>) -> c_int {
        call(self.raw, action, handle, in_args, out_args)
    }
}

fn call(raw: *const OfxPlugin, action: &str, handle: *const c_void, in_args: Option<&PropSet>, out_args: Option<&PropSet>) -> c_int {
    let Ok(a) = CString::new(action) else { return host::ERR_UNSUPPORTED };
    let ptr = |p: Option<&PropSet>| p.map_or(std::ptr::null_mut(), |p| p as *const PropSet as *mut c_void);
    // SAFETY: `raw` came from OfxGetPlugin of a library that is still loaded
    // (Plugin holds it); the action name and property sets outlive the call.
    unsafe {
        match (*raw).main_entry {
            Some(f) => f(a.as_ptr(), handle, ptr(in_args), ptr(out_args)),
            None => host::ERR_UNSUPPORTED,
        }
    }
}

fn ok(st: c_int) -> bool {
    st == host::OK || st == host::REPLY_DEFAULT
}

impl Drop for Plugin {
    fn drop(&mut self) {
        self.call("OfxActionUnload", std::ptr::null(), None, None);
    }
}

/// The binary inside a bundle, for this platform.
pub fn bundle_binary(bundle: &Path) -> Option<PathBuf> {
    if bundle.is_file() {
        return Some(bundle.to_path_buf());
    }
    let stem = bundle.file_name()?.to_str()?.strip_suffix(".bundle")?.to_string();
    let arches: &[&str] = if cfg!(target_os = "macos") {
        &["MacOS", "MacOS-arm-64", "MacOS-x86-64"]
    } else if cfg!(windows) {
        &["Win64", "win64"]
    } else if cfg!(target_arch = "aarch64") {
        &["Linux-aarch64", "Linux-arm-64"]
    } else {
        &["Linux-x86-64", "Linux-x86"]
    };
    arches.iter().map(|a| bundle.join("Contents").join(a).join(&stem)).find(|p| p.is_file())
}

/// Where plugins are looked for: OFX_PLUGIN_PATH, then the platform's
/// standard folder.
pub fn plugin_dirs() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::env::var_os("OFX_PLUGIN_PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    v.push(PathBuf::from(if cfg!(target_os = "macos") {
        "/Library/OFX/Plugins"
    } else if cfg!(windows) {
        r"C:\Program Files\Common Files\OFX\Plugins"
    } else {
        "/usr/OFX/Plugins"
    }));
    v
}

/// The .ofx.bundle folders in `dirs` (one level of sub-folders too).
pub fn find_bundles(dirs: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let is_bundle = |p: &Path| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".ofx.bundle"));
    for d in dirs {
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            let p = e.path();
            if is_bundle(&p) {
                out.push(p);
            } else if p.is_dir() {
                out.extend(std::fs::read_dir(&p).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| is_bundle(p)));
            }
        }
    }
    out.sort();
    out
}

/// Load a bundle (or a plugin binary) and describe its image effects.
/// Plugins Facet cannot host are skipped with a reason.
pub fn load(bundle: &Path) -> Result<(Vec<Arc<Plugin>>, Vec<String>), String> {
    let bin = bundle_binary(bundle).ok_or_else(|| format!("{}: no plugin binary for this platform", bundle.display()))?;
    // SAFETY: loading runs the library's initialisers. That is inherent to
    // hosting plugins: the user chose this bundle to load.
    let lib = Arc::new(unsafe { libloading::Library::new(&bin) }.map_err(|e| format!("{}: {e}", bin.display()))?);
    type Count = unsafe extern "C" fn() -> c_int;
    type Get = unsafe extern "C" fn(c_int) -> *const OfxPlugin;
    // SAFETY: both symbols have these signatures in the OpenFX API; `lib`
    // stays loaded while the copied function pointers are used.
    let (count, get) = unsafe {
        let c: libloading::Symbol<Count> = lib.get(b"OfxGetNumberOfPlugins\0").map_err(|e| e.to_string())?;
        let g: libloading::Symbol<Get> = lib.get(b"OfxGetPlugin\0").map_err(|e| e.to_string())?;
        (*c, *g)
    };
    let mut plugins = Vec::new();
    let mut skipped = Vec::new();
    // SAFETY: OfxGetNumberOfPlugins takes no arguments.
    for i in 0..unsafe { count() } {
        // SAFETY: an index below the count the library reported.
        let raw = unsafe { get(i) };
        if raw.is_null() {
            continue;
        }
        match describe(raw, bundle, lib.clone()) {
            Ok(p) => plugins.push(Arc::new(p)),
            Err(e) => skipped.push(e),
        }
    }
    Ok((plugins, skipped))
}

fn describe(raw: *const OfxPlugin, bundle: &Path, lib: Arc<libloading::Library>) -> Result<Plugin, String> {
    // SAFETY: not null (checked by load), and a static OfxPlugin of `lib`,
    // which this function keeps loaded.
    let r = unsafe { &*raw };
    // SAFETY: the plugin's identifier strings are static, NUL-terminated C
    // strings in the library (when not null).
    let cs = |p: *const c_char| if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() };
    let id = cs(r.plugin_identifier);
    if cs(r.plugin_api) != "OfxImageEffectPluginAPI" || r.api_version != 1 {
        return Err(format!("{id}: not an image effect (API {} v{})", cs(r.plugin_api), r.api_version));
    }
    if let Some(set) = r.set_host {
        // SAFETY: the plugin's setHost entry point, given the host, which is
        // static and lives for the rest of the process.
        unsafe { set(host()) };
    }
    if !ok(call(raw, "OfxActionLoad", std::ptr::null(), None, None)) {
        return Err(format!("{id}: failed to load"));
    }
    let desc = Box::new(Effect::default());
    desc.props.set_str("OfxPropType", &["OfxTypeImageEffect"]);
    desc.props.set_str("OfxPropLabel", &[&id]);
    desc.props.set_str("OfxImageEffectPluginPropGrouping", &[""]);
    desc.props.set_str("OfxImageEffectPropSupportedContexts", &[]);
    desc.props.set_str("OfxImageEffectPropSupportedPixelDepths", &[]);
    desc.props.set_str("OfxImageEffectPluginRenderThreadSafety", &["OfxImageEffectRenderInstanceSafe"]);
    desc.props.set_int("OfxImageEffectPluginPropSingleInstance", &[0]);
    desc.props.set_int("OfxImageEffectPluginPropHostFrameThreading", &[0]);
    desc.props.set_int("OfxImageEffectPropSupportsMultiResolution", &[1]);
    desc.props.set_int("OfxImageEffectPropSupportsTiles", &[1]);
    desc.props.set_int("OfxImageEffectPropTemporalClipAccess", &[0]);
    let handle = &*desc as *const Effect as *const c_void;
    if !ok(call(raw, "OfxActionDescribe", handle, None, None)) {
        call(raw, "OfxActionUnload", std::ptr::null(), None, None);
        return Err(format!("{id}: describe failed"));
    }
    let contexts = desc.props.strs("OfxImageEffectPropSupportedContexts");
    let depths = desc.props.strs("OfxImageEffectPropSupportedPixelDepths");
    let context = ["OfxImageEffectContextFilter", "OfxImageEffectContextGeneral"].into_iter().find(|c| contexts.iter().any(|x| x == c));
    let fail = |why: String| {
        call(raw, "OfxActionUnload", std::ptr::null(), None, None);
        Err(why)
    };
    let Some(context) = context else { return fail(format!("{id}: no filter context (has {})", contexts.join(", "))) };
    if !depths.is_empty() && !depths.iter().any(|d| d == "OfxBitDepthFloat") {
        return fail(format!("{id}: needs {} pixels; Facet works in float", depths.join(", ")));
    }
    // Describe in context on a descriptor carrying what describe set.
    let ctx = Box::new(Effect { props: desc.props.clone(), ..Default::default() });
    let args = PropSet::default();
    args.set_str("OfxImageEffectPropContext", &[context]);
    if !ok(call(raw, "OfxImageEffectActionDescribeInContext", &*ctx as *const Effect as *const c_void, Some(&args), None)) {
        return fail(format!("{id}: describe in context failed"));
    }
    if ctx.clip(SOURCE).is_none() || ctx.clip(OUTPUT).is_none() {
        return fail(format!("{id}: needs clips other than Source and Output"));
    }
    let metal_only = !cpu_supported(&ctx.props);
    if metal_only && !((metal_buffers(&ctx.props) || metal_textures(&ctx.props)) && metal::available()) {
        let mut apis: Vec<&str> = [
            ("OfxImageEffectPropOpenGLRenderSupported", "OpenGL"),
            ("OfxImageEffectPropCudaRenderSupported", "CUDA"),
            ("OfxImageEffectPropOpenCLRenderSupported", "OpenCL"),
            ("OfxImageEffectPropMetalRenderSupported", "Metal"),
        ]
        .into_iter()
        .filter(|(k, _)| matches!(ctx.props.str(k).as_deref(), Some("true" | "needed")))
        .map(|(_, n)| n)
        .collect();
        if apis.is_empty() {
            apis.push("a GPU");
        }
        let hosted = if cfg!(target_os = "macos") { "Facet hosts Metal rendering only" } else { "Facet renders plugins on the CPU only on this platform" };
        return fail(format!("{id}: renders only through {}; {hosted}", apis.join(" or ")));
    }
    let params = ctx.params.params.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(|p| info(p)).collect();
    Ok(Plugin {
        label: ctx.props.str("OfxPropLabel").filter(|l| !l.is_empty()).unwrap_or_else(|| id.clone()),
        group: ctx.props.str("OfxImageEffectPluginPropGrouping").unwrap_or_default(),
        id,
        version: (r.version_major, r.version_minor),
        bundle: bundle.to_path_buf(),
        context: context.to_string(),
        params,
        metal_only,
        raw,
        descriptor: ctx,
        _lib: lib,
    })
}

/// Whether a descriptor or instance can render on the CPU ("true" unless
/// it says otherwise).
fn cpu_supported(p: &PropSet) -> bool {
    p.str("OfxImageEffectPropCPURenderSupported").as_deref() != Some("false")
}

/// Whether a descriptor or instance can render through Metal buffers
/// ("needed" counts as "true", as the standard says).
fn metal_buffers(p: &PropSet) -> bool {
    matches!(p.str("OfxImageEffectPropMetalRenderSupported").as_deref(), Some("true" | "needed"))
}

/// Whether a descriptor or instance can render through Metal textures.
fn metal_textures(p: &PropSet) -> bool {
    matches!(p.str("OfxImageEffectPropMetalTextureSupported").as_deref(), Some("true" | "needed"))
}

/// The GPU images of a Metal render, kept alive until its work is done.
enum MetalImages {
    Buffers(metal::Buffer, metal::Buffer),
    Textures(metal::Texture, metal::Texture),
}

/// A plugin instance: parameters set, frames rendered.
pub struct Instance {
    plugin: Arc<Plugin>,
    effect: Box<Effect>,
    size: (u32, u32),
}

// SAFETY: the instance owns its effect (boxed, so its address is stable for
// the plugin's handle) and keeps its plugin loaded; its state is behind
// mutexes. It is used by one thread at a time (not Sync).
unsafe impl Send for Instance {}

impl Instance {
    pub fn new(plugin: Arc<Plugin>) -> Result<Instance, String> {
        let d = &plugin.descriptor;
        let effect = Box::new(Effect { props: d.props.clone(), ..Default::default() });
        let p = &effect.props;
        p.set_str("OfxPropType", &["OfxTypeImageEffectInstance"]);
        p.set_str("OfxImageEffectPropContext", &[&plugin.context]);
        p.set_ptr("OfxPropInstanceData", &[0]);
        p.set_int("OfxPropIsInteractive", &[0]);
        p.set_dbl("OfxImageEffectPropProjectPixelAspectRatio", &[1.0]);
        p.set_dbl("OfxImageEffectInstancePropEffectDuration", &[1.0]);
        p.set_int("OfxImageEffectInstancePropSequentialRender", &[0]);
        p.set_dbl("OfxImageEffectPropFrameRate", &[24.0]);
        for (k, v) in [("OfxImageEffectPropProjectSize", [1920.0, 1080.0]), ("OfxImageEffectPropProjectOffset", [0.0, 0.0]), ("OfxImageEffectPropProjectExtent", [1920.0, 1080.0])] {
            p.set_dbl(k, &v);
        }
        *effect.params.params.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = d.params.params.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|x| Box::new(x.instance())).collect();
        *effect.clips.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = d
            .clips
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|c| {
                let props = c.props.clone();
                props.set_str("OfxImageEffectPropPixelDepth", &["OfxBitDepthFloat"]);
                props.set_str("OfxImageEffectPropComponents", &["OfxImageComponentRGBA"]);
                props.set_str("OfxImageClipPropUnmappedPixelDepth", &["OfxBitDepthFloat"]);
                props.set_str("OfxImageClipPropUnmappedComponents", &["OfxImageComponentRGBA"]);
                props.set_str("OfxImageEffectPropPreMultiplication", &["OfxImageOpaque"]);
                props.set_dbl("OfxImagePropPixelAspectRatio", &[1.0]);
                props.set_dbl("OfxImageEffectPropFrameRate", &[24.0]);
                props.set_dbl("OfxImageEffectPropUnmappedFrameRate", &[24.0]);
                props.set_dbl("OfxImageEffectPropFrameRange", &[0.0, 0.0]);
                props.set_dbl("OfxImageEffectPropUnmappedFrameRange", &[0.0, 0.0]);
                props.set_str("OfxImageClipPropFieldOrder", &["OfxImageFieldNone"]);
                props.set_int("OfxImageClipPropConnected", &[1]);
                props.set_int("OfxImageClipPropContinuousSamples", &[0]);
                Box::new(Clip::new(&c.name, props))
            })
            .collect();
        let st = plugin.call("OfxActionCreateInstance", &*effect as *const Effect as *const c_void, None, None);
        if !ok(st) {
            return Err(format!("{}: could not create an instance (status {st})", plugin.label));
        }
        Ok(Instance { plugin, effect, size: (0, 0) })
    }

    pub fn plugin(&self) -> &Arc<Plugin> {
        &self.plugin
    }

    pub fn get(&self, name: &str) -> Option<ParamValue> {
        let p = self.effect.params.find(name)?;
        // SAFETY: parameters are boxed and never removed after Instance::new
        // (the set only grows), so `p` lives as long as `self.effect`.
        value_of(&unsafe { &*p }.value.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Set a parameter (the shape must match its kind).
    pub fn set(&mut self, name: &str, v: &ParamValue) -> Result<(), String> {
        let p = self.effect.params.find(name).ok_or_else(|| format!("no parameter {name}"))?;
        // SAFETY: as in get.
        let p = unsafe { &*p };
        let (k, n) = host::shape(&p.kind);
        let value = match (k, v) {
            (1, ParamValue::Numbers(d)) if d.len() == n => Value::Doubles(d.clone()),
            (2, ParamValue::Ints(i)) if i.len() == n => Value::Ints(i.clone()),
            (3, ParamValue::Text(t)) => Value::Text(CString::new(t.replace('\0', "")).unwrap_or_default()),
            _ => return Err(format!("{name}: wrong kind of value")),
        };
        let mut cur = p.value.lock().unwrap_or_else(|e| e.into_inner());
        if *cur == value {
            return Ok(());
        }
        *cur = value;
        drop(cur);
        let args = PropSet::default();
        args.set_str("OfxPropType", &["OfxTypeParameter"]);
        args.set_str("OfxPropName", &[name]);
        args.set_str("OfxPropChangeReason", &["OfxChangeUserEdited"]);
        args.set_dbl("OfxPropTime", &[0.0]);
        args.set_dbl("OfxImageEffectPropRenderScale", &[1.0, 1.0]);
        self.plugin.call("OfxActionBeginInstanceChanged", self.handle(), Some(&args), None);
        self.plugin.call("OfxActionInstanceChanged", self.handle(), Some(&args), None);
        self.plugin.call("OfxActionEndInstanceChanged", self.handle(), Some(&args), None);
        Ok(())
    }

    fn handle(&self) -> *const c_void {
        &*self.effect as *const Effect as *const c_void
    }

    /// Render an RGBA float frame (rows top first, as Facet stores them).
    pub fn render(&mut self, rgba: &[f32], width: u32, height: u32, time: f64) -> Result<Vec<f32>, String> {
        let n = (width * height * 4) as usize;
        if rgba.len() != n || n == 0 {
            return Err("frame size does not match".into());
        }
        if self.size != (width, height) {
            let (w, h) = (f64::from(width), f64::from(height));
            for k in ["OfxImageEffectPropProjectSize", "OfxImageEffectPropProjectExtent"] {
                self.effect.props.set_dbl(k, &[w, h]);
            }
            self.size = (width, height);
        }
        // OFX rows run bottom up.
        let flip = |src: &[f32]| -> Vec<f32> { src.chunks_exact(width as usize * 4).rev().flatten().copied().collect() };
        let (src, out) = (self.effect.clip(SOURCE).ok_or("no Source clip")?, self.effect.clip(OUTPUT).ok_or("no Output clip")?);
        // SAFETY: clips are boxed and never removed after Instance::new, so
        // both live as long as `self.effect`.
        let (src, out) = unsafe { (&*src, &*out) };
        let args = PropSet::default();
        // A plugin that cannot render on the CPU (on the instance, which may
        // override its descriptor) gets Metal images and Facet's queue:
        // buffers when it takes them, otherwise textures.
        let p = &self.effect.props;
        let gpu = if !cpu_supported(p) && (metal_buffers(p) || metal_textures(p)) {
            let queue = metal::queue().ok_or_else(|| format!("{}: needs Metal, and there is no Metal device", self.plugin.label))?;
            let fail = |e: String| format!("{}: {e}", self.plugin.label);
            let pixels = flip(rgba);
            let (images, s, o, texture) = if metal_buffers(p) {
                let (s, o) = (metal::Buffer::with(&pixels).map_err(fail)?, metal::Buffer::zeroed(n).map_err(fail)?);
                args.set_int("OfxImageEffectPropMetalEnabled", &[1]);
                args.set_int("OfxImageEffectPropMetalTextureEnabled", &[0]);
                let (sp, op) = (s.ptr(), o.ptr());
                (MetalImages::Buffers(s, o), sp, op, false)
            } else {
                let zeros = vec![0.0; n];
                let (s, o) = (metal::Texture::new(Some(&pixels), width, height).map_err(fail)?, metal::Texture::new(Some(&zeros), width, height).map_err(fail)?);
                args.set_int("OfxImageEffectPropMetalEnabled", &[0]);
                args.set_int("OfxImageEffectPropMetalTextureEnabled", &[1]);
                let (sp, op) = (s.ptr(), o.ptr());
                (MetalImages::Textures(s, o), sp, op, true)
            };
            *src.buffer.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Buffer { width, height, data: Vec::new(), gpu: s, texture });
            *out.buffer.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Buffer { width, height, data: Vec::new(), gpu: o, texture });
            args.set_ptr("OfxImageEffectPropMetalCommandQueue", &[queue]);
            Some(images)
        } else {
            *src.buffer.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Buffer { width, height, data: flip(rgba), gpu: 0, texture: false });
            *out.buffer.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Buffer { width, height, data: vec![0.0; n], gpu: 0, texture: false });
            None
        };
        args.set_dbl("OfxPropTime", &[time]);
        args.set_str("OfxImageEffectPropFieldToRender", &["OfxImageFieldNone"]);
        args.set_int("OfxImageEffectPropRenderWindow", &[0, 0, width as i32, height as i32]);
        args.set_dbl("OfxImageEffectPropRenderScale", &[1.0, 1.0]);
        args.set_int("OfxImageEffectPropSequentialRenderStatus", &[0]);
        args.set_int("OfxImageEffectPropInteractiveRenderStatus", &[0]);
        args.set_int("OfxImageEffectPropRenderQualityDraft", &[0]);
        let st = self.plugin.call("OfxImageEffectActionRender", self.handle(), Some(&args), None);
        src.end_render();
        out.end_render();
        src.buffer.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        let result = out.buffer.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take().map(|b| b.data);
        // The plugin queued its Metal work without waiting for it: wait,
        // then read the output (the source stays alive until then).
        let failed = |e: String| format!("{}: Metal render failed ({e})", self.plugin.label);
        let result = match gpu {
            Some(MetalImages::Buffers(_src, o)) => {
                metal::finish().map_err(failed)?;
                Some(o.read(n))
            }
            Some(MetalImages::Textures(_src, o)) => Some(o.read().map_err(failed)?),
            None => result,
        };
        if !ok(st) {
            return Err(format!("{} failed to render (status {st})", self.plugin.label));
        }
        Ok(flip(&result.unwrap_or_default()))
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        self.plugin.call("OfxActionDestroyInstance", self.handle(), None, None);
    }
}
