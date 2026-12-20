//! Host state behind the OpenFX handles, and the suite functions the C
//! tables (shim.c) point at. Every handle is a pointer to one of the boxed
//! structs here; they live as long as the descriptor or instance that owns
//! them. Locks are taken briefly and never across a call into a plugin.
//!
//! The `unsafe extern "C"` functions are only called by plugins, through
//! the suite tables. Their contract is the OpenFX standard's: handles are
//! the pointers this host gave out (each is checked for null and its kind
//! before use) and out-pointers are valid for writing.
#![allow(clippy::missing_safety_doc)]
#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::{Condvar, Mutex, MutexGuard};

pub type Status = c_int;
pub const OK: Status = 0;
pub const FAILED: Status = 1;
pub const ERR_UNKNOWN: Status = 3;
pub const ERR_UNSUPPORTED: Status = 5;
pub const ERR_EXISTS: Status = 6;
pub const ERR_MEMORY: Status = 8;
pub const ERR_BAD_HANDLE: Status = 9;
pub const ERR_BAD_INDEX: Status = 10;
pub const ERR_VALUE: Status = 11;
pub const REPLY_NO: Status = 13;
pub const REPLY_DEFAULT: Status = 14;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------- properties

#[derive(Clone, Debug)]
pub enum Val {
    Ptr(Vec<usize>),
    Str(Vec<CString>),
    Dbl(Vec<f64>),
    Int(Vec<i32>),
}

impl Val {
    fn len(&self) -> usize {
        match self {
            Val::Ptr(v) => v.len(),
            Val::Str(v) => v.len(),
            Val::Dbl(v) => v.len(),
            Val::Int(v) => v.len(),
        }
    }
}

#[derive(Default, Debug)]
pub struct PropSet {
    m: Mutex<HashMap<String, Val>>,
}

impl Clone for PropSet {
    fn clone(&self) -> Self {
        PropSet { m: Mutex::new(lock(&self.m).clone()) }
    }
}

fn cstring(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap_or_default()
}

impl PropSet {
    pub fn with(self, f: impl FnOnce(&PropSet)) -> PropSet {
        f(&self);
        self
    }
    pub fn set_str(&self, name: &str, v: &[&str]) {
        lock(&self.m).insert(name.into(), Val::Str(v.iter().map(|s| cstring(s)).collect()));
    }
    pub fn set_int(&self, name: &str, v: &[i32]) {
        lock(&self.m).insert(name.into(), Val::Int(v.to_vec()));
    }
    pub fn set_dbl(&self, name: &str, v: &[f64]) {
        lock(&self.m).insert(name.into(), Val::Dbl(v.to_vec()));
    }
    pub fn set_ptr(&self, name: &str, v: &[usize]) {
        lock(&self.m).insert(name.into(), Val::Ptr(v.to_vec()));
    }
    pub fn get(&self, name: &str) -> Option<Val> {
        lock(&self.m).get(name).cloned()
    }
    pub fn strs(&self, name: &str) -> Vec<String> {
        match self.get(name) {
            Some(Val::Str(v)) => v.iter().map(|s| s.to_string_lossy().into_owned()).collect(),
            _ => Vec::new(),
        }
    }
    pub fn str(&self, name: &str) -> Option<String> {
        self.strs(name).into_iter().next()
    }
    pub fn dbls(&self, name: &str) -> Vec<f64> {
        match self.get(name) {
            Some(Val::Dbl(v)) => v,
            Some(Val::Int(v)) => v.into_iter().map(f64::from).collect(),
            _ => Vec::new(),
        }
    }
    pub fn ints(&self, name: &str) -> Vec<i32> {
        match self.get(name) {
            Some(Val::Int(v)) => v,
            Some(Val::Dbl(v)) => v.into_iter().map(|x| x as i32).collect(),
            _ => Vec::new(),
        }
    }
}

unsafe fn props<'a>(h: *mut c_void) -> Option<&'a PropSet> {
    (h as *const PropSet).as_ref()
}

unsafe fn name<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        None
    } else {
        CStr::from_ptr(p).to_str().ok()
    }
}

/// Set element `i` of a property, creating or retyping it as needed.
fn set_at(ps: &PropSet, key: &str, i: c_int, v: Val) -> Status {
    if i < 0 {
        return ERR_BAD_INDEX;
    }
    let i = i as usize;
    let mut m = lock(&ps.m);
    let e = m.entry(key.to_string()).or_insert_with(|| match &v {
        Val::Ptr(_) => Val::Ptr(Vec::new()),
        Val::Str(_) => Val::Str(Vec::new()),
        Val::Dbl(_) => Val::Dbl(Vec::new()),
        Val::Int(_) => Val::Int(Vec::new()),
    });
    macro_rules! put {
        ($variant:ident, $x:expr, $zero:expr) => {{
            if !matches!(e, Val::$variant(_)) {
                *e = Val::$variant(Vec::new());
            }
            let Val::$variant(vec) = e else { unreachable!() };
            if vec.len() <= i {
                vec.resize(i + 1, $zero);
            }
            vec[i] = $x;
        }};
    }
    match v {
        Val::Ptr(x) => put!(Ptr, x[0], 0),
        Val::Str(mut x) => put!(Str, x.remove(0), CString::default()),
        Val::Dbl(x) => put!(Dbl, x[0], 0.0),
        Val::Int(x) => put!(Int, x[0], 0),
    }
    OK
}

macro_rules! guard {
    ($h:expr, $n:expr) => {
        match (props($h), name($n)) {
            (Some(p), Some(n)) => (p, n),
            (None, _) => return ERR_BAD_HANDLE,
            _ => return ERR_UNKNOWN,
        }
    };
}

#[no_mangle]
pub unsafe extern "C" fn facet_propSetPointer(h: *mut c_void, n: *const c_char, i: c_int, v: *mut c_void) -> Status {
    let (p, n) = guard!(h, n);
    set_at(p, n, i, Val::Ptr(vec![v as usize]))
}
#[no_mangle]
pub unsafe extern "C" fn facet_propSetString(h: *mut c_void, n: *const c_char, i: c_int, v: *const c_char) -> Status {
    let (p, n) = guard!(h, n);
    let s = if v.is_null() { CString::default() } else { CStr::from_ptr(v).to_owned() };
    set_at(p, n, i, Val::Str(vec![s]))
}
#[no_mangle]
pub unsafe extern "C" fn facet_propSetDouble(h: *mut c_void, n: *const c_char, i: c_int, v: f64) -> Status {
    let (p, n) = guard!(h, n);
    set_at(p, n, i, Val::Dbl(vec![v]))
}
#[no_mangle]
pub unsafe extern "C" fn facet_propSetInt(h: *mut c_void, n: *const c_char, i: c_int, v: c_int) -> Status {
    let (p, n) = guard!(h, n);
    set_at(p, n, i, Val::Int(vec![v]))
}
#[no_mangle]
pub unsafe extern "C" fn facet_propSetPointerN(h: *mut c_void, n: *const c_char, c: c_int, v: *const *mut c_void) -> Status {
    let (p, n) = guard!(h, n);
    let v = if c > 0 && !v.is_null() { std::slice::from_raw_parts(v, c as usize).iter().map(|x| *x as usize).collect() } else { Vec::new() };
    p.set_ptr(n, &v);
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_propSetStringN(h: *mut c_void, n: *const c_char, c: c_int, v: *const *const c_char) -> Status {
    let (p, n) = guard!(h, n);
    let v: Vec<CString> = if c > 0 && !v.is_null() {
        std::slice::from_raw_parts(v, c as usize).iter().map(|s| if s.is_null() { CString::default() } else { CStr::from_ptr(*s).to_owned() }).collect()
    } else {
        Vec::new()
    };
    lock(&p.m).insert(n.into(), Val::Str(v));
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_propSetDoubleN(h: *mut c_void, n: *const c_char, c: c_int, v: *const f64) -> Status {
    let (p, n) = guard!(h, n);
    p.set_dbl(n, if c > 0 && !v.is_null() { std::slice::from_raw_parts(v, c as usize) } else { &[] });
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_propSetIntN(h: *mut c_void, n: *const c_char, c: c_int, v: *const c_int) -> Status {
    let (p, n) = guard!(h, n);
    p.set_int(n, if c > 0 && !v.is_null() { std::slice::from_raw_parts(v, c as usize) } else { &[] });
    OK
}

/// Read element `i` (or elements 0..count into `out`) of a property.
unsafe fn get_into<T>(p: &PropSet, n: &str, from: usize, count: usize, out: *mut T, pick: impl Fn(&Val, usize) -> Option<T>) -> Status {
    if out.is_null() {
        return ERR_VALUE;
    }
    let m = lock(&p.m);
    let Some(v) = m.get(n) else { return ERR_UNKNOWN };
    if from + count > v.len() {
        return ERR_BAD_INDEX;
    }
    for k in 0..count {
        match pick(v, from + k) {
            Some(x) => *out.add(k) = x,
            None => return ERR_VALUE,
        }
    }
    OK
}

fn ptr_at(v: &Val, i: usize) -> Option<*mut c_void> {
    match v {
        Val::Ptr(x) => Some(x[i] as *mut c_void),
        _ => None,
    }
}
fn str_at(v: &Val, i: usize) -> Option<*mut c_char> {
    match v {
        Val::Str(x) => Some(x[i].as_ptr() as *mut c_char),
        _ => None,
    }
}
fn dbl_at(v: &Val, i: usize) -> Option<f64> {
    match v {
        Val::Dbl(x) => Some(x[i]),
        Val::Int(x) => Some(f64::from(x[i])),
        _ => None,
    }
}
fn int_at(v: &Val, i: usize) -> Option<c_int> {
    match v {
        Val::Int(x) => Some(x[i]),
        Val::Dbl(x) => Some(x[i] as c_int),
        _ => None,
    }
}

#[no_mangle]
pub unsafe extern "C" fn facet_propGetPointer(h: *mut c_void, n: *const c_char, i: c_int, o: *mut *mut c_void) -> Status {
    let (p, n) = guard!(h, n);
    if i < 0 {
        return ERR_BAD_INDEX;
    }
    get_into(p, n, i as usize, 1, o, ptr_at)
}
#[no_mangle]
pub unsafe extern "C" fn facet_propGetString(h: *mut c_void, n: *const c_char, i: c_int, o: *mut *mut c_char) -> Status {
    let (p, n) = guard!(h, n);
    if i < 0 {
        return ERR_BAD_INDEX;
    }
    get_into(p, n, i as usize, 1, o, str_at)
}
#[no_mangle]
pub unsafe extern "C" fn facet_propGetDouble(h: *mut c_void, n: *const c_char, i: c_int, o: *mut f64) -> Status {
    let (p, n) = guard!(h, n);
    if i < 0 {
        return ERR_BAD_INDEX;
    }
    get_into(p, n, i as usize, 1, o, dbl_at)
}
#[no_mangle]
pub unsafe extern "C" fn facet_propGetInt(h: *mut c_void, n: *const c_char, i: c_int, o: *mut c_int) -> Status {
    let (p, n) = guard!(h, n);
    if i < 0 {
        return ERR_BAD_INDEX;
    }
    get_into(p, n, i as usize, 1, o, int_at)
}
#[no_mangle]
pub unsafe extern "C" fn facet_propGetPointerN(h: *mut c_void, n: *const c_char, c: c_int, o: *mut *mut c_void) -> Status {
    let (p, n) = guard!(h, n);
    get_into(p, n, 0, c.max(0) as usize, o, ptr_at)
}
#[no_mangle]
pub unsafe extern "C" fn facet_propGetStringN(h: *mut c_void, n: *const c_char, c: c_int, o: *mut *mut c_char) -> Status {
    let (p, n) = guard!(h, n);
    get_into(p, n, 0, c.max(0) as usize, o, str_at)
}
#[no_mangle]
pub unsafe extern "C" fn facet_propGetDoubleN(h: *mut c_void, n: *const c_char, c: c_int, o: *mut f64) -> Status {
    let (p, n) = guard!(h, n);
    get_into(p, n, 0, c.max(0) as usize, o, dbl_at)
}
#[no_mangle]
pub unsafe extern "C" fn facet_propGetIntN(h: *mut c_void, n: *const c_char, c: c_int, o: *mut c_int) -> Status {
    let (p, n) = guard!(h, n);
    get_into(p, n, 0, c.max(0) as usize, o, int_at)
}
#[no_mangle]
pub unsafe extern "C" fn facet_propReset(h: *mut c_void, n: *const c_char) -> Status {
    let (p, n) = guard!(h, n);
    // TODO: per-property defaults; clearing keeps the type.
    let mut m = lock(&p.m);
    match m.get_mut(n) {
        Some(Val::Dbl(v)) => v.iter_mut().for_each(|x| *x = 0.0),
        Some(Val::Int(v)) => v.iter_mut().for_each(|x| *x = 0),
        Some(Val::Ptr(v)) => v.iter_mut().for_each(|x| *x = 0),
        Some(Val::Str(v)) => v.iter_mut().for_each(|x| *x = CString::default()),
        None => return ERR_UNKNOWN,
    }
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_propGetDimension(h: *mut c_void, n: *const c_char, o: *mut c_int) -> Status {
    let (p, n) = guard!(h, n);
    match lock(&p.m).get(n) {
        Some(v) if !o.is_null() => {
            *o = v.len() as c_int;
            OK
        }
        Some(_) => ERR_VALUE,
        None => ERR_UNKNOWN,
    }
}

// ---------------------------------------------------------------- effects

/// An image the plugin reads or writes during a render: RGBA float, rows
/// bottom up (OFX's origin is the bottom left).
pub struct Buffer {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
    /// When Metal renders: the id<MTLBuffer> (or id<MTLTexture>, with
    /// `texture`) holding the pixels, handed to the plugin in place of `data`.
    pub gpu: usize,
    pub texture: bool,
}

pub struct Clip {
    pub name: String,
    pub props: PropSet,
    pub buffer: Mutex<Option<Buffer>>,
    /// Image property sets handed out during a render. Boxed: plugins hold
    /// pointers to them, which must not move when the list grows.
    #[allow(clippy::vec_box)]
    images: Mutex<Vec<Box<PropSet>>>,
}

impl Clip {
    pub fn new(name: &str, props: PropSet) -> Clip {
        Clip { name: name.into(), props, buffer: Mutex::new(None), images: Mutex::new(Vec::new()) }
    }
    pub fn end_render(&self) {
        lock(&self.images).clear();
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    None,
    Doubles(Vec<f64>),
    Ints(Vec<i32>),
    Text(CString),
}

pub struct Param {
    pub name: String,
    pub kind: String,
    pub props: PropSet,
    pub value: Mutex<Value>,
}

/// The value shape of a parameter type.
pub fn shape(kind: &str) -> (u8, usize) {
    match kind {
        "OfxParamTypeDouble" => (1, 1),
        "OfxParamTypeDouble2D" => (1, 2),
        "OfxParamTypeDouble3D" | "OfxParamTypeRGB" => (1, 3),
        "OfxParamTypeRGBA" => (1, 4),
        "OfxParamTypeInteger" | "OfxParamTypeBoolean" | "OfxParamTypeChoice" => (2, 1),
        "OfxParamTypeInteger2D" => (2, 2),
        "OfxParamTypeInteger3D" => (2, 3),
        "OfxParamTypeString" | "OfxParamTypeCustom" | "OfxParamTypeStrChoice" => (3, 1),
        _ => (0, 0),
    }
}

impl Param {
    pub fn define(kind: &str, name: &str) -> Param {
        let props = PropSet::default();
        props.set_str("OfxPropType", &["OfxTypeParameter"]);
        props.set_str("OfxParamPropType", &[kind]);
        props.set_str("OfxPropName", &[name]);
        props.set_str("OfxPropLabel", &[name]);
        props.set_str("OfxParamPropScriptName", &[name]);
        props.set_str("OfxParamPropHint", &[""]);
        props.set_str("OfxParamPropParent", &[""]);
        props.set_int("OfxParamPropSecret", &[0]);
        props.set_int("OfxParamPropEnabled", &[1]);
        props.set_int("OfxParamPropAnimates", &[0]);
        props.set_int("OfxParamPropCanUndo", &[1]);
        props.set_int("OfxParamPropEvaluateOnChange", &[1]);
        let (k, n) = shape(kind);
        match k {
            1 => {
                props.set_dbl("OfxParamPropDefault", &vec![0.0; n]);
                props.set_dbl("OfxParamPropMin", &vec![-f64::MAX; n]);
                props.set_dbl("OfxParamPropMax", &vec![f64::MAX; n]);
                props.set_dbl("OfxParamPropDisplayMin", &vec![-f64::MAX; n]);
                props.set_dbl("OfxParamPropDisplayMax", &vec![f64::MAX; n]);
                props.set_str("OfxParamPropDoubleType", &["OfxParamDoubleTypePlain"]);
                props.set_dbl("OfxParamPropIncrement", &[0.01]);
                props.set_int("OfxParamPropDigits", &[2]);
            }
            2 => {
                props.set_int("OfxParamPropDefault", &vec![0; n]);
                props.set_int("OfxParamPropMin", &vec![i32::MIN; n]);
                props.set_int("OfxParamPropMax", &vec![i32::MAX; n]);
                props.set_int("OfxParamPropDisplayMin", &vec![i32::MIN; n]);
                props.set_int("OfxParamPropDisplayMax", &vec![i32::MAX; n]);
                if kind == "OfxParamTypeChoice" {
                    props.set_str("OfxParamPropChoiceOption", &[]);
                }
            }
            3 => props.set_str("OfxParamPropDefault", &[""]),
            _ => {}
        }
        Param { name: name.into(), kind: kind.into(), props, value: Mutex::new(Value::None) }
    }

    /// An instance's parameter: the descriptor's properties, at its default.
    pub fn instance(&self) -> Param {
        let props = self.props.clone();
        let (k, n) = shape(&self.kind);
        let value = match k {
            1 => {
                let mut d = props.dbls("OfxParamPropDefault");
                d.resize(n, 0.0);
                Value::Doubles(d)
            }
            2 => {
                let mut d = props.ints("OfxParamPropDefault");
                d.resize(n, 0);
                Value::Ints(d)
            }
            3 => Value::Text(cstring(&props.str("OfxParamPropDefault").unwrap_or_default())),
            _ => Value::None,
        };
        Param { name: self.name.clone(), kind: self.kind.clone(), props, value: Mutex::new(value) }
    }
}

#[derive(Default)]
pub struct ParamSet {
    pub props: PropSet,
    pub params: Mutex<Vec<Box<Param>>>,
}

impl ParamSet {
    pub fn find(&self, name: &str) -> Option<*const Param> {
        lock(&self.params).iter().find(|p| p.name == name).map(|p| &**p as *const Param)
    }
}

/// An image effect descriptor or instance.
#[derive(Default)]
pub struct Effect {
    pub props: PropSet,
    pub params: ParamSet,
    pub clips: Mutex<Vec<Box<Clip>>>,
}

impl Effect {
    pub fn clip(&self, name: &str) -> Option<*const Clip> {
        lock(&self.clips).iter().find(|c| c.name == name).map(|c| &**c as *const Clip)
    }
}

unsafe fn effect<'a>(h: *mut c_void) -> Option<&'a Effect> {
    (h as *const Effect).as_ref()
}

#[no_mangle]
pub unsafe extern "C" fn facet_getPropertySet(h: *mut c_void, o: *mut *mut c_void) -> Status {
    match effect(h) {
        Some(e) if !o.is_null() => {
            *o = &e.props as *const PropSet as *mut c_void;
            OK
        }
        _ => ERR_BAD_HANDLE,
    }
}
#[no_mangle]
pub unsafe extern "C" fn facet_getParamSet(h: *mut c_void, o: *mut *mut c_void) -> Status {
    match effect(h) {
        Some(e) if !o.is_null() => {
            *o = &e.params as *const ParamSet as *mut c_void;
            OK
        }
        _ => ERR_BAD_HANDLE,
    }
}
#[no_mangle]
pub unsafe extern "C" fn facet_clipDefine(h: *mut c_void, n: *const c_char, o: *mut *mut c_void) -> Status {
    let (Some(e), Some(n)) = (effect(h), name(n)) else { return ERR_BAD_HANDLE };
    if let Some(c) = e.clip(n) {
        if !o.is_null() {
            *o = &(*c).props as *const PropSet as *mut c_void;
        }
        return OK;
    }
    let props = PropSet::default();
    props.set_str("OfxPropType", &["OfxTypeClip"]);
    props.set_str("OfxPropName", &[n]);
    props.set_str("OfxPropLabel", &[n]);
    props.set_str("OfxImageEffectPropSupportedComponents", &[]);
    props.set_int("OfxImageClipPropOptional", &[0]);
    props.set_int("OfxImageClipPropIsMask", &[0]);
    props.set_int("OfxImageEffectPropSupportsTiles", &[1]);
    props.set_int("OfxImageEffectPropTemporalClipAccess", &[0]);
    props.set_str("OfxImageClipPropFieldExtraction", &["OfxImageFieldDoubled"]);
    let clip = Box::new(Clip::new(n, props));
    if !o.is_null() {
        *o = &clip.props as *const PropSet as *mut c_void;
    }
    lock(&e.clips).push(clip);
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_clipGetHandle(h: *mut c_void, n: *const c_char, o: *mut *mut c_void, p: *mut *mut c_void) -> Status {
    let (Some(e), Some(n)) = (effect(h), name(n)) else { return ERR_BAD_HANDLE };
    let Some(c) = e.clip(n) else { return ERR_UNKNOWN };
    if !o.is_null() {
        *o = c as *mut c_void;
    }
    if !p.is_null() {
        *p = &(*c).props as *const PropSet as *mut c_void;
    }
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_clipGetPropertySet(c: *mut c_void, o: *mut *mut c_void) -> Status {
    match (c as *const Clip).as_ref() {
        Some(c) if !o.is_null() => {
            *o = &c.props as *const PropSet as *mut c_void;
            OK
        }
        _ => ERR_BAD_HANDLE,
    }
}

#[repr(C)]
pub struct RectD {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
}

#[no_mangle]
pub unsafe extern "C" fn facet_clipGetImage(c: *mut c_void, _t: f64, _region: *const RectD, o: *mut *mut c_void) -> Status {
    let Some(c) = (c as *const Clip).as_ref() else { return ERR_BAD_HANDLE };
    if o.is_null() {
        return ERR_VALUE;
    }
    let mut buf = lock(&c.buffer);
    let Some(b) = buf.as_mut() else { return FAILED };
    let (w, h) = (b.width as i32, b.height as i32);
    let mut images = lock(&c.images);
    let p = PropSet::default();
    p.set_str("OfxPropType", &["OfxTypeImage"]);
    p.set_str("OfxImageEffectPropPixelDepth", &["OfxBitDepthFloat"]);
    p.set_str("OfxImageEffectPropComponents", &["OfxImageComponentRGBA"]);
    p.set_str("OfxImageEffectPropPreMultiplication", &["OfxImageOpaque"]);
    p.set_dbl("OfxImageEffectPropRenderScale", &[1.0, 1.0]);
    p.set_dbl("OfxImagePropPixelAspectRatio", &[1.0]);
    p.set_ptr("OfxImagePropData", &[if b.gpu != 0 { b.gpu } else { b.data.as_mut_ptr() as usize }]);
    p.set_int("OfxImagePropBounds", &[0, 0, w, h]);
    p.set_int("OfxImagePropRegionOfDefinition", &[0, 0, w, h]);
    // Row bytes mean nothing for a texture: 0, as the standard says.
    p.set_int("OfxImagePropRowBytes", &[if b.texture { 0 } else { w * 16 }]);
    p.set_str("OfxImagePropField", &["OfxImageFieldNone"]);
    p.set_str("OfxImagePropUniqueIdentifier", &[&format!("facet-{}-{}", c.name, images.len())]);
    let boxed = Box::new(p);
    *o = &*boxed as *const PropSet as *mut c_void;
    images.push(boxed);
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_clipReleaseImage(_p: *mut c_void) -> Status {
    // Images live until the render ends.
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_clipGetRegionOfDefinition(c: *mut c_void, _t: f64, o: *mut RectD) -> Status {
    let Some(c) = (c as *const Clip).as_ref() else { return ERR_BAD_HANDLE };
    let (w, h) = lock(&c.buffer).as_ref().map_or((0, 0), |b| (b.width, b.height));
    if o.is_null() {
        return ERR_VALUE;
    }
    *o = RectD { x1: 0.0, y1: 0.0, x2: f64::from(w), y2: f64::from(h) };
    OK
}
#[no_mangle]
pub extern "C" fn facet_abort(_h: *mut c_void) -> c_int {
    0
}

// ---------------------------------------------------------------- memory

const HEADER: usize = 16;

fn alloc(n: usize) -> *mut c_void {
    // A plugin's size is untrusted: n + HEADER must not wrap.
    let Some(Ok(layout)) = n.checked_add(HEADER).map(|t| std::alloc::Layout::from_size_align(t, 16)) else { return std::ptr::null_mut() };
    // SAFETY: the layout is non-zero sized (at least HEADER). On success the
    // block is HEADER + n bytes, 16-aligned: the usize header fits at its
    // start, and the plugin gets the n bytes after it.
    unsafe {
        let p = std::alloc::alloc(layout);
        if p.is_null() {
            return p as *mut c_void;
        }
        (p as *mut usize).write(n);
        p.add(HEADER) as *mut c_void
    }
}

unsafe fn free(p: *mut c_void) {
    if p.is_null() {
        return;
    }
    let base = (p as *mut u8).sub(HEADER);
    let n = (base as *const usize).read();
    std::alloc::dealloc(base, std::alloc::Layout::from_size_align_unchecked(n + HEADER, 16));
}

#[no_mangle]
pub unsafe extern "C" fn facet_memoryAlloc(_h: *mut c_void, n: usize, o: *mut *mut c_void) -> Status {
    if o.is_null() {
        return ERR_VALUE;
    }
    *o = alloc(n);
    if (*o).is_null() {
        ERR_MEMORY
    } else {
        OK
    }
}
#[no_mangle]
pub unsafe extern "C" fn facet_memoryFree(p: *mut c_void) -> Status {
    free(p);
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_imageMemoryAlloc(_h: *mut c_void, n: usize, o: *mut *mut c_void) -> Status {
    facet_memoryAlloc(std::ptr::null_mut(), n, o)
}
#[no_mangle]
pub unsafe extern "C" fn facet_imageMemoryFree(p: *mut c_void) -> Status {
    free(p);
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_imageMemoryLock(p: *mut c_void, o: *mut *mut c_void) -> Status {
    if o.is_null() || p.is_null() {
        return ERR_BAD_HANDLE;
    }
    *o = p;
    OK
}
#[no_mangle]
pub extern "C" fn facet_imageMemoryUnlock(_p: *mut c_void) -> Status {
    OK
}

// ---------------------------------------------------------------- parameters

unsafe fn param_set<'a>(h: *mut c_void) -> Option<&'a ParamSet> {
    (h as *const ParamSet).as_ref()
}
unsafe fn param<'a>(h: *mut c_void) -> Option<&'a Param> {
    (h as *const Param).as_ref()
}

#[no_mangle]
pub unsafe extern "C" fn facet_paramDefine(h: *mut c_void, kind: *const c_char, n: *const c_char, o: *mut *mut c_void) -> Status {
    let (Some(s), Some(kind), Some(n)) = (param_set(h), name(kind), name(n)) else { return ERR_BAD_HANDLE };
    if s.find(n).is_some() {
        return ERR_EXISTS;
    }
    let p = Box::new(Param::define(kind, n));
    if !o.is_null() {
        *o = &p.props as *const PropSet as *mut c_void;
    }
    lock(&s.params).push(p);
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_paramGetHandle(h: *mut c_void, n: *const c_char, o: *mut *mut c_void, pr: *mut *mut c_void) -> Status {
    let (Some(s), Some(n)) = (param_set(h), name(n)) else { return ERR_BAD_HANDLE };
    let Some(p) = s.find(n) else { return ERR_UNKNOWN };
    if !o.is_null() {
        *o = p as *mut c_void;
    }
    if !pr.is_null() {
        *pr = &(*p).props as *const PropSet as *mut c_void;
    }
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_paramSetGetPropertySet(h: *mut c_void, o: *mut *mut c_void) -> Status {
    match param_set(h) {
        Some(s) if !o.is_null() => {
            *o = &s.props as *const PropSet as *mut c_void;
            OK
        }
        _ => ERR_BAD_HANDLE,
    }
}
#[no_mangle]
pub unsafe extern "C" fn facet_paramGetPropertySet(h: *mut c_void, o: *mut *mut c_void) -> Status {
    match param(h) {
        Some(p) if !o.is_null() => {
            *o = &p.props as *const PropSet as *mut c_void;
            OK
        }
        _ => ERR_BAD_HANDLE,
    }
}
#[no_mangle]
pub unsafe extern "C" fn facet_param_get(h: *mut c_void, d: *mut f64, i: *mut c_int, s: *mut *const c_char, n: *mut c_int) -> c_int {
    let Some(p) = param(h) else { return 0 };
    let v = lock(&p.value);
    match &*v {
        Value::Doubles(x) => {
            for (k, x) in x.iter().take(4).enumerate() {
                *d.add(k) = *x;
            }
            *n = x.len().min(4) as c_int;
            1
        }
        Value::Ints(x) => {
            for (k, x) in x.iter().take(4).enumerate() {
                *i.add(k) = *x;
            }
            *n = x.len().min(4) as c_int;
            2
        }
        Value::Text(t) => {
            *s = t.as_ptr();
            *n = 1;
            3
        }
        Value::None => 0,
    }
}
#[no_mangle]
pub unsafe extern "C" fn facet_param_kind(h: *mut c_void, n: *mut c_int) -> c_int {
    let Some(p) = param(h) else { return 0 };
    let (k, len) = shape(&p.kind);
    *n = len as c_int;
    c_int::from(k)
}
#[no_mangle]
pub unsafe extern "C" fn facet_param_set(h: *mut c_void, d: *const f64, i: *const c_int, s: *const c_char) -> Status {
    let Some(p) = param(h) else { return ERR_BAD_HANDLE };
    let (k, n) = shape(&p.kind);
    let v = match k {
        1 => Value::Doubles(std::slice::from_raw_parts(d, n).to_vec()),
        2 => Value::Ints(std::slice::from_raw_parts(i, n).to_vec()),
        3 => Value::Text(if s.is_null() { CString::default() } else { CStr::from_ptr(s).to_owned() }),
        _ => return ERR_UNSUPPORTED,
    };
    *lock(&p.value) = v;
    OK
}

// ---------------------------------------------------------------- threads

thread_local! {
    static THREAD: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

struct SendPtr(*mut c_void);
// SAFETY: the plugin's argument for multiThread, which OpenFX hands to every
// thread at once by design; the plugin is responsible for what it points at.
// The host only passes it along and never dereferences it.
unsafe impl Send for SendPtr {}
// SAFETY: as for Send.
unsafe impl Sync for SendPtr {}

pub type ThreadFn = unsafe extern "C" fn(c_uint, c_uint, *mut c_void);

#[no_mangle]
pub unsafe extern "C" fn facet_multiThread(f: Option<ThreadFn>, n: c_uint, arg: *mut c_void) -> Status {
    let Some(f) = f else { return ERR_VALUE };
    let n = if n == 0 { std::thread::available_parallelism().map_or(1, |c| c.get() as u32) } else { n };
    let arg = SendPtr(arg);
    let arg = &arg;
    std::thread::scope(|s| {
        for k in 0..n {
            s.spawn(move || {
                THREAD.with(|t| t.set(Some(k)));
                let a = arg;
                f(k, n, a.0);
            });
        }
    });
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_multiThreadNumCPUs(o: *mut c_uint) -> Status {
    if o.is_null() {
        return ERR_VALUE;
    }
    *o = std::thread::available_parallelism().map_or(1, |c| c.get() as u32);
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_multiThreadIndex(o: *mut c_uint) -> Status {
    if o.is_null() {
        return ERR_VALUE;
    }
    *o = THREAD.with(|t| t.get()).unwrap_or(0);
    OK
}
#[no_mangle]
pub extern "C" fn facet_multiThreadIsSpawnedThread() -> c_int {
    THREAD.with(|t| t.get()).is_some() as c_int
}

/// A recursive mutex, as OFX's are.
#[derive(Default)]
struct RMutex {
    state: Mutex<(Option<std::thread::ThreadId>, u32)>,
    cv: Condvar,
}

#[no_mangle]
pub unsafe extern "C" fn facet_mutexCreate(o: *mut *mut c_void, count: c_int) -> Status {
    if o.is_null() {
        return ERR_VALUE;
    }
    let m = Box::new(RMutex::default());
    if count > 0 {
        *lock(&m.state) = (Some(std::thread::current().id()), count as u32);
    }
    *o = Box::into_raw(m) as *mut c_void;
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_mutexDestroy(m: *mut c_void) -> Status {
    if m.is_null() {
        return ERR_BAD_HANDLE;
    }
    drop(Box::from_raw(m as *mut RMutex));
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_mutexLock(m: *mut c_void) -> Status {
    let Some(m) = (m as *const RMutex).as_ref() else { return ERR_BAD_HANDLE };
    let me = std::thread::current().id();
    let mut s = lock(&m.state);
    while s.0.is_some_and(|o| o != me) {
        s = m.cv.wait(s).unwrap_or_else(|e| e.into_inner());
    }
    s.0 = Some(me);
    s.1 += 1;
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_mutexUnLock(m: *mut c_void) -> Status {
    let Some(m) = (m as *const RMutex).as_ref() else { return ERR_BAD_HANDLE };
    let mut s = lock(&m.state);
    if s.0 != Some(std::thread::current().id()) {
        return FAILED;
    }
    s.1 -= 1;
    if s.1 == 0 {
        s.0 = None;
        m.cv.notify_one();
    }
    OK
}
#[no_mangle]
pub unsafe extern "C" fn facet_mutexTryLock(m: *mut c_void) -> Status {
    let Some(m) = (m as *const RMutex).as_ref() else { return ERR_BAD_HANDLE };
    let me = std::thread::current().id();
    let mut s = lock(&m.state);
    if s.0.is_some_and(|o| o != me) {
        return FAILED;
    }
    s.0 = Some(me);
    s.1 += 1;
    OK
}

// ---------------------------------------------------------------- messages

pub static MESSAGES: Mutex<Vec<String>> = Mutex::new(Vec::new());

#[no_mangle]
pub unsafe extern "C" fn facet_message(kind: *const c_char, _id: *const c_char, text: *const c_char) -> Status {
    let kind = name(kind).unwrap_or("message").trim_start_matches("OfxMessage");
    let text = if text.is_null() { String::new() } else { CStr::from_ptr(text).to_string_lossy().into_owned() };
    let mut m = lock(&MESSAGES);
    m.push(format!("{kind}: {text}"));
    let n = m.len();
    if n > 100 {
        m.drain(..n - 100);
    }
    // Questions are answered no: Facet does not stop to ask.
    if kind == "Question" {
        REPLY_NO
    } else {
        OK
    }
}
