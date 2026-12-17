//! Keyframes: evaluating a grade at a frame.

use crate::grade::{Easing, Grade, Key, Layer, Operation, PhotoControls, Track};
use serde_json::Value;

/// Shape a 0..1 segment position by an easing curve.
pub fn ease(e: Easing, t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    match e {
        Easing::Linear => t,
        Easing::EaseIn => t * t,
        Easing::EaseOut => t * (2.0 - t),
        Easing::EaseInOut => t * t * (3.0 - 2.0 * t),
        Easing::Hold => 0.0,
    }
}

/// The value of a track at `frame` (held before the first and after the last key).
pub fn track_value(keys: &[Key], frame: u64) -> Option<f32> {
    let first = keys.first()?;
    if frame <= first.frame {
        return Some(first.value);
    }
    for w in keys.windows(2) {
        let (a, b) = (w[0], w[1]);
        if frame < b.frame {
            let t = (frame - a.frame) as f32 / (b.frame - a.frame).max(1) as f32;
            return Some(a.value + (b.value - a.value) * ease(a.easing, t));
        }
    }
    keys.last().map(|k| k.value)
}

/// Insert or replace the key at `frame`, keeping keys sorted.
pub fn set_key(keys: &mut Vec<Key>, frame: u64, value: f32, easing: Easing) {
    match keys.binary_search_by_key(&frame, |k| k.frame) {
        Ok(i) => {
            keys[i].value = value;
        }
        Err(i) => keys.insert(i, Key { frame, value, easing }),
    }
}

/// The layer as JSON with LUT operations stood in by a placeholder (their
/// data is large and not animatable), and the LUTs taken out.
fn to_json(layer: &Layer) -> Option<(Value, Vec<(usize, Operation)>)> {
    let mut l = layer.clone();
    let mut luts = Vec::new();
    for (i, op) in l.operations.iter_mut().enumerate() {
        if matches!(op, Operation::Lut(_)) {
            luts.push((i, std::mem::replace(op, Operation::Photo(PhotoControls::default()))));
        }
    }
    l.tracks.clear();
    Some((serde_json::to_value(&l).ok()?, luts))
}

fn from_json(v: Value, luts: Vec<(usize, Operation)>, tracks: &[Track]) -> Option<Layer> {
    let mut l: Layer = serde_json::from_value(v).ok()?;
    for (i, op) in luts {
        l.operations[i] = op;
    }
    l.tracks = tracks.to_vec();
    Some(l)
}

/// Read a numeric parameter of a layer by JSON pointer.
pub fn get_param(layer: &Layer, path: &str) -> Option<f32> {
    let (v, _) = to_json(layer)?;
    v.pointer(path)?.as_f64().map(|f| f as f32)
}

/// Every numeric parameter of a layer: (JSON pointer, value). LUT data excluded.
pub fn numeric_leaves(layer: &Layer) -> Vec<(String, f32)> {
    fn walk(v: &Value, path: &mut String, out: &mut Vec<(String, f32)>) {
        match v {
            Value::Number(n) => out.push((path.clone(), n.as_f64().unwrap_or(0.0) as f32)),
            Value::Array(a) => {
                for (i, x) in a.iter().enumerate() {
                    let len = path.len();
                    path.push_str(&format!("/{i}"));
                    walk(x, path, out);
                    path.truncate(len);
                }
            }
            Value::Object(o) => {
                for (k, x) in o {
                    let len = path.len();
                    path.push('/');
                    path.push_str(&k.replace('~', "~0").replace('/', "~1"));
                    walk(x, path, out);
                    path.truncate(len);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    if let Some((v, luts)) = to_json(layer) {
        walk(&v, &mut String::new(), &mut out);
        // The LUT placeholders are not parameters.
        out.retain(|(p, _)| !luts.iter().any(|(i, _)| p.starts_with(&format!("/operations/{i}/"))));
        // Ids are not parameters either.
        out.retain(|(p, _)| p != "/id");
    }
    out
}

/// Fold an edit made on the displayed layer (`shown`, which is `layer.at(frame)`)
/// back into `layer`. Changed parameters that are keyframed get a key at
/// `frame`; with `auto_key`, other changed parameters start a track too;
/// everything else changes the static value. Tracks whose parameter no longer
/// exists (an operation was removed) are dropped.
pub fn record_edit(layer: &mut Layer, shown: &Layer, edited: &Layer, frame: u64, auto_key: bool) {
    let before: std::collections::HashMap<String, f32> = numeric_leaves(shown).into_iter().collect();
    let after = numeric_leaves(edited);
    let tracks = std::mem::take(&mut layer.tracks);
    *layer = edited.clone();
    layer.tracks = tracks;
    for (path, value) in &after {
        let changed = before.get(path).map(|b| b != value).unwrap_or(false);
        if !changed {
            continue;
        }
        match layer.tracks.iter_mut().find(|t| &t.path == path) {
            Some(t) => set_key(&mut t.keys, frame, *value, Easing::Linear),
            None if auto_key => layer.tracks.push(Track { path: path.clone(), keys: vec![Key { frame, value: *value, easing: Easing::Linear }] }),
            None => {}
        }
    }
    let paths: std::collections::HashSet<&String> = after.iter().map(|(p, _)| p).collect();
    layer.tracks.retain(|t| paths.contains(&t.path));
}

/// Key every parameter of the layer at `frame` with its current value.
pub fn key_all(layer: &mut Layer, frame: u64) {
    let shown = layer.at(frame);
    for (path, value) in numeric_leaves(&shown) {
        if path == "/opacity" || path.starts_with("/operations/") || path.starts_with("/mask/") {
            match layer.tracks.iter_mut().find(|t| t.path == path) {
                Some(t) => set_key(&mut t.keys, frame, value, Easing::Linear),
                None => layer.tracks.push(Track { path, keys: vec![Key { frame, value, easing: Easing::Linear }] }),
            }
        }
    }
}

/// Remove the keys at `frame`; tracks left without keys are removed (their
/// parameter keeps the value it had there).
pub fn remove_keys_at(layer: &mut Layer, frame: u64) {
    let shown = layer.at(frame);
    let (mut v, luts) = match to_json(&shown) {
        Some(x) => x,
        None => return,
    };
    for t in &mut layer.tracks {
        t.keys.retain(|k| k.frame != frame);
    }
    let emptied: Vec<String> = layer.tracks.iter().filter(|t| t.keys.is_empty()).map(|t| t.path.clone()).collect();
    layer.tracks.retain(|t| !t.keys.is_empty());
    // Static values of emptied tracks keep their value at `frame`.
    if !emptied.is_empty() {
        // Rebuild from the static layer with the emptied paths set to their shown values.
        let Some((mut base, _)) = to_json(layer) else { return };
        for p in &emptied {
            if let (Some(val), Some(slot)) = (v.pointer_mut(p).map(|x| x.take()), base.pointer_mut(p)) {
                *slot = val;
            }
        }
        if let Some(l) = from_json(base, luts, &layer.tracks) {
            *layer = l;
        }
    }
}

/// Frames that have a key on any track, sorted.
pub fn key_frames(layer: &Layer) -> Vec<u64> {
    let mut f: Vec<u64> = layer.tracks.iter().flat_map(|t| t.keys.iter().map(|k| k.frame)).collect();
    f.sort_unstable();
    f.dedup();
    f
}

impl Layer {
    /// This layer with every keyframed parameter set to its value at `frame`.
    pub fn at(&self, frame: u64) -> Layer {
        if self.tracks.iter().all(|t| t.keys.is_empty()) {
            return self.clone();
        }
        let Some((mut v, luts)) = to_json(self) else { return self.clone() };
        for t in &self.tracks {
            if let (Some(value), Some(slot)) = (track_value(&t.keys, frame), v.pointer_mut(&t.path)) {
                if slot.is_number() {
                    *slot = Value::from(value as f64);
                }
            }
        }
        from_json(v, luts, &self.tracks).unwrap_or_else(|| self.clone())
    }
}

impl Grade {
    /// The grade as it renders at `frame`.
    pub fn at(&self, frame: u64) -> Grade {
        Grade { layers: self.layers.iter().map(|l| l.at(frame)).collect() }
    }

    pub fn is_animated(&self) -> bool {
        self.layers.iter().any(|l| l.tracks.iter().any(|t| t.keys.len() > 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grade::*;

    #[test]
    fn easing_curves_meet_their_ends() {
        for e in [Easing::Linear, Easing::EaseIn, Easing::EaseOut, Easing::EaseInOut] {
            assert_eq!(ease(e, 0.0), 0.0);
            assert!((ease(e, 1.0) - 1.0).abs() < 1e-6);
            // Monotone.
            let mut last = 0.0;
            for i in 0..=100 {
                let v = ease(e, i as f32 / 100.0);
                assert!(v >= last);
                last = v;
            }
        }
        assert!(ease(Easing::EaseIn, 0.5) < 0.5 && ease(Easing::EaseOut, 0.5) > 0.5);
    }

    #[test]
    fn tracks_interpolate_and_hold() {
        let mut keys = Vec::new();
        set_key(&mut keys, 10, 1.0, Easing::Linear);
        set_key(&mut keys, 0, 0.0, Easing::Linear);
        set_key(&mut keys, 20, 3.0, Easing::Hold);
        set_key(&mut keys, 10, 2.0, Easing::Hold); // replaces, keeps easing
        assert_eq!(keys.iter().map(|k| k.frame).collect::<Vec<_>>(), [0, 10, 20]);
        assert_eq!(track_value(&keys, 5), Some(1.0));
        assert_eq!(track_value(&keys, 15), Some(2.5)); // replacing kept the linear easing
        keys[1].easing = Easing::Hold;
        assert_eq!(track_value(&keys, 15), Some(2.0)); // held
        assert_eq!(track_value(&keys, 25), Some(3.0));
        assert_eq!(track_value(&[], 3), None);
    }

    #[test]
    fn layer_parameters_animate_by_path() {
        let mut layer = Layer { operations: vec![Operation::Primaries(Primaries::default())], ..Default::default() };
        layer.tracks.push(Track { path: "/operations/0/exposure".into(), keys: vec![Key { frame: 0, value: 0.0, easing: Easing::Linear }, Key { frame: 24, value: 2.0, easing: Easing::Linear }] });
        layer.tracks.push(Track { path: "/operations/0/lift/rgb/1".into(), keys: vec![Key { frame: 0, value: 0.1, ..Default::default() }] });
        layer.tracks.push(Track { path: "/opacity".into(), keys: vec![Key { frame: 0, value: 1.0, ..Default::default() }, Key { frame: 24, value: 0.5, ..Default::default() }] });
        let at = layer.at(12);
        let Operation::Primaries(p) = &at.operations[0] else { panic!() };
        assert!((p.exposure - 1.0).abs() < 1e-6);
        assert!((p.lift.rgb[1] - 0.1).abs() < 1e-6);
        assert!((at.opacity - 0.75).abs() < 1e-6);
        assert_eq!(get_param(&layer, "/operations/0/contrast"), Some(1.0));
        let g = Grade { layers: vec![layer] };
        assert!(g.is_animated());
    }

    #[test]
    fn edits_on_animated_layers_become_keys() {
        let mut layer = Layer { operations: vec![Operation::Primaries(Primaries::default())], ..Default::default() };
        // Static edit with no tracks: changes the value.
        let shown = layer.at(0);
        let mut edited = shown.clone();
        let Operation::Primaries(p) = &mut edited.operations[0] else { panic!() };
        p.exposure = 0.5;
        record_edit(&mut layer, &shown, &edited, 0, false);
        assert!(layer.tracks.is_empty());
        assert_eq!(get_param(&layer, "/operations/0/exposure"), Some(0.5));
        // Key everything at 0, then edit at frame 20: exposure gets a key there.
        key_all(&mut layer, 0);
        assert!(layer.tracks.iter().any(|t| t.path == "/operations/0/exposure"));
        assert!(layer.tracks.iter().all(|t| t.path != "/id"));
        let shown = layer.at(20);
        let mut edited = shown.clone();
        let Operation::Primaries(p) = &mut edited.operations[0] else { panic!() };
        p.exposure = 2.5;
        record_edit(&mut layer, &shown, &edited, 20, false);
        let Operation::Primaries(p) = &layer.at(10).operations[0] else { panic!() };
        assert!((p.exposure - 1.5).abs() < 1e-6);
        assert_eq!(key_frames(&layer), vec![0, 20]);
        // Removing the keys at 20 leaves exposure keyed at 0 only.
        remove_keys_at(&mut layer, 20);
        assert_eq!(key_frames(&layer), vec![0]);
        // Removing the last keys keeps the values they had.
        remove_keys_at(&mut layer, 0);
        assert!(layer.tracks.is_empty());
        assert_eq!(get_param(&layer, "/operations/0/exposure"), Some(0.5));
        // Removing an operation drops its tracks.
        key_all(&mut layer, 0);
        let shown = layer.at(0);
        let mut edited = shown.clone();
        edited.operations.clear();
        record_edit(&mut layer, &shown, &edited, 0, false);
        assert!(layer.tracks.iter().all(|t| !t.path.starts_with("/operations")));
    }
}
