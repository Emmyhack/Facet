//! Keyframes: evaluating a grade at a frame.

use crate::grade::{Easing, Grade, Key, Layer};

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

/// Read a numeric parameter of a layer by JSON pointer.
pub fn get_param(layer: &Layer, path: &str) -> Option<f32> {
    let v = serde_json::to_value(layer).ok()?;
    v.pointer(path)?.as_f64().map(|f| f as f32)
}

impl Layer {
    /// This layer with every keyframed parameter set to its value at `frame`.
    pub fn at(&self, frame: u64) -> Layer {
        if self.tracks.iter().all(|t| t.keys.is_empty()) {
            return self.clone();
        }
        let Ok(mut v) = serde_json::to_value(self) else { return self.clone() };
        for t in &self.tracks {
            if let (Some(value), Some(slot)) = (track_value(&t.keys, frame), v.pointer_mut(&t.path)) {
                if slot.is_number() {
                    *slot = serde_json::Value::from(value as f64);
                }
            }
        }
        serde_json::from_value(v).unwrap_or_else(|_| self.clone())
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
}
