//! LRU frame cache bounded by bytes, shared by all clip readers.

use facet_core::frame::Frame;
use std::collections::HashMap;
use std::sync::Arc;

/// (source id, frame index)
pub type Key = (u64, u64);

pub struct FrameCache {
    budget: usize,
    used: usize,
    tick: u64,
    map: HashMap<Key, (Arc<Frame>, u64)>,
}

impl FrameCache {
    pub fn new(budget_bytes: usize) -> FrameCache {
        FrameCache { budget: budget_bytes, used: 0, tick: 0, map: HashMap::new() }
    }

    pub fn get(&mut self, key: Key) -> Option<Arc<Frame>> {
        self.tick += 1;
        let t = self.tick;
        self.map.get_mut(&key).map(|(f, used)| {
            *used = t;
            f.clone()
        })
    }

    pub fn contains(&self, key: Key) -> bool {
        self.map.contains_key(&key)
    }

    pub fn insert(&mut self, key: Key, frame: Arc<Frame>) {
        self.tick += 1;
        let size = frame.byte_size();
        if let Some((old, _)) = self.map.insert(key, (frame, self.tick)) {
            self.used -= old.byte_size();
        }
        self.used += size;
        while self.used > self.budget && self.map.len() > 1 {
            let oldest = *self.map.iter().filter(|(k, _)| **k != key).min_by_key(|(_, (_, t))| *t).map(|(k, _)| k).unwrap();
            let (f, _) = self.map.remove(&oldest).unwrap();
            self.used -= f.byte_size();
        }
    }

    pub fn remove_source(&mut self, source: u64) {
        let keys: Vec<Key> = self.map.keys().filter(|k| k.0 == source).copied().collect();
        for k in keys {
            let (f, _) = self.map.remove(&k).unwrap();
            self.used -= f.byte_size();
        }
    }

    pub fn used_bytes(&self) -> usize {
        self.used
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> Arc<Frame> {
        Arc::new(Frame::from_rgba_f32(10, 10, vec![0.0; 400])) // 1600 bytes
    }

    #[test]
    fn evicts_least_recently_used_within_budget() {
        let mut c = FrameCache::new(4000);
        c.insert((1, 0), frame());
        c.insert((1, 1), frame());
        assert!(c.get((1, 0)).is_some()); // touch 0, so 1 is oldest
        c.insert((1, 2), frame());
        assert!(c.contains((1, 0)) && c.contains((1, 2)) && !c.contains((1, 1)));
        assert!(c.used_bytes() <= 4000);
        c.remove_source(1);
        assert!(c.is_empty() && c.used_bytes() == 0);
    }
}
