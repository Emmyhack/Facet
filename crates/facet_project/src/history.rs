//! Snapshot based undo/redo.
//!
//! Every parameter change records the state before it. Continuous gestures
//! (dragging a slider or wheel) are coalesced: only the state at the start of
//! the gesture is recorded, so one drag is one undo step. Snapshots are cheap
//! because LUT data inside grades is shared through `Arc`.

pub struct History<T: Clone + PartialEq> {
    undo: Vec<(String, T)>,
    redo: Vec<(String, T)>,
    limit: usize,
    gesture: Option<(String, T)>,
}

impl<T: Clone + PartialEq> History<T> {
    pub fn new(limit: usize) -> Self {
        History { undo: Vec::new(), redo: Vec::new(), limit: limit.max(1), gesture: None }
    }

    /// Record `before` as an undo step for a discrete change.
    pub fn record(&mut self, label: &str, before: &T, after: &T) {
        if before == after {
            return;
        }
        self.push(label.to_string(), before.clone());
    }

    fn push(&mut self, label: String, before: T) {
        self.undo.push((label, before));
        if self.undo.len() > self.limit {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    /// Start a continuous change (drag). Repeated calls during the same gesture are ignored.
    pub fn begin_gesture(&mut self, label: &str, state: &T) {
        if self.gesture.is_none() {
            self.gesture = Some((label.to_string(), state.clone()));
        }
    }

    /// Finish a gesture; records one undo step if the state changed.
    pub fn end_gesture(&mut self, state: &T) {
        if let Some((label, before)) = self.gesture.take() {
            if &before != state {
                self.push(label, before);
            }
        }
    }

    pub fn in_gesture(&self) -> bool {
        self.gesture.is_some()
    }

    /// Undo: returns the state to restore. `current` goes on the redo stack.
    pub fn undo(&mut self, current: &T) -> Option<T> {
        self.end_gesture(current);
        let (label, prev) = self.undo.pop()?;
        self.redo.push((label, current.clone()));
        Some(prev)
    }

    pub fn redo(&mut self, current: &T) -> Option<T> {
        let (label, next) = self.redo.pop()?;
        self.undo.push((label, current.clone()));
        Some(next)
    }

    pub fn undo_label(&self) -> Option<&str> {
        self.undo.last().map(|(l, _)| l.as_str())
    }

    pub fn redo_label(&self) -> Option<&str> {
        self.redo.last().map(|(l, _)| l.as_str())
    }

    pub fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
        self.gesture = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undo_redo_discrete() {
        let mut h = History::new(10);
        let mut s = 0;
        for v in 1..=3 {
            h.record("set", &s, &v);
            s = v;
        }
        s = h.undo(&s).unwrap();
        assert_eq!(s, 2);
        s = h.undo(&s).unwrap();
        assert_eq!(s, 1);
        s = h.redo(&s).unwrap();
        assert_eq!(s, 2);
        // A new change clears redo.
        h.record("set", &s, &9);
        s = 9;
        assert!(h.redo(&s).is_none());
        assert_eq!(h.undo(&s), Some(2));
    }

    #[test]
    fn gesture_is_one_step() {
        let mut h = History::new(10);
        let mut s = 0.0f32;
        for i in 0..50 {
            h.begin_gesture("drag", &s);
            s = i as f32 * 0.1;
        }
        h.end_gesture(&s);
        assert_eq!(h.undo(&s), Some(0.0));
        assert!(h.undo(&0.0).is_none());
    }

    #[test]
    fn no_op_changes_are_not_recorded() {
        let mut h = History::new(10);
        h.record("same", &1, &1);
        h.begin_gesture("drag", &1);
        h.end_gesture(&1);
        assert!(h.undo(&1).is_none());
    }

    #[test]
    fn limit_drops_oldest() {
        let mut h = History::new(2);
        h.record("a", &0, &1);
        h.record("b", &1, &2);
        h.record("c", &2, &3);
        assert_eq!(h.undo(&3), Some(2));
        assert_eq!(h.undo(&2), Some(1));
        assert_eq!(h.undo(&1), None);
    }
}
