//! A small mutation fuzzer for Facet's parsers, run by ordinary `cargo test`
//! on stable Rust (no extra tools), so CI exercises every parser with
//! malformed input on each push.
//!
//! Each target starts from valid seed inputs and feeds the parser thousands
//! of mutations of them: bit flips, byte changes, truncation, insertion,
//! deletion, duplication of a block, and splices between seeds. The parser
//! may reject an input however it likes; it must not panic. A panicking
//! input is written to the system temp folder and named in the failure, so
//! it can be replayed.
//!
//! The run is deterministic for a given seed. `FACET_FUZZ_ITERS` sets the
//! iterations per target (default 3000) for longer local runs, and
//! `FACET_FUZZ_SEED` picks another sequence.

use std::panic::{catch_unwind, AssertUnwindSafe};

/// xorshift64*: fast, deterministic, good enough to pick mutations.
pub struct Rng(u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// A number in 0..n (0 when n is 0).
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() % n as u64) as usize
        }
    }
}

/// Bytes that often matter to parsers: boundaries, separators, digits.
const INTERESTING: &[u8] = &[0, 1, 0x7f, 0x80, 0xff, b'0', b'9', b'-', b'.', b'e', b' ', b'\n', b'"', b'{', b'}', b'[', b']', b',', b':', b'<', b'>', b'/'];

fn mutate(rng: &mut Rng, input: &mut Vec<u8>, seeds: &[&[u8]]) {
    for _ in 0..1 + rng.below(4) {
        let len = input.len();
        match rng.below(9) {
            0 if len > 0 => {
                let i = rng.below(len);
                input[i] ^= 1 << rng.below(8);
            }
            1 if len > 0 => {
                let i = rng.below(len);
                input[i] = rng.next_u64() as u8;
            }
            2 if len > 0 => {
                let i = rng.below(len);
                input[i] = INTERESTING[rng.below(INTERESTING.len())];
            }
            3 => input.truncate(rng.below(len + 1)),
            4 => {
                let i = rng.below(len + 1);
                let b = if rng.below(2) == 0 { INTERESTING[rng.below(INTERESTING.len())] } else { rng.next_u64() as u8 };
                input.insert(i, b);
            }
            5 if len > 0 => {
                let i = rng.below(len);
                let n = 1 + rng.below((len - i).min(64));
                input.drain(i..i + n);
            }
            6 if len > 0 => {
                // Repeat a block (long fields, nesting, counts).
                let i = rng.below(len);
                let n = 1 + rng.below((len - i).min(64));
                let block: Vec<u8> = input[i..i + n].to_vec();
                let at = rng.below(len + 1);
                input.splice(at..at, block);
            }
            7 if len > 0 => {
                // Large or extreme numbers in place of a byte.
                let i = rng.below(len);
                let s: &[u8] = [&b"99999999999"[..], b"-1", b"1e309", b"NaN", b"4294967296", b"0"][rng.below(6)];
                input.splice(i..i + 1, s.iter().copied());
            }
            8 if !seeds.is_empty() => {
                // Splice: our head, another seed's tail.
                let other = seeds[rng.below(seeds.len())];
                let cut = rng.below(len + 1);
                let from = rng.below(other.len() + 1);
                input.truncate(cut);
                input.extend_from_slice(&other[from..]);
            }
            _ => {}
        }
    }
}

/// Iterations per target: `FACET_FUZZ_ITERS`, default 3000.
pub fn iterations() -> usize {
    std::env::var("FACET_FUZZ_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(3000)
}

fn rng_for(name: &str) -> Rng {
    let seed = std::env::var("FACET_FUZZ_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0x5EED_FACE_u64);
    Rng(seed ^ name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)) | 1)
}

/// Run `target` on the seeds and on byte-level mutations of them; panic
/// (naming a saved reproducer) if `target` panics on any input. `name`
/// labels the target in messages and reproducer files.
pub fn run(name: &str, seeds: &[&[u8]], target: impl Fn(&[u8])) {
    run_with(name, seeds, |rng, input| mutate(rng, input, seeds), target);
}

/// As [`run`], with the caller's mutator (structure-aware fuzzing: the
/// mutator edits a parsed form and writes it back as bytes).
pub fn run_with(name: &str, seeds: &[&[u8]], mutator: impl Fn(&mut Rng, &mut Vec<u8>), target: impl Fn(&[u8])) {
    let mut rng = rng_for(name);
    let mut failure = None;
    let mut input = Vec::new();
    for i in 0..seeds.len() + iterations() {
        input.clear();
        if i < seeds.len() {
            input.extend_from_slice(seeds[i]);
        } else {
            input.extend_from_slice(seeds[rng.below(seeds.len())]);
            mutator(&mut rng, &mut input);
        }
        if let Err(e) = catch_unwind(AssertUnwindSafe(|| target(&input))) {
            let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            failure = Some((i, msg, input.clone()));
            break;
        }
    }
    if let Some((i, msg, input)) = failure {
        let path = std::env::temp_dir().join(format!("facet_fuzz_{name}_{i}.bin"));
        std::fs::write(&path, &input).ok();
        panic!("fuzz target {name} panicked on input {i} ({} bytes, saved to {}): {msg}", input.len(), path.display());
    }
}

/// As [`run`], for parsers of text: inputs that are not UTF-8 are passed
/// through lossily, so every mutation reaches the parser.
pub fn run_text(name: &str, seeds: &[&str], target: impl Fn(&str)) {
    let bytes: Vec<&[u8]> = seeds.iter().map(|s| s.as_bytes()).collect();
    run(name, &bytes, |b| target(&String::from_utf8_lossy(b)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_a_panic_and_saves_the_input() {
        let r = catch_unwind(|| run("selftest", &[b"abc"], |b| assert!(!b.contains(&b'!'), "bang")));
        let msg = *r.unwrap_err().downcast::<String>().unwrap();
        assert!(msg.contains("selftest") && msg.contains("bang"), "{msg}");
        let path = msg.split("saved to ").nth(1).unwrap().split(')').next().unwrap();
        assert!(std::fs::read(path).unwrap().contains(&b'!'));
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn mutations_are_deterministic() {
        let seen = |_: ()| {
            let out = std::sync::Mutex::new(Vec::new());
            run("determinism", &[b"hello world"], |b| out.lock().unwrap().push(b.to_vec()));
            out.into_inner().unwrap()
        };
        let (a, b) = (seen(()), seen(()));
        assert_eq!(a, b);
        assert!(a.iter().any(|x| x.as_slice() != b"hello world"));
    }
}
