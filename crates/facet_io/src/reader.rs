//! Background clip reader: decodes on its own thread and fills the shared
//! cache, prefetching ahead of the playhead during playback.

use crate::cache::FrameCache;
use crate::decode::VideoDecoder;
use crate::{IoError, MediaInfo};
use facet_core::frame::Frame;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

/// Frames decoded ahead of the playhead while playing.
pub const LOOKAHEAD: u64 = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Want {
    pub index: u64,
    pub playing: bool,
    pub reverse: bool,
}

enum Msg {
    Want(Want),
    Quit,
}

pub struct ClipReader {
    source: u64,
    info: MediaInfo,
    cache: Arc<Mutex<FrameCache>>,
    tx: Sender<Msg>,
    handle: Option<JoinHandle<()>>,
    error: Arc<Mutex<Option<String>>>,
    still: bool,
    /// Set when the reader goes away, so a still still decoding is dropped.
    closed: Arc<AtomicBool>,
}

impl ClipReader {
    /// Open `path`. `source` must be unique per clip (it keys the cache).
    pub fn open(path: &Path, source: u64, cache: Arc<Mutex<FrameCache>>) -> Result<ClipReader, IoError> {
        Self::open_with(path, source, cache, &facet_image::RawOptions::default())
    }

    /// As [`open`](Self::open), developing camera RAW files with `raw`.
    pub fn open_with(path: &Path, source: u64, cache: Arc<Mutex<FrameCache>>, raw: &facet_image::RawOptions) -> Result<ClipReader, IoError> {
        let (tx, rx) = channel();
        let error = Arc::new(Mutex::new(None));
        let closed = Arc::new(AtomicBool::new(false));
        if crate::is_still(path) {
            // The header now (cheap, and it reports unreadable files); the
            // pixels on a thread, as a 36 MP JPEG takes ~0.15 s and a RAW ~1 s.
            // `get` returns None until they arrive. The thread is not joined:
            // a reader dropped mid-decode just discards the result.
            let info = crate::still_media_info(&facet_image::probe(path)?);
            if cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).contains((source, 0)) {
                return Ok(ClipReader { source, info, cache, tx, handle: None, error, still: true, closed });
            }
            let (wcache, werror, wclosed, wpath, raw) = (cache.clone(), error.clone(), closed.clone(), path.to_path_buf(), *raw);
            std::thread::Builder::new()
                .name("facet-still".into())
                .spawn(move || {
                    // A decoder panic on a malformed file reports as an error.
                    let loaded = catch(|| facet_image::load_with(&wpath, &raw).map_err(|e| e.to_string()));
                    // Checked under the cache lock, which Drop takes after
                    // setting `closed`: no frame lands after the reader is gone.
                    let mut cache = wcache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    if wclosed.load(Ordering::SeqCst) {
                        return;
                    }
                    match loaded {
                        Ok(still) => cache.insert((source, 0), Arc::new(still.frame)),
                        Err(e) => *werror.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(format!("Could not read {}: {e}", wpath.display())),
                    }
                })
                .map_err(|e| IoError::Other(e.to_string()))?;
            return Ok(ClipReader { source, info, cache, tx, handle: None, error, still: true, closed });
        }
        // FFmpeg contexts are not Send, so the decoder is created on its thread
        // and reports back the clip info (or the open error).
        let (info_tx, info_rx) = channel();
        let (wcache, werror, wpath) = (cache.clone(), error.clone(), path.to_path_buf());
        let handle = std::thread::Builder::new()
            .name("facet-decode".into())
            .spawn(move || match VideoDecoder::open(&wpath) {
                Ok(decoder) => {
                    let _ = info_tx.send(Ok(decoder.info().clone()));
                    let (error, path) = (werror.clone(), wpath.clone());
                    if let Err(why) = catch(move || {
                        Worker { decoder, source, cache: wcache, error: werror, path: wpath }.run(rx);
                        Ok(())
                    }) {
                        *error.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(format!("Could not read {}: {why}", path.display()));
                    }
                }
                Err(e) => {
                    let _ = info_tx.send(Err(e));
                }
            })
            .map_err(|e| IoError::Other(e.to_string()))?;
        let info = info_rx.recv().map_err(|e| IoError::Other(e.to_string()))??;
        Ok(ClipReader { source, info, cache, tx, handle: Some(handle), error, still: false, closed })
    }

    pub fn info(&self) -> &MediaInfo {
        &self.info
    }

    /// Ask for a frame (non blocking). The newest request wins.
    pub fn request(&self, want: Want) {
        if !self.still {
            let _ = self.tx.send(Msg::Want(want));
        }
    }

    /// A cached frame, if decoded already.
    pub fn get(&self, index: u64) -> Option<Arc<Frame>> {
        let index = if self.still { 0 } else { index };
        self.cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get((self.source, index))
    }

    /// Block until `index` is decoded (export, tests).
    pub fn wait(&self, index: u64) -> Result<Arc<Frame>, IoError> {
        if let Some(f) = self.get(index) {
            return Ok(f);
        }
        self.request(Want { index, playing: false, reverse: false });
        loop {
            if let Some(f) = self.get(index) {
                return Ok(f);
            }
            if let Some(e) = self.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take() {
                return Err(IoError::Other(e));
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    pub fn last_error(&self) -> Option<String> {
        self.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }
}

impl Drop for ClipReader {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::SeqCst);
        let _ = self.tx.send(Msg::Quit);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove_source(self.source);
    }
}

struct Worker {
    decoder: VideoDecoder,
    source: u64,
    cache: Arc<Mutex<FrameCache>>,
    error: Arc<Mutex<Option<String>>>,
    path: PathBuf,
}

impl Worker {
    fn cached(&self, i: u64) -> bool {
        self.cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).contains((self.source, i))
    }

    fn store(&self, i: u64, f: Frame) {
        self.cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert((self.source, i), Arc::new(f));
    }

    fn fail(&self, e: IoError) {
        *self.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(format!("{}: {e}", self.path.display()));
    }

    fn run(mut self, rx: Receiver<Msg>) {
        let last = self.decoder.info().frame_count.saturating_sub(1);
        let mut want: Option<Want> = None;
        loop {
            // Take the newest message; block only when there is nothing to do.
            let msg = if want.is_none() { rx.recv().ok() } else { None };
            let mut latest = match msg {
                Some(Msg::Quit) | None if want.is_none() => return,
                Some(Msg::Want(w)) => Some(w),
                _ => None,
            };
            loop {
                match rx.try_recv() {
                    Ok(Msg::Want(w)) => latest = Some(w),
                    Ok(Msg::Quit) | Err(TryRecvError::Disconnected) => return,
                    Err(TryRecvError::Empty) => break,
                }
            }
            if let Some(w) = latest {
                want = Some(w);
            }
            let Some(w) = want else { continue };
            let target = w.index.min(last);
            if !self.cached(target) {
                match self.decoder.frame_at(target) {
                    Ok(f) => self.store(target, f),
                    Err(e) => {
                        self.fail(e);
                        want = None;
                        continue;
                    }
                }
            }
            if !w.playing {
                want = None;
                continue;
            }
            // Prefetch one frame per loop iteration so new requests stay responsive.
            let next =
                (1..=LOOKAHEAD).map(|k| if w.reverse { target.checked_sub(k) } else { Some(target + k).filter(|i| *i <= last) }).take_while(|i| i.is_some()).flatten().find(|i| !self.cached(*i));
            match next {
                Some(i) => {
                    // frame_at decodes sequentially when the decoder already sits at
                    // `i` and seeks otherwise (reverse play, gaps in the cache).
                    match self.decoder.frame_at(i) {
                        Ok(f) => self.store(i, f),
                        Err(e) => {
                            self.fail(e);
                            want = None;
                        }
                    }
                }
                None => {
                    // Everything ahead is cached: wait for the playhead to move.
                    want = None;
                }
            }
        }
    }
}

/// Run `f`, turning a panic into an error with its message.
fn catch<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|e| {
        let why = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
        Err(format!("the decoder failed ({why})"))
    })
}
