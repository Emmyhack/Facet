//! File naming templates for batch export.
//!
//! Tokens: {name} (source file name without extension), {seq} or {seq:4}
//! (position in the batch, zero padded), {date} (YYYY-MM-DD), {time}
//! (HHMMSS), {year} {month} {day}, {camera}, {rating}, {width} {height}
//! (output size). Unknown tokens stay as written.

use facet_image::metadata::DateTime;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

pub struct NameInfo<'a> {
    pub name: &'a str,
    pub seq: usize,
    pub time: Option<DateTime>,
    pub camera: &'a str,
    pub rating: u8,
    pub width: u32,
    pub height: u32,
}

pub const TOKENS: &str = "{name} {seq} {seq:3} {date} {time} {year} {month} {day} {camera} {rating} {width} {height}";

pub fn render(template: &str, i: &NameInfo) -> String {
    let mut out = String::new();
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let Some(close) = rest[open..].find('}') else {
            out.push_str(&rest[open..]);
            rest = "";
            break;
        };
        let token = &rest[open + 1..open + close];
        let t = i.time;
        let value = match token.split_once(':') {
            Some(("seq", pad)) => pad.parse::<usize>().ok().map(|p| format!("{:0p$}", i.seq)),
            _ => match token {
                "name" => Some(i.name.to_string()),
                "seq" => Some(i.seq.to_string()),
                "date" => Some(t.map(|t| format!("{:04}-{:02}-{:02}", t.year, t.month, t.day)).unwrap_or_else(|| "nodate".into())),
                "time" => Some(t.map(|t| format!("{:02}{:02}{:02}", t.hour, t.minute, t.second)).unwrap_or_else(|| "notime".into())),
                "year" => Some(t.map(|t| format!("{:04}", t.year)).unwrap_or_default()),
                "month" => Some(t.map(|t| format!("{:02}", t.month)).unwrap_or_default()),
                "day" => Some(t.map(|t| format!("{:02}", t.day)).unwrap_or_default()),
                "camera" => Some(i.camera.to_string()),
                "rating" => Some(i.rating.to_string()),
                "width" => Some(i.width.to_string()),
                "height" => Some(i.height.to_string()),
                _ => None,
            },
        };
        match value {
            Some(v) => out.push_str(&v),
            None => out.push_str(&rest[open..=open + close]),
        }
        rest = &rest[open + close + 1..];
    }
    out.push_str(rest);
    sanitize(&out)
}

/// A file name safe on every platform (no separators or reserved characters).
pub fn sanitize(s: &str) -> String {
    let cleaned: String = s.chars().map(|c| if c.is_control() || "/\\:*?\"<>|".contains(c) { '_' } else { c }).collect();
    let trimmed = cleaned.trim().trim_matches('.').trim();
    if trimmed.is_empty() {
        "untitled".into()
    } else {
        trimmed.to_string()
    }
}

/// `dir/base.ext`, or `dir/base_2.ext` and so on when the name is taken on
/// disk or earlier in the batch.
pub fn unique_path(dir: &Path, base: &str, ext: &str, taken: &mut HashSet<PathBuf>) -> PathBuf {
    let mut n = 1;
    loop {
        let name = if n == 1 { format!("{base}.{ext}") } else { format!("{base}_{n}.{ext}") };
        let p = dir.join(name);
        if !p.exists() && !taken.contains(&p) {
            taken.insert(p.clone());
            return p;
        }
        n += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info() -> NameInfo<'static> {
        NameInfo { name: "IMG_0042", seq: 7, time: Some(DateTime { year: 2026, month: 3, day: 9, hour: 14, minute: 5, second: 0 }), camera: "X-T5", rating: 4, width: 2048, height: 1365 }
    }

    #[test]
    fn tokens() {
        assert_eq!(render("{name}", &info()), "IMG_0042");
        assert_eq!(render("{date}_{seq:4}_{camera}", &info()), "2026-03-09_0007_X-T5");
        assert_eq!(render("{year}/{month} {time} {rating}* {width}x{height}", &info()), "2026_03 140500 4_ 2048x1365");
        assert_eq!(render("{unknown}-{seq}", &info()), "{unknown}-7");
        assert_eq!(render("{name", &info()), "{name");
        let none = NameInfo { time: None, ..info() };
        assert_eq!(render("{date}", &none), "nodate");
        assert_eq!(render("  ..  ", &none), "untitled");
    }

    #[test]
    fn unique_names() {
        let dir = std::env::temp_dir().join(format!("facet_naming_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.jpg"), b"").unwrap();
        let mut taken = HashSet::new();
        assert_eq!(unique_path(&dir, "a", "jpg", &mut taken), dir.join("a_2.jpg"));
        assert_eq!(unique_path(&dir, "a", "jpg", &mut taken), dir.join("a_3.jpg"));
        assert_eq!(unique_path(&dir, "b", "jpg", &mut taken), dir.join("b.jpg"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
