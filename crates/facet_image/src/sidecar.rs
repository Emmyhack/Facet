//! Star ratings and pick/reject flags in XMP sidecars, next to the media
//! (no catalog). Stars are `xmp:Rating` (0..5); a reject is `xmp:Rating="-1"`,
//! as Adobe and darktable write it; a pick is `facet:Flag="pick"`. An existing
//! sidecar is patched in place, so other applications' settings survive.

use std::path::{Path, PathBuf};

const NS_XMP: &str = "http://ns.adobe.com/xap/1.0/";
const NS_FACET: &str = "https://github.com/Emmyhack/Facet/ns/1.0/";
const NS_RDF: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Flag {
    #[default]
    None,
    Pick,
    Reject,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rating {
    /// 0..=5
    pub stars: u8,
    pub flag: Flag,
}

/// The sidecar of `media`: an existing `IMG.xmp` (Adobe) or `IMG.CR3.xmp`
/// (darktable), else `IMG.xmp`.
pub fn sidecar_path(media: &Path) -> PathBuf {
    let adobe = media.with_extension("xmp");
    let mut name = media.as_os_str().to_os_string();
    name.push(".xmp");
    let darktable = PathBuf::from(name);
    if !adobe.exists() && darktable.exists() {
        darktable
    } else {
        adobe
    }
}

/// Rating from XMP text (a sidecar or a file's embedded packet).
pub fn parse_rating(xmp: &str) -> Option<Rating> {
    let start = xmp.find('<')?;
    let doc = roxmltree::Document::parse(&xmp[start..]).ok()?;
    let mut rating: Option<i32> = None;
    let mut flag = Flag::None;
    for n in doc.descendants().filter(|n| n.is_element()) {
        for a in n.attributes() {
            match (a.namespace(), a.name()) {
                (Some(NS_XMP), "Rating") => rating = a.value().trim().parse::<f32>().ok().map(|v| v.round() as i32),
                (Some(NS_FACET), "Flag") if a.value() == "pick" => flag = Flag::Pick,
                _ => {}
            }
        }
        if n.tag_name().namespace() == Some(NS_XMP) && n.tag_name().name() == "Rating" {
            rating = n.text().and_then(|t| t.trim().parse::<f32>().ok()).map(|v| v.round() as i32);
        }
        if n.tag_name().namespace() == Some(NS_FACET) && n.tag_name().name() == "Flag" && n.text().map(str::trim) == Some("pick") {
            flag = Flag::Pick;
        }
    }
    if rating.is_none() && flag == Flag::None {
        return None;
    }
    Some(match rating.unwrap_or(0) {
        r if r < 0 => Rating { stars: 0, flag: Flag::Reject },
        r => Rating { stars: r.min(5) as u8, flag },
    })
}

/// The rating in `media`'s sidecar (None: no sidecar or no rating in it).
pub fn read_rating(media: &Path) -> Option<Rating> {
    let text = std::fs::read_to_string(sidecar_path(media)).ok()?;
    parse_rating(&text)
}

fn fresh(r: Rating) -> String {
    format!(
        "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n <rdf:RDF xmlns:rdf=\"{NS_RDF}\">\n  <rdf:Description rdf:about=\"\"\n    xmlns:xmp=\"{NS_XMP}\"\n    xmlns:facet=\"{NS_FACET}\"{}/>\n </rdf:RDF>\n</x:xmpmeta>\n<?xpacket end=\"w\"?>\n",
        attributes(r)
    )
}

fn attributes(r: Rating) -> String {
    let rating = if r.flag == Flag::Reject { -1 } else { r.stars.min(5) as i32 };
    let mut s = format!("\n    xmp:Rating=\"{rating}\"");
    if r.flag == Flag::Pick {
        s.push_str("\n    facet:Flag=\"pick\"");
    }
    s
}

/// End of the start tag beginning at `from` (the index of its '>').
fn start_tag_end(text: &str, from: usize) -> Option<usize> {
    let mut quote = None;
    for (i, c) in text[from..].char_indices() {
        match (quote, c) {
            (None, '"' | '\'') => quote = Some(c),
            (Some(q), c) if c == q => quote = None,
            (None, '>') => return Some(from + i),
            _ => {}
        }
    }
    None
}

/// Patch `text` (an existing sidecar) to hold rating `r`.
pub fn patch(text: &str, r: Rating) -> Option<String> {
    let offset = text.find('<')?;
    let body = &text[offset..];
    let doc = roxmltree::Document::parse(body).ok()?;
    let desc = doc.descendants().find(|n| n.is_element() && n.tag_name().namespace() == Some(NS_RDF) && n.tag_name().name() == "Description")?;
    // Cuts: our attributes on any element, and element forms of them.
    let mut cuts: Vec<std::ops::Range<usize>> = Vec::new();
    for n in doc.descendants().filter(|n| n.is_element()) {
        let tag = n.tag_name();
        if (tag.namespace() == Some(NS_XMP) && tag.name() == "Rating") || (tag.namespace() == Some(NS_FACET) && tag.name() == "Flag") {
            cuts.push(n.range());
            continue;
        }
        for a in n.attributes() {
            if (a.namespace() == Some(NS_XMP) && a.name() == "Rating") || (a.namespace() == Some(NS_FACET) && a.name() == "Flag") {
                // Include the whitespace before the attribute.
                let mut s = a.range().start;
                while s > 0 && body.as_bytes()[s - 1].is_ascii_whitespace() {
                    s -= 1;
                }
                cuts.push(s..a.range().end);
            }
        }
    }
    let tag_start = desc.range().start;
    let tag_end = start_tag_end(body, tag_start)?;
    let self_closing = body[..tag_end].ends_with('/');
    let insert_at = if self_closing { tag_end - 1 } else { tag_end };
    let tag_text = &body[tag_start..tag_end];
    let mut insert = String::new();
    if !tag_text.contains("xmlns:xmp=") {
        insert.push_str(&format!("\n    xmlns:xmp=\"{NS_XMP}\""));
    }
    if r.flag == Flag::Pick && !tag_text.contains("xmlns:facet=") {
        insert.push_str(&format!("\n    xmlns:facet=\"{NS_FACET}\""));
    }
    insert.push_str(&attributes(r));
    // Apply from the end so earlier offsets stay valid.
    let mut edits: Vec<(std::ops::Range<usize>, String)> = cuts.into_iter().map(|c| (c, String::new())).collect();
    edits.push((insert_at..insert_at, insert));
    edits.sort_by_key(|e| std::cmp::Reverse((e.0.start, e.0.end)));
    let mut out = body.to_string();
    for (range, with) in edits {
        out.replace_range(range, &with);
    }
    Some(format!("{}{}", &text[..offset], out))
}

/// Write `r` to `media`'s sidecar, patching an existing one. The media file
/// itself is never touched.
pub fn write_rating(media: &Path, r: Rating) -> std::io::Result<()> {
    let path = sidecar_path(media);
    let text = match std::fs::read_to_string(&path) {
        // An empty sidecar holds nothing to keep.
        Ok(existing) if existing.trim().is_empty() => fresh(r),
        Ok(existing) => patch(&existing, r).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{} is not XMP Facet can update", path.display())))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => fresh(r),
        Err(e) => return Err(e),
    };
    // Write then rename, so a crash never leaves half a sidecar.
    let tmp = path.with_extension("xmp.facet-tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, &path)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIGHTROOM: &str = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 7.0">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
    xmp:Rating="2"
    crs:Exposure2012="+0.35"
    crs:WhiteBalance="As Shot">
   <crs:ToneCurvePV2012>
    <rdf:Seq><rdf:li>0, 0</rdf:li><rdf:li>255, 255</rdf:li></rdf:Seq>
   </crs:ToneCurvePV2012>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"#;

    #[test]
    fn fresh_sidecar_round_trips() {
        for r in [Rating { stars: 0, flag: Flag::None }, Rating { stars: 4, flag: Flag::None }, Rating { stars: 3, flag: Flag::Pick }, Rating { stars: 0, flag: Flag::Reject }] {
            assert_eq!(parse_rating(&fresh(r)), Some(r));
        }
    }

    #[test]
    fn patching_keeps_other_settings() {
        assert_eq!(parse_rating(LIGHTROOM), Some(Rating { stars: 2, flag: Flag::None }));
        let r = Rating { stars: 5, flag: Flag::Pick };
        let p = patch(LIGHTROOM, r).unwrap();
        assert_eq!(parse_rating(&p), Some(r));
        assert!(p.contains(r#"crs:Exposure2012="+0.35""#) && p.contains("<rdf:li>255, 255</rdf:li>"));
        assert_eq!(p.matches("xmp:Rating").count(), 1);
        // Patching again replaces, never duplicates.
        let q = patch(&p, Rating { stars: 1, flag: Flag::None }).unwrap();
        assert_eq!(parse_rating(&q), Some(Rating { stars: 1, flag: Flag::None }));
        assert_eq!(q.matches("xmp:Rating").count(), 1);
        assert!(!q.contains("facet:Flag="));
        // Element form (some writers) and a self closing description.
        let element = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/"><xmp:Rating>3</xmp:Rating></rdf:Description></rdf:RDF></x:xmpmeta>"#;
        assert_eq!(parse_rating(element).unwrap().stars, 3);
        let e = patch(element, Rating { stars: 0, flag: Flag::Reject }).unwrap();
        assert_eq!(parse_rating(&e), Some(Rating { stars: 0, flag: Flag::Reject }));
        assert!(!e.contains("<xmp:Rating>"));
        let closed = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about=""/></rdf:RDF></x:xmpmeta>"#;
        let c = patch(closed, Rating { stars: 2, flag: Flag::Pick }).unwrap();
        assert_eq!(parse_rating(&c), Some(Rating { stars: 2, flag: Flag::Pick }));
    }

    #[test]
    fn sidecar_files() {
        let dir = std::env::temp_dir().join(format!("facet_sidecar_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let media = dir.join("IMG_0001.CR3");
        std::fs::write(&media, b"not really a raw").unwrap();
        assert_eq!(read_rating(&media), None);
        // darktable style sidecar is found and updated in place.
        let dt = dir.join("IMG_0001.CR3.xmp");
        std::fs::write(&dt, LIGHTROOM).unwrap();
        assert_eq!(sidecar_path(&media), dt);
        write_rating(&media, Rating { stars: 4, flag: Flag::None }).unwrap();
        assert_eq!(read_rating(&media).unwrap().stars, 4);
        assert!(std::fs::read_to_string(&dt).unwrap().contains("crs:WhiteBalance"));
        // New sidecars are Adobe style; the media file is untouched.
        let jpg = dir.join("IMG_0002.JPG");
        std::fs::write(&jpg, b"jpeg").unwrap();
        write_rating(&jpg, Rating { stars: 0, flag: Flag::Reject }).unwrap();
        assert!(dir.join("IMG_0002.xmp").exists());
        assert_eq!(read_rating(&jpg).unwrap().flag, Flag::Reject);
        assert_eq!(std::fs::read(&jpg).unwrap(), b"jpeg");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
