//! JPEG ExtendedXMP (XMP Specification Part 3, 1.1.3.1).
//!
//! A JPEG APP1 segment holds at most 65533 bytes, so a larger XMP packet is
//! split: the StandardXMP packet stays in the usual `xap/1.0` segment and
//! names, in `xmpNote:HasExtendedXMP`, a GUID (the MD5 of the ExtendedXMP
//! packet, in upper case hex). The ExtendedXMP packet follows in one or more
//! `xmp/extension` segments, each carrying the GUID, the full length and the
//! offset of its piece.
//!
//! Facet keeps one XMP packet per still: [`merge`] folds the extension back
//! into the standard packet on import, and [`split`] divides it again on
//! export, moving the largest properties (histories, thumbnails) out of the
//! standard packet until it fits.

use roxmltree::{Document, Node};
use std::fmt::Write as _;

/// Signature of the StandardXMP segment.
pub const STANDARD_SIGNATURE: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
/// Signature of an ExtendedXMP segment.
pub const EXTENSION_SIGNATURE: &[u8] = b"http://ns.adobe.com/xmp/extension/\0";

const NS_RDF: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
const NS_NOTE: &str = "http://ns.adobe.com/xmp/note/";

/// Largest JPEG segment payload (the length field counts itself).
const MAX_SEGMENT: usize = 65533;
/// Largest StandardXMP packet.
pub const MAX_STANDARD: usize = MAX_SEGMENT - STANDARD_SIGNATURE.len();
/// GUID (32), full length (4) and offset (4) after the signature.
const EXTENSION_HEADER: usize = EXTENSION_SIGNATURE.len() + 32 + 8;
/// Largest piece of the ExtendedXMP packet in one segment.
const MAX_CHUNK: usize = MAX_SEGMENT - EXTENSION_HEADER;
/// ExtendedXMP packets beyond this are refused (a corrupt length field).
const MAX_EXTENDED: usize = 64 << 20;

/// An XMP packet divided for JPEG.
#[derive(Debug)]
pub struct Split {
    /// The StandardXMP packet (without the segment signature).
    pub standard: Vec<u8>,
    /// Complete payloads of the ExtendedXMP segments, signature included.
    pub segments: Vec<Vec<u8>>,
}

/// Divide an XMP packet too large for one segment. `None` when the packet is
/// not well formed XMP or cannot be made to fit (its attributes alone are
/// over the limit).
pub fn split(xmp: &[u8]) -> Option<Split> {
    let text = std::str::from_utf8(xmp).ok()?;
    let doc = Document::parse(text).ok()?;
    let descs = descriptions(&doc);
    let first = *descs.first()?;
    // Every property written as an element is a candidate, largest first.
    let mut candidates: Vec<(usize, Node)> = descs.iter().enumerate().flat_map(|(i, d)| d.children().filter(Node::is_element).map(move |c| (i, c))).collect();
    candidates.sort_by_key(|(_, c)| std::cmp::Reverse(c.range().len()));
    let note = note_attribute(text, first)?;
    let mut removed = 0;
    for k in 0..=candidates.len() {
        if k > 0 {
            removed += candidates[k - 1].1.range().len();
        }
        // Cheap bound first: building the packets is linear in their size.
        if text.len() - removed + note.overhead > MAX_STANDARD + padding(text) {
            continue;
        }
        let moved = &candidates[..k];
        let extended = extended_packet(text, &descs, moved);
        let guid = md5_hex(extended.as_bytes());
        let standard = standard_packet(text, moved, &note, &guid);
        if standard.len() > MAX_STANDARD {
            continue;
        }
        if k == 0 {
            // Fits without an extension: nothing to split.
            return Some(Split { standard: standard_packet(text, &[], &Note { overhead: 0, ..note }, "").into_bytes(), segments: Vec::new() });
        }
        let total = extended.len() as u32;
        let segments = extended
            .as_bytes()
            .chunks(MAX_CHUNK)
            .enumerate()
            .map(|(i, piece)| {
                let mut s = Vec::with_capacity(EXTENSION_HEADER + piece.len());
                s.extend_from_slice(EXTENSION_SIGNATURE);
                s.extend_from_slice(guid.as_bytes());
                s.extend_from_slice(&total.to_be_bytes());
                s.extend_from_slice(&((i * MAX_CHUNK) as u32).to_be_bytes());
                s.extend_from_slice(piece);
                s
            })
            .collect();
        return Some(Split { standard: standard.into_bytes(), segments });
    }
    None
}

/// Fold the ExtendedXMP segments of a JPEG file into its StandardXMP packet.
/// `None` when the packet names no extension, or the extension is missing,
/// incomplete or malformed: the standard packet then stands alone.
pub fn merge(jpeg: &[u8], standard: &[u8]) -> Option<Vec<u8>> {
    let text = std::str::from_utf8(standard).ok()?;
    let doc = Document::parse(text).ok()?;
    let (guid, remove) = extension_guid(&doc)?;
    let extended = collect_extension(jpeg, guid.as_bytes())?;
    let ext_text = std::str::from_utf8(&extended).ok()?;
    let ext_doc = Document::parse(ext_text).ok()?;
    let rdf = doc.descendants().find(|n| is_rdf(n, "RDF"))?;
    // Insert before `</rdf:RDF>`.
    let rdf_text = &text[rdf.range()];
    if rdf_text.ends_with("/>") {
        return None;
    }
    let insert_at = rdf.range().start + rdf_text.rfind("</")?;
    let mut injected = String::new();
    for d in descriptions(&ext_doc) {
        injected.push_str(&with_inherited_namespaces(ext_text, d));
    }
    if injected.is_empty() {
        return None;
    }
    let mut out = String::with_capacity(text.len() + injected.len());
    out.push_str(&text[..remove.start]);
    out.push_str(&text[remove.end..insert_at]);
    out.push_str(&injected);
    out.push_str(&text[insert_at..]);
    Some(out.into_bytes())
}

// ---- reading ------------------------------------------------------------------

/// The GUID the standard packet names, and the byte range to delete so the
/// merged packet no longer points at an extension.
fn extension_guid(doc: &Document) -> Option<(String, std::ops::Range<usize>)> {
    for n in doc.descendants().filter(Node::is_element) {
        if let Some(a) = n.attributes().find(|a| a.namespace() == Some(NS_NOTE) && a.name() == "HasExtendedXMP") {
            let r = a.range();
            // Take the whitespace before the attribute with it.
            let start = doc.input_text()[..r.start].trim_end().len();
            return Some((a.value().trim().to_string(), start..r.end));
        }
        if n.tag_name().namespace() == Some(NS_NOTE) && n.tag_name().name() == "HasExtendedXMP" {
            return Some((n.text()?.trim().to_string(), n.range()));
        }
    }
    None
}

/// Reassemble the ExtendedXMP packet with the given GUID from a JPEG's APP1
/// segments, which may arrive in any order.
fn collect_extension(jpeg: &[u8], guid: &[u8]) -> Option<Vec<u8>> {
    if guid.len() != 32 {
        return None;
    }
    let mut buf: Vec<u8> = Vec::new();
    let mut filled = 0usize;
    let mut total = None;
    for (marker, payload) in segments(jpeg) {
        if marker != 0xE1 || !payload.starts_with(EXTENSION_SIGNATURE) || payload.len() < EXTENSION_HEADER {
            continue;
        }
        let h = &payload[EXTENSION_SIGNATURE.len()..];
        if &h[..32] != guid {
            continue;
        }
        let full = u32::from_be_bytes(h[32..36].try_into().ok()?) as usize;
        let offset = u32::from_be_bytes(h[36..40].try_into().ok()?) as usize;
        let data = &payload[EXTENSION_HEADER..];
        if full > MAX_EXTENDED || *total.get_or_insert(full) != full {
            return None;
        }
        if buf.is_empty() {
            buf = vec![0; full];
        }
        let end = offset.checked_add(data.len()).filter(|e| *e <= full)?;
        buf[offset..end].copy_from_slice(data);
        filled += data.len();
    }
    (total.is_some() && filled == buf.len()).then_some(buf)
}

/// The marker segments of a JPEG file up to the image data: (marker, payload).
fn segments(jpeg: &[u8]) -> impl Iterator<Item = (u8, &[u8])> {
    let mut i = if jpeg.starts_with(&[0xFF, 0xD8]) { 2 } else { jpeg.len() };
    std::iter::from_fn(move || loop {
        if jpeg.get(i) != Some(&0xFF) {
            return None;
        }
        // Fill bytes before a marker.
        while jpeg.get(i + 1) == Some(&0xFF) {
            i += 1;
        }
        let marker = *jpeg.get(i + 1)?;
        match marker {
            0xD9 | 0xDA => return None, // end of image, start of scan
            0x01 | 0xD0..=0xD7 => {
                i += 2;
                continue;
            }
            _ => {}
        }
        let len = u16::from_be_bytes([*jpeg.get(i + 2)?, *jpeg.get(i + 3)?]) as usize;
        let payload = jpeg.get(i + 4..(i + 2 + len).max(i + 4))?;
        i += 2 + len;
        return Some((marker, payload));
    })
}

/// The source text of an `rdf:Description`, with the namespaces it inherits
/// from its ancestors declared on it, so it can move to another document.
fn with_inherited_namespaces(text: &str, d: Node) -> String {
    let r = d.range();
    let src = &text[r.clone()];
    let tag_end = start_tag_end(src);
    let name_end = src[1..].find(|c: char| c.is_whitespace() || c == '/' || c == '>').map_or(src.len(), |p| p + 1);
    let mut decls = String::new();
    if let Some(parent) = d.parent_element() {
        for ns in parent.namespaces() {
            if ns.uri() == roxmltree::NS_XML_URI || declares(&src[..tag_end], ns.name()) {
                continue;
            }
            match ns.name() {
                Some(p) => write!(decls, " xmlns:{p}=\"{}\"", escape(ns.uri())),
                None => write!(decls, " xmlns=\"{}\"", escape(ns.uri())),
            }
            .ok();
        }
    }
    format!("{}{decls}{}", &src[..name_end], &src[name_end..])
}

// ---- writing ------------------------------------------------------------------

/// Where to add `xmpNote:HasExtendedXMP` in the standard packet.
struct Note {
    /// Byte offset just after the first description's element name.
    at: usize,
    /// Whether `xmlns:xmpNote` must be declared there too.
    declare: bool,
    /// Bytes the attribute adds.
    overhead: usize,
}

fn note_attribute(text: &str, first: Node) -> Option<Note> {
    // Refuse a packet that already points at an extension: its GUID would be stale.
    if first.document().descendants().any(|n| n.attributes().any(|a| a.namespace() == Some(NS_NOTE) && a.name() == "HasExtendedXMP")) {
        return None;
    }
    let start = first.range().start;
    let src = &text[start..first.range().end];
    let tag = &src[..start_tag_end(src)];
    let at = start + src[1..].find(|c: char| c.is_whitespace() || c == '/' || c == '>')? + 1;
    let inherited = first.namespaces().any(|ns| ns.name() == Some("xmpNote") && ns.uri() == NS_NOTE);
    let declare = !inherited;
    if declare && declares(tag, Some("xmpNote")) {
        return None; // xmpNote bound to another namespace
    }
    let overhead = attribute(declare, &"0".repeat(32)).len();
    Some(Note { at, declare, overhead })
}

fn attribute(declare: bool, guid: &str) -> String {
    let ns = if declare { format!(" xmlns:xmpNote=\"{NS_NOTE}\"") } else { String::new() };
    format!("{ns} xmpNote:HasExtendedXMP=\"{guid}\"")
}

/// The original packet without the moved properties (and without its
/// trailing padding), naming the extension.
fn standard_packet(text: &str, moved: &[(usize, Node)], note: &Note, guid: &str) -> String {
    let mut cuts: Vec<std::ops::Range<usize>> = moved.iter().map(|(_, n)| widen_left(text, n.range())).collect();
    if note.overhead > 0 {
        cuts.push(note.at..note.at); // insertion point
    }
    if let Some(p) = padding_range(text) {
        cuts.push(p);
    }
    cuts.sort_by_key(|r| (r.start, r.end));
    let mut out = String::with_capacity(text.len());
    let mut pos = 0;
    for c in cuts {
        let start = c.start.max(pos);
        out.push_str(&text[pos..start]);
        if c.is_empty() && c.start == note.at && note.overhead > 0 {
            out.push_str(&attribute(note.declare, guid));
        }
        pos = c.end.max(pos);
    }
    out.push_str(&text[pos..]);
    out
}

/// An ExtendedXMP packet holding the moved properties, one description for
/// each description they came from.
fn extended_packet(text: &str, descs: &[Node], moved: &[(usize, Node)]) -> String {
    let mut out = format!("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"{NS_RDF}\">");
    for (i, d) in descs.iter().enumerate() {
        let mut mine: Vec<&Node> = moved.iter().filter(|(j, _)| *j == i).map(|(_, n)| n).collect();
        if mine.is_empty() {
            continue;
        }
        mine.sort_by_key(|n| n.range().start); // keep document order
        out.push_str("<rdf:Description rdf:about=\"\"");
        for ns in d.namespaces() {
            if ns.uri() == roxmltree::NS_XML_URI || ns.name() == Some("rdf") || ns.name() == Some("x") {
                continue;
            }
            match ns.name() {
                Some(p) => write!(out, " xmlns:{p}=\"{}\"", escape(ns.uri())),
                None => write!(out, " xmlns=\"{}\"", escape(ns.uri())),
            }
            .ok();
        }
        out.push('>');
        for n in mine {
            out.push_str(&text[n.range()]);
        }
        out.push_str("</rdf:Description>");
    }
    out.push_str("</rdf:RDF></x:xmpmeta>");
    out
}

// ---- helpers ------------------------------------------------------------------

fn is_rdf(n: &Node, name: &str) -> bool {
    n.is_element() && n.tag_name().namespace() == Some(NS_RDF) && n.tag_name().name() == name
}

/// The `rdf:Description` elements directly under `rdf:RDF`.
fn descriptions<'a, 'i>(doc: &'a Document<'i>) -> Vec<Node<'a, 'i>> {
    doc.descendants().filter(|n| is_rdf(n, "Description") && n.parent_element().is_some_and(|p| is_rdf(&p, "RDF"))).collect()
}

/// Length of the start tag at the beginning of `src` (quotes respected).
fn start_tag_end(src: &str) -> usize {
    let mut quote = None;
    for (i, c) in src.char_indices() {
        match (quote, c) {
            (None, '"' | '\'') => quote = Some(c),
            (Some(q), _) if c == q => quote = None,
            (None, '>') => return i + 1,
            _ => {}
        }
    }
    src.len()
}

/// Whether a start tag declares the namespace prefix itself.
fn declares(tag: &str, prefix: Option<&str>) -> bool {
    let needle = match prefix {
        Some(p) => format!("xmlns:{p}"),
        None => "xmlns".to_string(),
    };
    tag.match_indices(&needle).any(|(i, _)| {
        let before = tag[..i].chars().next_back().is_some_and(char::is_whitespace);
        let after = tag[i + needle.len()..].trim_start().starts_with('=');
        before && after
    })
}

/// Extend a range left over the whitespace before it.
fn widen_left(text: &str, r: std::ops::Range<usize>) -> std::ops::Range<usize> {
    text[..r.start].trim_end().len()..r.end
}

/// The whitespace padding before `<?xpacket end`, which writers add so the
/// packet can grow in place. Useless inside a JPEG segment.
fn padding_range(text: &str) -> Option<std::ops::Range<usize>> {
    let end = text.rfind("<?xpacket end")?;
    let start = text[..end].trim_end().len();
    // Keep one newline.
    (end - start > 1).then_some(start + 1..end)
}

fn padding(text: &str) -> usize {
    padding_range(text).map_or(0, |r| r.len())
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('"', "&quot;").replace('<', "&lt;")
}

/// MD5 (RFC 1321) as 32 upper case hex digits: the ExtendedXMP GUID.
pub fn md5_hex(data: &[u8]) -> String {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15, 21,
        6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    let k: [u32; 64] = std::array::from_fn(|i| ((i as f64 + 1.0).sin().abs() * 4_294_967_296.0) as u32);
    let mut h: [u32; 4] = [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&((data.len() as u64).wrapping_mul(8)).to_le_bytes());
    for block in msg.chunks_exact(64) {
        let m: [u32; 16] = std::array::from_fn(|i| u32::from_le_bytes(block[4 * i..4 * i + 4].try_into().unwrap_or_default()));
        let [mut a, mut b, mut c, mut d] = h;
        for i in 0..64 {
            let (f, g) = match i / 16 {
                0 => ((b & c) | (!b & d), i),
                1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                2 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let f = f.wrapping_add(a).wrapping_add(k[i]).wrapping_add(m[g]);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(f.rotate_left(S[i]));
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d]) {
            *x = x.wrapping_add(y);
        }
    }
    h.iter().flat_map(|x| x.to_le_bytes()).fold(String::with_capacity(32), |mut s, b| {
        write!(s, "{b:02X}").ok();
        s
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn md5_vectors() {
        // RFC 1321, appendix A.5.
        assert_eq!(md5_hex(b""), "D41D8CD98F00B204E9800998ECF8427E");
        assert_eq!(md5_hex(b"abc"), "900150983CD24FB0D6963F7D28E17F72");
        assert_eq!(md5_hex(b"message digest"), "F96B697D7CB7938D525A2F31AAF161D0");
        assert_eq!(md5_hex(b"12345678901234567890123456789012345678901234567890123456789012345678901234567890"), "57EDF4A22BE3C955AC49DA2E2107B67A");
    }

    /// A Lightroom-like packet: small attributes, a large history.
    fn big_packet(history_entries: usize) -> String {
        let mut s = String::from("<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n  <rdf:Description rdf:about=\"\"\n    xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n    xmlns:xmpMM=\"http://ns.adobe.com/xap/1.0/mm/\"\n    xmlns:stEvt=\"http://ns.adobe.com/xap/1.0/sType/ResourceEvent#\"\n    xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n    xmp:Rating=\"4\">\n   <dc:title><rdf:Alt><rdf:li xml:lang=\"x-default\">Harbour</rdf:li></rdf:Alt></dc:title>\n   <xmpMM:History>\n    <rdf:Seq>\n");
        for i in 0..history_entries {
            writeln!(s, "     <rdf:li stEvt:action=\"saved\" stEvt:instanceID=\"xmp.iid:{i:032}\" stEvt:when=\"2026-12-01T10:00:00\" stEvt:softwareAgent=\"Adobe Photoshop Lightroom Classic 14.0 (Macintosh)\" stEvt:changed=\"/metadata\"/>").ok();
        }
        s.push_str("    </rdf:Seq>\n   </xmpMM:History>\n  </rdf:Description>\n </rdf:RDF>\n</x:xmpmeta>\n");
        s.push_str(&" ".repeat(2048));
        s.push_str("\n<?xpacket end=\"w\"?>");
        s
    }

    /// Lay the segments out as a JPEG header, extension segments reversed to
    /// check order does not matter.
    fn jpeg_with(split: &Split) -> Vec<u8> {
        let mut j = vec![0xFF, 0xD8];
        let mut seg = |payload: &[u8]| {
            j.extend_from_slice(&[0xFF, 0xE1]);
            j.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
            j.extend_from_slice(payload);
        };
        seg(&[STANDARD_SIGNATURE, &split.standard].concat());
        for s in split.segments.iter().rev() {
            seg(s);
        }
        j.extend_from_slice(&[0xFF, 0xDA, 0, 2, 0xFF, 0xD9]);
        j
    }

    #[test]
    fn round_trip() {
        let packet = big_packet(800);
        assert!(packet.len() > 2 * MAX_SEGMENT, "{}", packet.len());
        let split = split(packet.as_bytes()).expect("splits");
        assert!(split.standard.len() <= MAX_STANDARD);
        assert!(split.segments.len() >= 3);
        assert!(split.segments.iter().all(|s| s.len() <= MAX_SEGMENT));
        let standard = std::str::from_utf8(&split.standard).unwrap();
        // The small properties stay where every reader sees them.
        assert!(standard.contains("xmp:Rating=\"4\"") && standard.contains("Harbour"), "{standard}");
        assert!(!standard.contains("xmpMM:History"));
        Document::parse(standard).expect("standard packet is well formed");

        let merged = merge(&jpeg_with(&split), &split.standard).expect("merges");
        let merged = std::str::from_utf8(&merged).unwrap();
        let doc = Document::parse(merged).expect("merged packet is well formed");
        assert!(!merged.contains("HasExtendedXMP"));
        let entries = doc.descendants().filter(|n| n.tag_name().name() == "li" && n.attribute(("http://ns.adobe.com/xap/1.0/sType/ResourceEvent#", "action")).is_some()).count();
        assert_eq!(entries, 800);
        assert!(doc.descendants().any(|n| n.attribute(("http://ns.adobe.com/xap/1.0/", "Rating")) == Some("4")));
        // A merged packet splits again (export after import).
        assert!(split_ok(merged.as_bytes()));
    }

    fn split_ok(x: &[u8]) -> bool {
        split(x).is_some_and(|s| s.standard.len() <= MAX_STANDARD && !s.segments.is_empty())
    }

    #[test]
    fn guid_is_md5_of_extension() {
        let split = split(big_packet(400).as_bytes()).unwrap();
        let jpeg = jpeg_with(&split);
        let guid = std::str::from_utf8(&split.segments[0][EXTENSION_SIGNATURE.len()..EXTENSION_SIGNATURE.len() + 32]).unwrap().to_string();
        let ext = collect_extension(&jpeg, guid.as_bytes()).unwrap();
        assert_eq!(md5_hex(&ext), guid);
        assert!(std::str::from_utf8(&split.standard).unwrap().contains(&format!("xmpNote:HasExtendedXMP=\"{guid}\"")));
    }

    #[test]
    fn small_packet_needs_no_extension() {
        let s = split(big_packet(3).as_bytes()).unwrap();
        assert!(s.segments.is_empty());
        assert!(!std::str::from_utf8(&s.standard).unwrap().contains("HasExtendedXMP"));
    }

    #[test]
    fn missing_or_partial_extension_is_ignored() {
        let split = split(big_packet(800).as_bytes()).unwrap();
        // No extension segments at all.
        let bare = Split { standard: split.standard.clone(), segments: Vec::new() };
        assert!(merge(&jpeg_with(&bare), &split.standard).is_none());
        // One piece lost.
        let partial = Split { standard: split.standard.clone(), segments: split.segments[1..].to_vec() };
        assert!(merge(&jpeg_with(&partial), &split.standard).is_none());
        // A packet with no extension is left alone.
        assert!(merge(&jpeg_with(&split), big_packet(3).as_bytes()).is_none());
    }

    #[test]
    fn unsplittable_packet() {
        // One enormous attribute cannot move to the extension.
        let x =
            format!("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"{NS_RDF}\"><rdf:Description rdf:about=\"\" xmlns:a=\"urn:a\" a:b=\"{}\"/></rdf:RDF></x:xmpmeta>", "z".repeat(70_000));
        assert!(split(x.as_bytes()).is_none());
        assert!(split(b"not xml").is_none());
    }

    #[test]
    fn corrupt_segments_do_not_panic() {
        for jpeg in [&[0xFF, 0xD8, 0xFF][..], &[0xFF, 0xD8, 0xFF, 0xE1, 0x00][..], &[0xFF, 0xD8, 0xFF, 0xE1, 0x00, 0x01][..], &[][..]] {
            assert!(collect_extension(jpeg, &[b'A'; 32]).is_none());
        }
    }
}
