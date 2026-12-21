//! Lightroom and Camera Raw develop settings (`crs:` in XMP), read from a
//! sidecar or a file's embedded XMP. Only the values are read here; how they
//! map onto Facet's controls is the app's business.

use std::collections::BTreeMap;
use std::path::Path;

const NS_CRS: &str = "http://ns.adobe.com/camera-raw-settings/1.0/";

/// The develop settings Lightroom saved for one photo.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Develop {
    /// Every numeric setting, by its `crs:` name (Exposure2012, Contrast2012,
    /// Temperature, ...).
    pub numbers: BTreeMap<String, f32>,
    /// Every text setting (WhiteBalance, ConvertToGrayscale, ProcessVersion, ...).
    pub text: BTreeMap<String, String>,
    /// Settings that are lists (tone curve points, masks, ...), by name.
    pub lists: Vec<String>,
}

impl Develop {
    pub fn number(&self, name: &str) -> Option<f32> {
        self.numbers.get(name).copied()
    }

    pub fn text(&self, name: &str) -> Option<&str> {
        self.text.get(name).map(String::as_str)
    }

    /// Whether a tone curve differs from the straight default.
    pub fn has_tone_curve(&self) -> bool {
        self.text.get("ToneCurveName2012").is_some_and(|n| n != "Linear") || self.lists.iter().any(|l| l.starts_with("ToneCurvePV2012") && l.ends_with('*'))
    }
}

/// The develop settings in XMP text, or None when it holds none.
pub fn parse(xmp: &str) -> Option<Develop> {
    let start = xmp.find('<')?;
    let doc = roxmltree::Document::parse(&xmp[start..]).ok()?;
    let mut d = Develop::default();
    let mut put = |name: &str, value: &str| {
        let value = value.trim();
        match value.trim_start_matches('+').parse::<f32>() {
            Ok(v) if v.is_finite() => {
                d.numbers.insert(name.to_string(), v);
            }
            _ => {
                d.text.insert(name.to_string(), value.to_string());
            }
        }
    };
    for n in doc.descendants().filter(|n| n.is_element()) {
        for a in n.attributes().filter(|a| a.namespace() == Some(NS_CRS)) {
            put(a.name(), a.value());
        }
        if n.tag_name().namespace() != Some(NS_CRS) {
            continue;
        }
        let name = n.tag_name().name();
        if n.children().any(|c| c.is_element()) {
            // A list (rdf:Seq or rdf:Bag) or a structure. Tone curves note
            // whether they bend: '*' marks a curve that is not the identity.
            let points: Vec<&str> = n.descendants().filter(|c| c.tag_name().name() == "li").filter_map(|c| c.text()).collect();
            let bends = points.iter().any(|p| {
                let mut xy = p.split(',').map(|v| v.trim().parse::<f32>().ok());
                matches!((xy.next().flatten(), xy.next().flatten()), (Some(x), Some(y)) if (x - y).abs() > 0.5)
            });
            d.lists.push(if bends { format!("{name}*") } else { name.to_string() });
        } else if let Some(t) = n.text() {
            put(name, t);
        }
    }
    (!d.numbers.is_empty() || !d.text.is_empty() || !d.lists.is_empty()).then_some(d)
}

/// The develop settings for `media`: its sidecar's, else its embedded XMP's.
pub fn read(media: &Path, embedded: Option<&[u8]>) -> Option<Develop> {
    let sidecar = std::fs::read_to_string(crate::sidecar::sidecar_path(media)).ok().and_then(|t| parse(&t));
    sidecar.or_else(|| embedded.and_then(|x| parse(&String::from_utf8_lossy(x))))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As Lightroom Classic writes a sidecar (attributes, an element and lists).
    pub const SIDECAR: &str = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 7.0-c000">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
   xmp:Rating="4"
   crs:ProcessVersion="15.4"
   crs:WhiteBalance="Custom"
   crs:Temperature="5650"
   crs:Tint="+12"
   crs:Exposure2012="+0.65"
   crs:Contrast2012="+18"
   crs:Highlights2012="-62"
   crs:Shadows2012="+41"
   crs:Whites2012="+8"
   crs:Blacks2012="-14"
   crs:Texture="+10"
   crs:Clarity2012="+15"
   crs:Dehaze="+5"
   crs:Vibrance="+22"
   crs:Saturation="-6"
   crs:ToneCurveName2012="Custom"
   crs:ConvertToGrayscale="False">
   <crs:PostCropVignetteAmount>-18</crs:PostCropVignetteAmount>
   <crs:ToneCurvePV2012>
    <rdf:Seq>
     <rdf:li>0, 0</rdf:li>
     <rdf:li>64, 52</rdf:li>
     <rdf:li>255, 255</rdf:li>
    </rdf:Seq>
   </crs:ToneCurvePV2012>
   <crs:ToneCurvePV2012Red>
    <rdf:Seq>
     <rdf:li>0, 0</rdf:li>
     <rdf:li>255, 255</rdf:li>
    </rdf:Seq>
   </crs:ToneCurvePV2012Red>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>"#;

    #[test]
    fn reads_lightroom_settings() {
        let d = parse(SIDECAR).unwrap();
        assert_eq!(d.number("Exposure2012"), Some(0.65));
        assert_eq!(d.number("Tint"), Some(12.0));
        assert_eq!(d.number("Highlights2012"), Some(-62.0));
        assert_eq!(d.number("PostCropVignetteAmount"), Some(-18.0));
        assert_eq!(d.text("WhiteBalance"), Some("Custom"));
        assert_eq!(d.text("ConvertToGrayscale"), Some("False"));
        assert!(d.lists.contains(&"ToneCurvePV2012*".to_string()));
        assert!(d.lists.contains(&"ToneCurvePV2012Red".to_string()));
        assert!(d.has_tone_curve());
    }

    #[test]
    fn xmp_without_develop_settings_is_none() {
        assert_eq!(
            parse(
                r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="3"/></rdf:RDF></x:xmpmeta>"#
            ),
            None
        );
        assert_eq!(parse("not xml"), None);
    }

    #[test]
    fn the_sidecar_wins_over_embedded_xmp() {
        let dir = std::env::temp_dir().join(format!("facet_lr_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let photo = dir.join("IMG_1.CR3");
        let embedded = SIDECAR.replace("+0.65", "-1");
        assert_eq!(read(&photo, Some(embedded.as_bytes())).unwrap().number("Exposure2012"), Some(-1.0));
        std::fs::write(dir.join("IMG_1.xmp"), SIDECAR).unwrap();
        assert_eq!(read(&photo, Some(embedded.as_bytes())).unwrap().number("Exposure2012"), Some(0.65));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
