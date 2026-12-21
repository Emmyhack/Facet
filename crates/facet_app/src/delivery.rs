//! Delivery presets: where the photos and clips of a shoot are going
//! (Instagram, Reels and TikTok, YouTube, a client gallery, print), as the
//! batch export settings that suit it. Choosing one fills in the batch
//! dialog; everything stays editable after.

use facet_colour::OutputTransform;
use facet_image::{ExportOptions, Resize, StillFormat};
use facet_io::encode::ExportCodec;

#[derive(Clone, Debug, PartialEq)]
pub struct Delivery {
    pub name: &'static str,
    /// One line on what it makes, shown under the choice.
    pub note: &'static str,
    pub still: ExportOptions,
    pub codec: ExportCodec,
    pub resize: Resize,
    /// Output transforms for photos and for video (None: the project's).
    pub still_transform: Option<OutputTransform>,
    pub video_transform: Option<OutputTransform>,
}

fn jpeg(quality: u8, strip_location: bool) -> ExportOptions {
    ExportOptions { format: StillFormat::Jpeg { quality }, keep_metadata: true, strip_location }
}

pub fn all() -> Vec<Delivery> {
    let sdr = (Some(OutputTransform::Srgb), Some(OutputTransform::Rec709));
    vec![
        Delivery {
            name: "Instagram feed (4:5)",
            note: "1080 x 1350, centre crop. Photos JPEG (sRGB, location removed), video H.264 (Rec.709).",
            still: jpeg(90, true),
            codec: ExportCodec::H264,
            resize: Resize::Fill { width: 1080, height: 1350 },
            still_transform: sdr.0,
            video_transform: sdr.1,
        },
        Delivery {
            name: "Reels, TikTok, Shorts, Stories (9:16)",
            note: "1080 x 1920, centre crop. Photos JPEG (sRGB, location removed), video H.264 (Rec.709).",
            still: jpeg(90, true),
            codec: ExportCodec::H264,
            resize: Resize::Fill { width: 1080, height: 1920 },
            still_transform: sdr.0,
            video_transform: sdr.1,
        },
        Delivery {
            name: "YouTube 4K",
            note: "Long edge 3840. Video H.264 (Rec.709), photos JPEG (sRGB).",
            still: jpeg(92, false),
            codec: ExportCodec::H264,
            resize: Resize::LongEdge(3840),
            still_transform: sdr.0,
            video_transform: sdr.1,
        },
        Delivery {
            name: "YouTube HDR",
            note: "Long edge 3840. Video H.265 10 bit HDR10 (Rec.2020 PQ), photos 16 bit PNG (PQ).",
            still: ExportOptions { format: StillFormat::Png { sixteen_bit: true }, keep_metadata: true, strip_location: false },
            codec: ExportCodec::H265,
            resize: Resize::LongEdge(3840),
            still_transform: Some(OutputTransform::Rec2020Pq),
            video_transform: Some(OutputTransform::Rec2020Pq),
        },
        Delivery {
            name: "Client gallery and web",
            note: "Long edge 2048. Photos JPEG (sRGB, location removed), video H.264 (Rec.709).",
            still: jpeg(85, true),
            codec: ExportCodec::H264,
            resize: Resize::LongEdge(2048),
            still_transform: sdr.0,
            video_transform: sdr.1,
        },
        Delivery {
            name: "Master and print",
            note: "Full size in the project's output. Photos 16 bit TIFF, video ProRes 422 HQ.",
            still: ExportOptions { format: StillFormat::Tiff16, keep_metadata: true, strip_location: false },
            codec: ExportCodec::ProRes422Hq,
            resize: Resize::None,
            still_transform: None,
            video_transform: None,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_are_deliverable() {
        for d in all() {
            // HDR needs a 10 bit codec and a format that carries it.
            if d.video_transform.is_some_and(|t| t.is_hdr()) {
                assert_ne!(d.codec, ExportCodec::H264, "{}", d.name);
            }
            if d.still_transform.is_some_and(|t| t.is_hdr()) {
                assert!(matches!(d.still.format, StillFormat::Png { sixteen_bit: true } | StillFormat::Tiff16 | StillFormat::Exr), "{}", d.name);
            }
            // 4:2:0 video needs even sizes.
            if let Resize::Fill { width, height } = d.resize {
                assert!(width % 2 == 0 && height % 2 == 0, "{}", d.name);
            }
        }
        // A landscape 24 MP photo and a 4K clip in the social formats.
        let reel = &all()[1];
        assert_eq!(reel.resize.size(6000, 4000), (1080, 1920));
        assert_eq!(reel.resize.size(3840, 2160), (1080, 1920));
    }
}
