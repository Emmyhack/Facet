# Prism round trip

Facet grades, Prism edits. The two exchange local files only: no network,
no accounts.

## Open in Facet (Prism → Facet)

Prism writes `<sequence>.facet-timeline.json` and launches Facet with it:

```sh
facet /path/Interview.facet-timeline.json
```

```json
{
  "version": 1,
  "source": "prism",
  "sequence": "Interview",
  "project": "/path/Interview.facet",
  "clips": [
    {
      "id": "clip-uuid",
      "media": "/media/A001_C003.mov",
      "source_start":    { "value": 240, "timescale": 24 },
      "source_duration": { "value": 96,  "timescale": 24 },
      "timeline_start":  { "value": 0,   "timescale": 24 }
    }
  ]
}
```

- Times are Prism's exact rationals (`value / timescale` seconds).
- `media` is the original source, not a proxy.
- Facet opens `project` (or creates it) and adds one clip per source file.
  Each clip records the Prism clips that use it (`host_clips`), and clips
  are ordered by where they first appear on the timeline. Sending the
  timeline again updates those links and keeps every grade.
- Sources Facet cannot read are skipped and reported in its status line.

## Live link (Facet → Prism)

Facet saves `project` atomically (it writes a temporary file, then renames
it). Prism keeps a `facet_render::GradeLibrary` open on that file and polls
`reload_if_changed()` (every few hundred milliseconds is plenty). It returns
`true` when a save changed the grades. If a file fails to load, the library
keeps the last good grades and returns the error.

## Rendering .facet grades in Prism

Depend on the `facet_render` crate. It builds on `facet_core`, `facet_gpu`,
`facet_colour` and `facet_project`, has no UI, and makes no network calls.

```rust
let mut lib = facet_render::GradeLibrary::open(project_path)?;
let mut renderer = facet_render::Renderer::with_context(gpu_context); // or Renderer::new()

// Per frame: the source file, and the source frame number from the clip's
// source_start plus the playhead offset (Time::frame does the rational math).
if let Some(settings) = lib.clip_render(&media_path, source_frame) {
    let (w, h, rgba) = renderer.render(&decoded_frame, &settings, source_frame as u32)?;
    // rgba: display-encoded f32 in the project's output transform, w x h
    // (crop and lens correction can change the size).
}
```

- `ClipRender` holds what Facet itself resolves for that clip and frame:
  the input transform, the clip's layers followed by its group's layers with
  keyframes applied, the output transform, and the crop/lens geometry.
- `render_cpu` is the CPU reference of `Renderer::render`.
- Projects that use an OpenColorIO config need the `ocio` feature.

Acceptance test (`crates/facet_render/tests/round_trip.rs`): Prism renders
from the saved file alone, and the result matches Facet's in-memory render
to 0 difference, on the CPU and on the GPU, within the 1e-4 limit.

## TODO

- The Prism side: an "Open in Facet" command and a `GradeLibrary` in its
  render graph (that work belongs in the Prism repository).
- Local IPC for frame-accurate playhead sync. For now, file watching only.
