# OpenFX in Facet

Facet hosts OpenFX image effect plugins (`.ofx.bundle`) as clip effects.
Each effect runs in one of two places:

- **Before the grade** (the default): on the source picture, in the clip's
  own signal (after decoding, before the input transform). For denoise,
  sharpening, lens and repair work.
- **After the grade:** on the graded picture, display encoded in the
  project's output transform, before it is shown or written. For film
  emulation, glow, halation and other finishing effects. In the viewer the
  graded frame is read back from the GPU, run through the effects and
  written back, so scopes show the result.


## Where plugins come from

- The folders in `OFX_PLUGIN_PATH`.
- The standard folder: `/Library/OFX/Plugins` on macOS, `/usr/OFX/Plugins`
  on Linux, `C:\Program Files\Common Files\OFX\Plugins` on Windows.
- Any bundle opened with **Effects (OpenFX) > Load bundle…**.

Plugins are third-party code, so Facet loads them only when you ask:
**Find plugins** or **Load bundle…**. A project that uses an effect loads
that plugin's bundle when the clip is shown.

## What is supported

| | |
|---|---|
| Contexts | Filter; General with a Source and an Output clip only |
| Pixels | RGBA, 32-bit float, full frames, render scale 1, opaque |
| Parameters | Double (1–3D), RGB, RGBA, Integer (1–3D), Boolean, Choice, String. Groups, pages and buttons are accepted but not shown. One value each: no animation |
| Suites | Property, Image Effect, Parameter, Memory, Multithread, Message (v1, v2) |
| Not supported | Interacts and overlays, tiles, multi-resolution, OpenGL, CUDA and Metal rendering, temporal access, parametric parameters |

A plugin that needs anything outside this list is skipped when its
bundle loads, and the reason is shown under the Effects panel.

## Implementation

- `crates/facet_ofx`: the host.
  - `src/shim.c` builds the suite tables against the official OpenFX
    headers (vendored in `openfx/include`, BSD-3-Clause), so their layout
    is the official one by construction. It also unpacks the variadic
    parameter and message calls.
  - `src/host.rs` holds the property sets and handles.
  - `src/lib.rs` loads, describes, instantiates and renders.
- `tests/plugin/gain.c` is a test plugin written only against the official
  headers. The tests compile and host it.
- Effects are stored per clip (`facet_project::EffectSpec`) and applied in
  the viewer and in exports.

In Prism: `facet_render` runs a clip's effects when built with the `ofx`
feature (`Renderer` runs them before upload and after readback; around
`render_cpu`, call `apply_effects` and `apply_effects_after`). Built without it, `Renderer` refuses a clip with enabled
effects (`RenderError::NeedsOfx`) rather than render a different picture.

Numeric parameters (doubles and colours) can be keyframed: ◆ beside a
parameter keys the current frame, right click clears its keyframes, and
editing a keyed parameter (or any parameter with Auto key on) sets a key.
Keys interpolate linearly and are held before the first and after the last.
Choice, boolean, integer and text parameters do not animate.

TODOs: hold keys for integer and choice parameters, easing for effect
keys, GPU render suites.
