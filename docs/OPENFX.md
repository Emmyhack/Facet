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
| --- | --- |
| Contexts | Filter; General with a Source and an Output clip only |
| Pixels | RGBA, 32-bit float, full frames, render scale 1, opaque |
| Parameters | Double (1–3D), RGB, RGBA, Integer (1–3D), Boolean, Choice, String. Groups, pages and buttons are accepted but not shown. All shown parameters can be keyframed |
| Suites | Property, Image Effect, Parameter, Memory, Multithread, Message (v1, v2) |
| GPU rendering | Metal buffers and Metal textures (OpenFX 1.5) on macOS, for plugins that cannot render on the CPU |
| Not supported | Interacts and overlays, tiles, multi-resolution, OpenGL, CUDA and OpenCL rendering, temporal access, parametric parameters |

A plugin that needs anything outside this list is skipped when its
bundle loads, and the reason is shown under the Effects panel.

## GPU-only plugins (Metal)

A plugin that sets `OfxImageEffectPropCPURenderSupported` to `"false"` and
supports Metal buffers (`OfxImageEffectPropMetalRenderSupported`) or Metal
textures (`OfxImageEffectPropMetalTextureSupported`) renders through Metal
on macOS. Facet advertises both on its host descriptor and, for each
render:

1. copies the frame into a shared-storage `MTLBuffer` when the plugin takes
   buffers, otherwise into an `RGBA32Float` `MTLTexture` (rows bottom up,
   as OFX expects, in both), and allocates the output;
2. sets `OfxImageEffectPropMetalEnabled` (buffers) or
   `OfxImageEffectPropMetalTextureEnabled` (textures) to 1, the other to 0,
   and passes its `id<MTLCommandQueue>` in
   `OfxImageEffectPropMetalCommandQueue`; a texture image's row bytes are 0;
3. after the render action returns, commits a command buffer on the queue
   and waits for it, so all the work the plugin queued has finished, then
   reads the output.

Plugins that can render on the CPU keep rendering on the CPU. A plugin
that renders only through OpenGL, CUDA or OpenCL (or through Metal with no
Metal device, or on Linux and Windows) is skipped when its bundle loads,
with the reason.

## Implementation

- `crates/facet_ofx`: the host.
  - `src/shim.c` builds the suite tables against the official OpenFX
    headers (vendored in `openfx/include`, BSD-3-Clause), so their layout
    is the official one by construction. It also unpacks the variadic
    parameter and message calls.
  - `src/host.rs` holds the property sets and handles.
  - `src/lib.rs` loads, describes, instantiates and renders.
  - `src/metal.rs` and `src/metal.m` (macOS): the Metal device, command
    queue and shared buffers.
- `tests/plugin/gain.c` is a test plugin written only against the official
  headers. The tests compile and host it.
- `tests/plugin/metal_gain.m` holds Metal-only test plugins, one taking
  buffers and one taking textures (compute kernels queued without waiting,
  as the standard asks), and an OpenGL-only one that must be skipped.
- Effects are stored per clip (`facet_project::EffectSpec`) and applied in
  the viewer and in exports.

In Prism: `facet_render` runs a clip's effects when built with the `ofx`
feature (`Renderer` runs them before upload and after readback; around
`render_cpu`, call `apply_effects` and `apply_effects_after`). Built
without it, `Renderer` refuses a clip with enabled effects
(`RenderError::NeedsOfx`) rather than render a different picture.

Every parameter can be keyframed: ◆ beside a parameter keys the current
frame, right click clears its keyframes, and editing a keyed parameter (or
any parameter with Auto key on) sets a key. Numeric parameters (doubles
and colours) interpolate linearly between keys. Integer, boolean, choice
and text parameters hold each key's value until the next key (they step).
Values are held before the first key and after the last.

TODOs: easing for effect keys; OpenGL, CUDA and OpenCL render suites;
handing the plugin wgpu's own Metal buffers instead of
copying through shared memory.
