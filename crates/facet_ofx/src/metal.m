// Metal for OpenFX plugins that render through the Metal buffer suite
// (macOS). Facet keeps one device and command queue; frames are handed to
// the plugin as shared-storage MTLBuffers, so the CPU reads the result
// without a blit once the queue has finished.
//
// Objects cross into Rust as retained opaque pointers (released with
// facet_metal_release).

#import <Metal/Metal.h>

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;

// The command queue (id<MTLCommandQueue>), creating the device and queue on
// first use; NULL without a Metal device.
void *facet_metal_queue(void) {
  static dispatch_once_t once;
  dispatch_once(&once, ^{
    device = MTLCreateSystemDefaultDevice();
    if (device) queue = [device newCommandQueue];
  });
  return (__bridge void *)queue;
}

// A shared buffer holding a copy of `bytes` (zeros when NULL); NULL on failure.
void *facet_metal_buffer(const void *bytes, unsigned long length) {
  if (!facet_metal_queue()) return NULL;
  id<MTLBuffer> b = bytes ? [device newBufferWithBytes:bytes length:length options:MTLResourceStorageModeShared]
                          : [device newBufferWithLength:length options:MTLResourceStorageModeShared];
  if (b && !bytes) memset(b.contents, 0, length);
  return (__bridge_retained void *)b;
}

const void *facet_metal_contents(void *buffer) {
  return ((__bridge id<MTLBuffer>)buffer).contents;
}

void facet_metal_release(void *object) {
  if (object) CFRelease(object);
}

// Managed storage is deprecated (it does nothing on Apple silicon) but is
// still what an Intel Mac's discrete GPU needs for textures the CPU reads.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

// An RGBA32Float texture of width x height holding `pixels` (rows in
// memory order: OpenFX's bottom row first), readable and writable from
// shaders; NULL on failure. Shared storage where memory is unified,
// managed elsewhere (synchronised before reading).
void *facet_metal_texture(const float *pixels, unsigned long width, unsigned long height) {
  if (!facet_metal_queue() || width == 0 || height == 0) return NULL;
  MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:width height:height mipmapped:NO];
  d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
  d.storageMode = device.hasUnifiedMemory ? MTLStorageModeShared : MTLStorageModeManaged;
  id<MTLTexture> t = [device newTextureWithDescriptor:d];
  if (!t) return NULL;
  if (pixels) [t replaceRegion:MTLRegionMake2D(0, 0, width, height) mipmapLevel:0 withBytes:pixels bytesPerRow:width * 16];
  return (__bridge_retained void *)t;
}

// Copy a texture made by facet_metal_texture into `out` (width * height * 4
// floats), after the work queued so far. 0 on success.
int facet_metal_texture_read(void *texture, float *out) {
  id<MTLTexture> t = (__bridge id<MTLTexture>)texture;
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  if (t.storageMode == MTLStorageModeManaged) {
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit synchronizeResource:t];
    [blit endEncoding];
  }
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted) return 1;
  [t getBytes:out bytesPerRow:t.width * 16 fromRegion:MTLRegionMake2D(0, 0, t.width, t.height) mipmapLevel:0];
  return 0;
}

#pragma clang diagnostic pop

// Wait for all work queued so far: a command buffer committed after it
// completes after it (the queue runs in order). 0 on success.
int facet_metal_finish(void) {
  if (!queue) return 1;
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  [cb commit];
  [cb waitUntilCompleted];
  return cb.status == MTLCommandBufferStatusCompleted ? 0 : 1;
}
