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

// Wait for all work queued so far: a command buffer committed after it
// completes after it (the queue runs in order). 0 on success.
int facet_metal_finish(void) {
  if (!queue) return 1;
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  [cb commit];
  [cb waitUntilCompleted];
  return cb.status == MTLCommandBufferStatusCompleted ? 0 : 1;
}
