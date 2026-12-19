/* Test OpenFX plugins for the Metal buffer suite (OpenFX 1.5), written
 * against the official headers only.
 *
 * - org.facet.test.MetalGain renders only through Metal (no CPU render):
 *   output red and blue = source * gain, green = the row's height in OFX
 *   coordinates ((y + 0.5) / height, y up), alpha copied. It queues its
 *   work on the host's command queue and returns without waiting, as the
 *   standard asks.
 * - org.facet.test.MetalTexture is the same through Metal textures only.
 * - org.facet.test.GLOnly needs OpenGL: a host without it must skip it. */
#import <Metal/Metal.h>
#include <string.h>
#include "ofxImageEffect.h"
#include "ofxGPURender.h"

#define EXPORT __attribute__((visibility("default")))

static OfxHost *host;
static const OfxPropertySuiteV1 *props;
static const OfxImageEffectSuiteV1 *fx;
static const OfxParameterSuiteV1 *params;

static const char *kernel_source =
  "#include <metal_stdlib>\n"
  "using namespace metal;\n"
  "kernel void gain(device const float4 *src [[buffer(0)]], device float4 *dst [[buffer(1)]],\n"
  "                 constant float &g [[buffer(2)]], constant uint2 &size [[buffer(3)]],\n"
  "                 uint2 id [[thread_position_in_grid]]) {\n"
  "  if (id.x >= size.x || id.y >= size.y) return;\n"
  "  uint i = id.y * size.x + id.x;\n"
  "  float4 v = src[i];\n"
  "  dst[i] = float4(v.r * g, (float(id.y) + 0.5) / float(size.y), v.b * g, v.a);\n"
  "}\n"
  "kernel void gain_tex(texture2d<float, access::read> src [[texture(0)]],\n"
  "                     texture2d<float, access::write> dst [[texture(1)]],\n"
  "                     constant float &g [[buffer(0)]], uint2 id [[thread_position_in_grid]]) {\n"
  "  if (id.x >= dst.get_width() || id.y >= dst.get_height()) return;\n"
  "  float4 v = src.read(id);\n"
  "  dst.write(float4(v.r * g, (float(id.y) + 0.5) / float(dst.get_height()), v.b * g, v.a), id);\n"
  "}\n";

enum { BUFFERS, GL, TEXTURES };

static OfxStatus describe(OfxImageEffectHandle e, int mode) {
  OfxPropertySetHandle p;
  fx->getPropertySet(e, &p);
  props->propSetString(p, kOfxPropLabel, 0, mode == GL ? "Test GL Only" : mode == TEXTURES ? "Test Metal Texture" : "Test Metal Gain");
  props->propSetString(p, kOfxImageEffectPluginPropGrouping, 0, "Facet Tests");
  props->propSetString(p, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);
  props->propSetString(p, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
  props->propSetInt(p, kOfxImageEffectPropSupportsTiles, 0, 0);
  props->propSetString(p, kOfxImageEffectPropCPURenderSupported, 0, "false");
  if (mode == GL) props->propSetString(p, kOfxImageEffectPropOpenGLRenderSupported, 0, "needed");
  if (mode == BUFFERS) props->propSetString(p, kOfxImageEffectPropMetalRenderSupported, 0, "true");
  if (mode == TEXTURES) props->propSetString(p, kOfxImageEffectPropMetalTextureSupported, 0, "true");
  return kOfxStatOK;
}

static OfxStatus describe_in_context(OfxImageEffectHandle e) {
  OfxPropertySetHandle c, pp;
  fx->clipDefine(e, kOfxImageEffectSimpleSourceClipName, &c);
  props->propSetString(c, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
  fx->clipDefine(e, kOfxImageEffectOutputClipName, &c);
  props->propSetString(c, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
  OfxParamSetHandle ps;
  fx->getParamSet(e, &ps);
  params->paramDefine(ps, kOfxParamTypeDouble, "gain", &pp);
  props->propSetString(pp, kOfxPropLabel, 0, "Gain");
  props->propSetDouble(pp, kOfxParamPropDefault, 0, 2.0);
  return kOfxStatOK;
}

static OfxStatus render(OfxImageEffectHandle e, OfxPropertySetHandle in, int mode) {
  int metal = 0, textures = 0;
  props->propGetInt(in, kOfxImageEffectPropMetalEnabled, 0, &metal);
  props->propGetInt(in, kOfxImageEffectPropMetalTextureEnabled, 0, &textures);
  /* No CPU path, and exactly the path this plugin declared. */
  if (mode == BUFFERS ? !metal || textures : metal || !textures) return kOfxStatErrUnsupported;
  void *q = NULL;
  props->propGetPointer(in, kOfxImageEffectPropMetalCommandQueue, 0, &q);
  if (!q) return kOfxStatErrMissingHostFeature;
  id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)q;

  OfxTime t;
  props->propGetDouble(in, kOfxPropTime, 0, &t);
  OfxImageClipHandle sc, oc;
  fx->clipGetHandle(e, kOfxImageEffectSimpleSourceClipName, &sc, NULL);
  fx->clipGetHandle(e, kOfxImageEffectOutputClipName, &oc, NULL);
  OfxPropertySetHandle si, oi;
  if (fx->clipGetImage(sc, t, NULL, &si) != kOfxStatOK) return kOfxStatFailed;
  if (fx->clipGetImage(oc, t, NULL, &oi) != kOfxStatOK) return kOfxStatFailed;
  void *sp = NULL, *op = NULL;
  int b[4], row = -1;
  props->propGetPointer(si, kOfxImagePropData, 0, &sp);
  props->propGetPointer(oi, kOfxImagePropData, 0, &op);
  props->propGetIntN(oi, kOfxImagePropBounds, 4, b);
  props->propGetInt(oi, kOfxImagePropRowBytes, 0, &row);
  id src = (__bridge id)sp, dst = (__bridge id)op;
  Protocol *want = mode == BUFFERS ? @protocol(MTLBuffer) : @protocol(MTLTexture);
  if (![src conformsToProtocol:want] || ![dst conformsToProtocol:want]) return kOfxStatErrImageFormat;
  if (mode == TEXTURES && (row != 0 || ((id<MTLTexture>)dst).pixelFormat != MTLPixelFormatRGBA32Float)) return kOfxStatErrImageFormat;

  OfxParamSetHandle ps;
  OfxParamHandle h;
  double g = 1.0;
  fx->getParamSet(e, &ps);
  params->paramGetHandle(ps, "gain", &h, NULL);
  params->paramGetValueAtTime(h, t, &g);

  static id<MTLComputePipelineState> pipelines[3];
  id<MTLComputePipelineState> pipeline = pipelines[mode];
  if (!pipeline) {
    NSError *err = nil;
    id<MTLLibrary> lib = [queue.device newLibraryWithSource:@(kernel_source) options:nil error:&err];
    id<MTLFunction> fn = [lib newFunctionWithName:mode == BUFFERS ? @"gain" : @"gain_tex"];
    pipeline = pipelines[mode] = fn ? [queue.device newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!pipeline) return kOfxStatFailed;
  }
  float gf = (float)g;
  uint32_t size[2] = {(uint32_t)(b[2] - b[0]), (uint32_t)(b[3] - b[1])};
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:pipeline];
  if (mode == BUFFERS) {
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBytes:&gf length:sizeof gf atIndex:2];
    [enc setBytes:size length:sizeof size atIndex:3];
  } else {
    [enc setTexture:src atIndex:0];
    [enc setTexture:dst atIndex:1];
    [enc setBytes:&gf length:sizeof gf atIndex:0];
  }
  MTLSize group = MTLSizeMake(8, 8, 1);
  [enc dispatchThreadgroups:MTLSizeMake((size[0] + 7) / 8, (size[1] + 7) / 8, 1) threadsPerThreadgroup:group];
  [enc endEncoding];
  [cb commit]; /* no wait: the host synchronises */
  fx->clipReleaseImage(si);
  fx->clipReleaseImage(oi);
  return kOfxStatOK;
}

static OfxStatus entry(const char *action, const void *handle, OfxPropertySetHandle in, int mode) {
  OfxImageEffectHandle e = (OfxImageEffectHandle)handle;
  if (!strcmp(action, kOfxActionLoad)) {
    props = host->fetchSuite(host->host, kOfxPropertySuite, 1);
    fx = host->fetchSuite(host->host, kOfxImageEffectSuite, 1);
    params = host->fetchSuite(host->host, kOfxParameterSuite, 1);
    return props && fx && params ? kOfxStatOK : kOfxStatErrMissingHostFeature;
  }
  if (!strcmp(action, kOfxActionDescribe)) return describe(e, mode);
  if (!strcmp(action, kOfxImageEffectActionDescribeInContext)) return describe_in_context(e);
  if (!strcmp(action, kOfxImageEffectActionRender)) return render(e, in, mode);
  return kOfxStatReplyDefault;
}

static OfxStatus metal_entry(const char *a, const void *h, OfxPropertySetHandle in, OfxPropertySetHandle out) {
  (void)out;
  return entry(a, h, in, BUFFERS);
}
static OfxStatus texture_entry(const char *a, const void *h, OfxPropertySetHandle in, OfxPropertySetHandle out) {
  (void)out;
  return entry(a, h, in, TEXTURES);
}
static OfxStatus gl_entry(const char *a, const void *h, OfxPropertySetHandle in, OfxPropertySetHandle out) {
  (void)out;
  return entry(a, h, in, GL);
}

static void set_host(OfxHost *h) { host = h; }

static OfxPlugin plugins[3] = {
  {kOfxImageEffectPluginApi, 1, "org.facet.test.MetalGain", 1, 0, set_host, metal_entry},
  {kOfxImageEffectPluginApi, 1, "org.facet.test.GLOnly", 1, 0, set_host, gl_entry},
  {kOfxImageEffectPluginApi, 1, "org.facet.test.MetalTexture", 1, 0, set_host, texture_entry},
};

EXPORT int OfxGetNumberOfPlugins(void) { return 3; }
EXPORT OfxPlugin *OfxGetPlugin(int n) { return (n >= 0 && n < 3) ? &plugins[n] : NULL; }
