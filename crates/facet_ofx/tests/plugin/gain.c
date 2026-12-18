/* A test OpenFX plugin, written against the official headers only:
 * output = source * gain (RGB), optionally inverted, for one channel or
 * all. Rows are processed through the host's multithread suite and a
 * scratch block comes from the memory suite. */
#include <stdlib.h>
#include <string.h>
#include "ofxImageEffect.h"
#include "ofxMemory.h"
#include "ofxMessage.h"
#include "ofxMultiThread.h"

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

static OfxHost *host;
static const OfxPropertySuiteV1 *props;
static const OfxImageEffectSuiteV1 *fx;
static const OfxParameterSuiteV1 *params;
static const OfxMemorySuiteV1 *mem;
static const OfxMultiThreadSuiteV1 *mt;
static const OfxMessageSuiteV1 *msg;

typedef struct { int created; } InstanceData;

typedef struct {
  const float *src; float *dst; int w, h, src_row, dst_row;
  double gain; int invert, channel;
} Job;

static void rows(unsigned int index, unsigned int count, void *arg) {
  Job *j = (Job *)arg;
  for (int y = (int)index; y < j->h; y += (int)count) {
    const float *s = (const float *)((const char *)j->src + (size_t)y * j->src_row);
    float *d = (float *)((char *)j->dst + (size_t)y * j->dst_row);
    for (int x = 0; x < j->w; x++) {
      for (int c = 0; c < 4; c++) {
        float v = s[x * 4 + c];
        if (c < 3 && (j->channel == 0 || c == j->channel - 1)) {
          v = (float)(v * j->gain);
          if (j->invert) v = 1.0f - v;
        }
        d[x * 4 + c] = v;
      }
    }
  }
}

static OfxStatus describe(OfxImageEffectHandle e) {
  OfxPropertySetHandle p;
  fx->getPropertySet(e, &p);
  props->propSetString(p, kOfxPropLabel, 0, "Test Gain");
  props->propSetString(p, kOfxImageEffectPluginPropGrouping, 0, "Facet Tests");
  props->propSetString(p, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);
  props->propSetString(p, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
  props->propSetInt(p, kOfxImageEffectPropSupportsTiles, 0, 0);
  return kOfxStatOK;
}

static OfxStatus describe_in_context(OfxImageEffectHandle e, OfxPropertySetHandle in) {
  char *ctx = NULL;
  props->propGetString(in, kOfxImageEffectPropContext, 0, &ctx);
  if (!ctx || strcmp(ctx, kOfxImageEffectContextFilter)) return kOfxStatErrUnsupported;
  OfxPropertySetHandle c;
  fx->clipDefine(e, kOfxImageEffectSimpleSourceClipName, &c);
  props->propSetString(c, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
  fx->clipDefine(e, kOfxImageEffectOutputClipName, &c);
  props->propSetString(c, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);

  OfxParamSetHandle ps;
  OfxPropertySetHandle pp;
  fx->getParamSet(e, &ps);
  params->paramDefine(ps, kOfxParamTypeDouble, "gain", &pp);
  props->propSetString(pp, kOfxPropLabel, 0, "Gain");
  props->propSetDouble(pp, kOfxParamPropDefault, 0, 2.0);
  props->propSetDouble(pp, kOfxParamPropDisplayMin, 0, 0.0);
  props->propSetDouble(pp, kOfxParamPropDisplayMax, 0, 4.0);
  params->paramDefine(ps, kOfxParamTypeBoolean, "invert", &pp);
  props->propSetInt(pp, kOfxParamPropDefault, 0, 0);
  params->paramDefine(ps, kOfxParamTypeChoice, "channel", &pp);
  props->propSetString(pp, kOfxParamPropChoiceOption, 0, "All");
  props->propSetString(pp, kOfxParamPropChoiceOption, 1, "Red");
  props->propSetString(pp, kOfxParamPropChoiceOption, 2, "Green");
  props->propSetString(pp, kOfxParamPropChoiceOption, 3, "Blue");
  params->paramDefine(ps, kOfxParamTypeRGB, "tint", &pp);
  double tint[3] = {1.0, 0.5, 0.25};
  props->propSetDoubleN(pp, kOfxParamPropDefault, 3, tint);
  params->paramDefine(ps, kOfxParamTypeGroup, "advanced", &pp);
  return kOfxStatOK;
}

static OfxStatus create(OfxImageEffectHandle e) {
  OfxPropertySetHandle p;
  fx->getPropertySet(e, &p);
  InstanceData *d = (InstanceData *)malloc(sizeof *d);
  d->created = 1;
  props->propSetPointer(p, kOfxPropInstanceData, 0, d);
  msg->message(e, kOfxMessageLog, NULL, "created %s with %d", "gain", 42);
  return kOfxStatOK;
}

static OfxStatus destroy(OfxImageEffectHandle e) {
  OfxPropertySetHandle p;
  void *d = NULL;
  fx->getPropertySet(e, &p);
  props->propGetPointer(p, kOfxPropInstanceData, 0, &d);
  free(d);
  return kOfxStatOK;
}

static OfxStatus render(OfxImageEffectHandle e, OfxPropertySetHandle in) {
  OfxPropertySetHandle p;
  void *d = NULL;
  fx->getPropertySet(e, &p);
  props->propGetPointer(p, kOfxPropInstanceData, 0, &d);
  if (!d || !((InstanceData *)d)->created) return kOfxStatErrBadHandle;

  OfxTime t;
  props->propGetDouble(in, kOfxPropTime, 0, &t);
  OfxImageClipHandle sc, oc;
  fx->clipGetHandle(e, kOfxImageEffectSimpleSourceClipName, &sc, NULL);
  fx->clipGetHandle(e, kOfxImageEffectOutputClipName, &oc, NULL);
  OfxPropertySetHandle si, oi;
  if (fx->clipGetImage(sc, t, NULL, &si) != kOfxStatOK) return kOfxStatFailed;
  if (fx->clipGetImage(oc, t, NULL, &oi) != kOfxStatOK) return kOfxStatFailed;
  char *depth = NULL;
  props->propGetString(si, kOfxImageEffectPropPixelDepth, 0, &depth);
  if (!depth || strcmp(depth, kOfxBitDepthFloat)) return kOfxStatErrFormat;

  Job j;
  int b[4];
  props->propGetPointer(si, kOfxImagePropData, 0, (void **)&j.src);
  props->propGetPointer(oi, kOfxImagePropData, 0, (void **)&j.dst);
  props->propGetIntN(oi, kOfxImagePropBounds, 4, b);
  props->propGetInt(si, kOfxImagePropRowBytes, 0, &j.src_row);
  props->propGetInt(oi, kOfxImagePropRowBytes, 0, &j.dst_row);
  j.w = b[2] - b[0];
  j.h = b[3] - b[1];

  OfxParamSetHandle ps;
  OfxParamHandle h;
  fx->getParamSet(e, &ps);
  params->paramGetHandle(ps, "gain", &h, NULL);
  params->paramGetValueAtTime(h, t, &j.gain);
  params->paramGetHandle(ps, "invert", &h, NULL);
  params->paramGetValue(h, &j.invert);
  params->paramGetHandle(ps, "channel", &h, NULL);
  params->paramGetValue(h, &j.channel);
  double r, g, bl;
  params->paramGetHandle(ps, "tint", &h, NULL);
  params->paramGetValue(h, &r, &g, &bl);
  if (r != 1.0 || g != 0.5 || bl != 0.25) return kOfxStatErrValue;

  void *scratch = NULL;
  if (mem->memoryAlloc(NULL, 1 << 16, &scratch) != kOfxStatOK || !scratch) return kOfxStatErrMemory;
  memset(scratch, 0, 1 << 16);
  mem->memoryFree(scratch);

  OfxMutexHandle m;
  mt->mutexCreate(&m, 0);
  mt->mutexLock(m);
  mt->mutexLock(m); /* recursive */
  mt->mutexUnLock(m);
  mt->mutexUnLock(m);
  mt->mutexDestroy(m);

  unsigned int cpus = 1;
  mt->multiThreadNumCPUs(&cpus);
  mt->multiThread(rows, cpus < 4 ? cpus : 4, &j);
  fx->clipReleaseImage(si);
  fx->clipReleaseImage(oi);
  return kOfxStatOK;
}

static OfxStatus main_entry(const char *action, const void *handle, OfxPropertySetHandle in, OfxPropertySetHandle out) {
  (void)out;
  OfxImageEffectHandle e = (OfxImageEffectHandle)handle;
  if (!strcmp(action, kOfxActionLoad)) {
    props = host->fetchSuite(host->host, kOfxPropertySuite, 1);
    fx = host->fetchSuite(host->host, kOfxImageEffectSuite, 1);
    params = host->fetchSuite(host->host, kOfxParameterSuite, 1);
    mem = host->fetchSuite(host->host, kOfxMemorySuite, 1);
    mt = host->fetchSuite(host->host, kOfxMultiThreadSuite, 1);
    msg = host->fetchSuite(host->host, kOfxMessageSuite, 1);
    if (!props || !fx || !params || !mem || !mt || !msg) return kOfxStatErrMissingHostFeature;
    char *name = NULL;
    props->propGetString(host->host, kOfxPropName, 0, &name);
    return name ? kOfxStatOK : kOfxStatFailed;
  }
  if (!strcmp(action, kOfxActionDescribe)) return describe(e);
  if (!strcmp(action, kOfxImageEffectActionDescribeInContext)) return describe_in_context(e, in);
  if (!strcmp(action, kOfxActionCreateInstance)) return create(e);
  if (!strcmp(action, kOfxActionDestroyInstance)) return destroy(e);
  if (!strcmp(action, kOfxImageEffectActionRender)) return render(e, in);
  return kOfxStatReplyDefault;
}

static void set_host(OfxHost *h) { host = h; }

static OfxPlugin plugins[2] = {
  {kOfxImageEffectPluginApi, 1, "org.facet.test.Gain", 1, 2, set_host, main_entry},
  /* A plugin of another API: skipped. */
  {"SomeOtherAPI", 1, "org.facet.test.Other", 1, 0, set_host, main_entry},
};

EXPORT int OfxGetNumberOfPlugins(void) { return 2; }
EXPORT OfxPlugin *OfxGetPlugin(int n) { return (n >= 0 && n < 2) ? &plugins[n] : NULL; }
