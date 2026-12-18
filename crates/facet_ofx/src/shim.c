/* The OpenFX suites Facet hosts, laid out by the official headers. Every
 * entry is a Rust function (src/host.rs), except the variadic ones, which
 * stable Rust cannot define: they are unpacked here and passed on. */
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include "ofxImageEffect.h"
#include "ofxMemory.h"
#include "ofxMessage.h"
#include "ofxMultiThread.h"
#include "ofxParam.h"
#include "ofxProperty.h"

_Static_assert(kOfxStatOK == 0 && kOfxStatFailed == 1 && kOfxStatErrUnknown == 3, "status codes");
_Static_assert(kOfxStatErrUnsupported == 5 && kOfxStatErrBadHandle == 9 && kOfxStatErrBadIndex == 10, "status codes");
_Static_assert(kOfxStatErrValue == 11 && kOfxStatReplyDefault == 14 && kOfxStatErrMemory == 8, "status codes");

/* Rust: properties. */
OfxStatus facet_propSetPointer(OfxPropertySetHandle, const char *, int, void *);
OfxStatus facet_propSetString(OfxPropertySetHandle, const char *, int, const char *);
OfxStatus facet_propSetDouble(OfxPropertySetHandle, const char *, int, double);
OfxStatus facet_propSetInt(OfxPropertySetHandle, const char *, int, int);
OfxStatus facet_propSetPointerN(OfxPropertySetHandle, const char *, int, void *const *);
OfxStatus facet_propSetStringN(OfxPropertySetHandle, const char *, int, const char *const *);
OfxStatus facet_propSetDoubleN(OfxPropertySetHandle, const char *, int, const double *);
OfxStatus facet_propSetIntN(OfxPropertySetHandle, const char *, int, const int *);
OfxStatus facet_propGetPointer(OfxPropertySetHandle, const char *, int, void **);
OfxStatus facet_propGetString(OfxPropertySetHandle, const char *, int, char **);
OfxStatus facet_propGetDouble(OfxPropertySetHandle, const char *, int, double *);
OfxStatus facet_propGetInt(OfxPropertySetHandle, const char *, int, int *);
OfxStatus facet_propGetPointerN(OfxPropertySetHandle, const char *, int, void **);
OfxStatus facet_propGetStringN(OfxPropertySetHandle, const char *, int, char **);
OfxStatus facet_propGetDoubleN(OfxPropertySetHandle, const char *, int, double *);
OfxStatus facet_propGetIntN(OfxPropertySetHandle, const char *, int, int *);
OfxStatus facet_propReset(OfxPropertySetHandle, const char *);
OfxStatus facet_propGetDimension(OfxPropertySetHandle, const char *, int *);

/* Rust: image effects. */
OfxStatus facet_getPropertySet(OfxImageEffectHandle, OfxPropertySetHandle *);
OfxStatus facet_getParamSet(OfxImageEffectHandle, OfxParamSetHandle *);
OfxStatus facet_clipDefine(OfxImageEffectHandle, const char *, OfxPropertySetHandle *);
OfxStatus facet_clipGetHandle(OfxImageEffectHandle, const char *, OfxImageClipHandle *, OfxPropertySetHandle *);
OfxStatus facet_clipGetPropertySet(OfxImageClipHandle, OfxPropertySetHandle *);
OfxStatus facet_clipGetImage(OfxImageClipHandle, OfxTime, const OfxRectD *, OfxPropertySetHandle *);
OfxStatus facet_clipReleaseImage(OfxPropertySetHandle);
OfxStatus facet_clipGetRegionOfDefinition(OfxImageClipHandle, OfxTime, OfxRectD *);
int facet_abort(OfxImageEffectHandle);
OfxStatus facet_imageMemoryAlloc(OfxImageEffectHandle, size_t, OfxImageMemoryHandle *);
OfxStatus facet_imageMemoryFree(OfxImageMemoryHandle);
OfxStatus facet_imageMemoryLock(OfxImageMemoryHandle, void **);
OfxStatus facet_imageMemoryUnlock(OfxImageMemoryHandle);

/* Rust: parameters. Kinds: 0 none, 1 doubles, 2 ints, 3 string. */
OfxStatus facet_paramDefine(OfxParamSetHandle, const char *, const char *, OfxPropertySetHandle *);
OfxStatus facet_paramGetHandle(OfxParamSetHandle, const char *, OfxParamHandle *, OfxPropertySetHandle *);
OfxStatus facet_paramSetGetPropertySet(OfxParamSetHandle, OfxPropertySetHandle *);
OfxStatus facet_paramGetPropertySet(OfxParamHandle, OfxPropertySetHandle *);
int facet_param_get(OfxParamHandle, double *d, int *i, const char **s, int *n);
int facet_param_kind(OfxParamHandle, int *n);
OfxStatus facet_param_set(OfxParamHandle, const double *d, const int *i, const char *s);

/* Rust: memory, threads, messages. */
OfxStatus facet_memoryAlloc(void *, size_t, void **);
OfxStatus facet_memoryFree(void *);
OfxStatus facet_multiThread(OfxThreadFunctionV1, unsigned int, void *);
OfxStatus facet_multiThreadNumCPUs(unsigned int *);
OfxStatus facet_multiThreadIndex(unsigned int *);
int facet_multiThreadIsSpawnedThread(void);
OfxStatus facet_mutexCreate(OfxMutexHandle *, int);
OfxStatus facet_mutexDestroy(const OfxMutexHandle);
OfxStatus facet_mutexLock(const OfxMutexHandle);
OfxStatus facet_mutexUnLock(const OfxMutexHandle);
OfxStatus facet_mutexTryLock(const OfxMutexHandle);
OfxStatus facet_message(const char *type, const char *id, const char *text);

static OfxStatus get_values(OfxParamHandle h, va_list ap) {
  double d[4];
  int i[4], n = 0;
  const char *s = NULL;
  int kind = facet_param_get(h, d, i, &s, &n);
  for (int k = 0; k < n; k++) {
    if (kind == 1) *va_arg(ap, double *) = d[k];
    else if (kind == 2) *va_arg(ap, int *) = i[k];
  }
  if (kind == 3) *va_arg(ap, const char **) = s;
  return kind == 0 ? kOfxStatErrBadHandle : kOfxStatOK;
}

static OfxStatus set_values(OfxParamHandle h, va_list ap) {
  double d[4] = {0};
  int i[4] = {0}, n = 0;
  const char *s = NULL;
  int kind = facet_param_kind(h, &n);
  for (int k = 0; k < n && k < 4; k++) {
    if (kind == 1) d[k] = va_arg(ap, double);
    else if (kind == 2) i[k] = va_arg(ap, int);
  }
  if (kind == 3) s = va_arg(ap, const char *);
  if (kind == 0) return kOfxStatErrBadHandle;
  return facet_param_set(h, d, i, s);
}

static OfxStatus paramGetValue(OfxParamHandle h, ...) {
  va_list ap;
  va_start(ap, h);
  OfxStatus st = get_values(h, ap);
  va_end(ap);
  return st;
}

/* TODO: animation; every parameter holds one value at all times. */
static OfxStatus paramGetValueAtTime(OfxParamHandle h, OfxTime t, ...) {
  va_list ap;
  va_start(ap, t);
  OfxStatus st = get_values(h, ap);
  va_end(ap);
  return st;
}

static OfxStatus zeros(OfxParamHandle h, va_list ap) {
  int n = 0;
  int kind = facet_param_kind(h, &n);
  if (kind != 1) return kOfxStatErrUnsupported;
  for (int k = 0; k < n; k++) *va_arg(ap, double *) = 0.0;
  return kOfxStatOK;
}

static OfxStatus paramGetDerivative(OfxParamHandle h, OfxTime t, ...) {
  va_list ap;
  va_start(ap, t);
  OfxStatus st = zeros(h, ap);
  va_end(ap);
  return st;
}

/* Constant values: the integral is the value times the span. */
static OfxStatus paramGetIntegral(OfxParamHandle h, OfxTime t1, OfxTime t2, ...) {
  double d[4];
  int i[4], n = 0;
  const char *s = NULL;
  if (facet_param_get(h, d, i, &s, &n) != 1) return kOfxStatErrUnsupported;
  va_list ap;
  va_start(ap, t2);
  for (int k = 0; k < n; k++) *va_arg(ap, double *) = d[k] * (t2 - t1);
  va_end(ap);
  return kOfxStatOK;
}

static OfxStatus paramSetValue(OfxParamHandle h, ...) {
  va_list ap;
  va_start(ap, h);
  OfxStatus st = set_values(h, ap);
  va_end(ap);
  return st;
}

static OfxStatus paramSetValueAtTime(OfxParamHandle h, OfxTime t, ...) {
  va_list ap;
  va_start(ap, t);
  OfxStatus st = set_values(h, ap);
  va_end(ap);
  return st;
}

static OfxStatus paramGetNumKeys(OfxParamHandle h, unsigned int *n) { (void)h; *n = 0; return kOfxStatOK; }
static OfxStatus paramGetKeyTime(OfxParamHandle h, unsigned int k, OfxTime *t) { (void)h; (void)k; (void)t; return kOfxStatErrBadIndex; }
static OfxStatus paramGetKeyIndex(OfxParamHandle h, OfxTime t, int dir, int *i) { (void)h; (void)t; (void)dir; *i = -1; return kOfxStatFailed; }
static OfxStatus paramDeleteKey(OfxParamHandle h, OfxTime t) { (void)h; (void)t; return kOfxStatErrBadIndex; }
static OfxStatus paramDeleteAllKeys(OfxParamHandle h) { (void)h; return kOfxStatOK; }
static OfxStatus paramCopy(OfxParamHandle to, OfxParamHandle from, OfxTime off, const OfxRangeD *r) {
  (void)off; (void)r;
  double d[4];
  int i[4], n = 0, m = 0;
  const char *s = NULL;
  int kind = facet_param_get(from, d, i, &s, &n);
  if (kind == 0 || facet_param_kind(to, &m) != kind || m != n) return kOfxStatErrValue;
  return facet_param_set(to, d, i, s);
}
static OfxStatus paramEditBegin(OfxParamSetHandle h, const char *name) { (void)h; (void)name; return kOfxStatOK; }
static OfxStatus paramEditEnd(OfxParamSetHandle h) { (void)h; return kOfxStatOK; }

static OfxStatus message(void *handle, const char *type, const char *id, const char *format, ...) {
  (void)handle;
  char text[1024];
  va_list ap;
  va_start(ap, format);
  vsnprintf(text, sizeof text, format ? format : "", ap);
  va_end(ap);
  return facet_message(type, id, text);
}
static OfxStatus setPersistentMessage(void *handle, const char *type, const char *id, const char *format, ...) {
  (void)handle;
  char text[1024];
  va_list ap;
  va_start(ap, format);
  vsnprintf(text, sizeof text, format ? format : "", ap);
  va_end(ap);
  return facet_message(type, id, text);
}
static OfxStatus clearPersistentMessage(void *handle) { (void)handle; return kOfxStatOK; }

static const OfxPropertySuiteV1 property_suite = {
  facet_propSetPointer, facet_propSetString, facet_propSetDouble, facet_propSetInt,
  facet_propSetPointerN, facet_propSetStringN, facet_propSetDoubleN, facet_propSetIntN,
  facet_propGetPointer, facet_propGetString, facet_propGetDouble, facet_propGetInt,
  facet_propGetPointerN, facet_propGetStringN, facet_propGetDoubleN, facet_propGetIntN,
  facet_propReset, facet_propGetDimension,
};

static const OfxImageEffectSuiteV1 effect_suite = {
  facet_getPropertySet, facet_getParamSet, facet_clipDefine, facet_clipGetHandle,
  facet_clipGetPropertySet, facet_clipGetImage, facet_clipReleaseImage, facet_clipGetRegionOfDefinition,
  facet_abort, facet_imageMemoryAlloc, facet_imageMemoryFree, facet_imageMemoryLock, facet_imageMemoryUnlock,
};

static const OfxParameterSuiteV1 param_suite = {
  facet_paramDefine, facet_paramGetHandle, facet_paramSetGetPropertySet, facet_paramGetPropertySet,
  paramGetValue, paramGetValueAtTime, paramGetDerivative, paramGetIntegral,
  paramSetValue, paramSetValueAtTime, paramGetNumKeys, paramGetKeyTime, paramGetKeyIndex,
  paramDeleteKey, paramDeleteAllKeys, paramCopy, paramEditBegin, paramEditEnd,
};

static const OfxMemorySuiteV1 memory_suite = {facet_memoryAlloc, facet_memoryFree};

static const OfxMultiThreadSuiteV1 thread_suite = {
  facet_multiThread, facet_multiThreadNumCPUs, facet_multiThreadIndex, facet_multiThreadIsSpawnedThread,
  facet_mutexCreate, facet_mutexDestroy, facet_mutexLock, facet_mutexUnLock, facet_mutexTryLock,
};

static const OfxMessageSuiteV1 message_suite_v1 = {message};
static const OfxMessageSuiteV2 message_suite_v2 = {message, setPersistentMessage, clearPersistentMessage};

const void *facet_fetch_suite(OfxPropertySetHandle host, const char *name, int version) {
  (void)host;
  if (!name) return NULL;
  if (!strcmp(name, kOfxPropertySuite) && version == 1) return &property_suite;
  if (!strcmp(name, kOfxImageEffectSuite) && version == 1) return &effect_suite;
  if (!strcmp(name, kOfxParameterSuite) && version == 1) return &param_suite;
  if (!strcmp(name, kOfxMemorySuite) && version == 1) return &memory_suite;
  if (!strcmp(name, kOfxMultiThreadSuite) && version == 1) return &thread_suite;
  if (!strcmp(name, kOfxMessageSuite) && version == 1) return &message_suite_v1;
  if (!strcmp(name, kOfxMessageSuite) && version == 2) return &message_suite_v2;
  return NULL;
}
