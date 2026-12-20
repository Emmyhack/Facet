// C layer over OpenColorIO for Facet: load a config, list its colourspaces,
// displays and views, and run CPU processors over float RGB.
#include <OpenColorIO/OpenColorIO.h>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace OCIO = OCIO_NAMESPACE;

struct facet_ocio {
    OCIO::ConstConfigRcPtr config;
    std::string scratch;
};

static void set_err(char *err, int len, const char *msg) {
    if (!err || len <= 0) return;
    std::strncpy(err, msg, len - 1);
    err[len - 1] = 0;
}

/* Strings returned below are owned by the config (or by `scratch`, until the
 * next call on the handle); the Rust side copies each one at once. */

extern "C" {

facet_ocio *facet_ocio_load(const char *path, char *err, int len) {
    try {
        // Owned until the config validates: a bad config frees it.
        auto h = std::make_unique<facet_ocio>();
        h->config = OCIO::Config::CreateFromFile(path);
        h->config->validate();
        return h.release();
    } catch (const std::exception &e) {
        set_err(err, len, e.what());
        return nullptr;
    }
}

void facet_ocio_free(facet_ocio *h) { delete h; }

int facet_ocio_num_spaces(facet_ocio *h) {
    return h->config->getNumColorSpaces(OCIO::SEARCH_REFERENCE_SPACE_SCENE, OCIO::COLORSPACE_ACTIVE);
}

const char *facet_ocio_space(facet_ocio *h, int i) {
    return h->config->getColorSpaceNameByIndex(OCIO::SEARCH_REFERENCE_SPACE_SCENE, OCIO::COLORSPACE_ACTIVE, i);
}

const char *facet_ocio_space_family(facet_ocio *h, const char *name) {
    auto cs = h->config->getColorSpace(name);
    return cs ? cs->getFamily() : "";
}

int facet_ocio_num_displays(facet_ocio *h) { return h->config->getNumDisplays(); }
const char *facet_ocio_display(facet_ocio *h, int i) { return h->config->getDisplay(i); }
int facet_ocio_num_views(facet_ocio *h, const char *display) { return h->config->getNumViews(display); }
const char *facet_ocio_view(facet_ocio *h, const char *display, int i) { return h->config->getView(display, i); }

/* The colourspace for a role ("" if the config lacks it). */
const char *facet_ocio_role(facet_ocio *h, const char *role) {
    if (!h->config->hasRole(role)) return "";
    auto cs = h->config->getColorSpace(role);
    if (!cs) return "";
    h->scratch = cs->getName();
    return h->scratch.c_str();
}

/* Whether a colourspace exists (by name or alias). */
int facet_ocio_has_space(facet_ocio *h, const char *name) { return h->config->getColorSpace(name) ? 1 : 0; }

static int run(OCIO::ConstProcessorRcPtr p, float *rgb, long n, char *err, int len) {
    auto cpu = p->getOptimizedCPUProcessor(OCIO::OPTIMIZATION_LOSSLESS);
    OCIO::PackedImageDesc img(rgb, n, 1, 3);
    cpu->apply(img);
    return 0;
}

/* src -> dst over n RGB triples, in place. */
int facet_ocio_convert(facet_ocio *h, const char *src, const char *dst, float *rgb, long n, char *err, int len) {
    try {
        return run(h->config->getProcessor(src, dst), rgb, n, err, len);
    } catch (const std::exception &e) {
        set_err(err, len, e.what());
        return -1;
    }
}

/* src -> display/view over n RGB triples, in place. */
int facet_ocio_display_view(facet_ocio *h, const char *src, const char *display, const char *view, float *rgb, long n, char *err, int len) {
    try {
        auto t = OCIO::DisplayViewTransform::Create();
        t->setSrc(src);
        t->setDisplay(display);
        t->setView(view);
        return run(h->config->getProcessor(t), rgb, n, err, len);
    } catch (const std::exception &e) {
        set_err(err, len, e.what());
        return -1;
    }
}

}
