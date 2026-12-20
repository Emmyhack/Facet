#include <stdio.h>
/* Thin C layer over LibRaw: compiled against the installed headers so Rust
 * never depends on LibRaw's struct layouts. */
#include <libraw.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int width, height;          /* processed (upright) size */
    int raw_width, raw_height;
    int colors;
    float cam_mul[4];           /* as shot white balance multipliers */
    float pre_mul[4];           /* daylight multipliers */
    float rgb_cam[3][4];        /* white balanced camera RGB -> linear sRGB */
    int flip;
    char make[64], model[64], lens[128], lens_make[64];
    float iso, shutter, aperture, focal;
    float focal_35;
    long long timestamp;
    unsigned filters;
    float baseline_exposure;    /* DNG BaselineExposure in EV (0 when absent) */
} facet_raw_info;

typedef struct {
    libraw_data_t *lr;
    libraw_processed_image_t *img;
    libraw_processed_image_t *thumb;
} facet_raw;

/* For a layout test on the Rust side. */
size_t facet_raw_info_size(void) { return sizeof(facet_raw_info); }

static void copy_str(char *dst, const char *src, size_t n) {
    strncpy(dst, src ? src : "", n - 1);
    dst[n - 1] = 0;
}

facet_raw *facet_raw_open(const char *path, char *err, int errlen) {
    libraw_data_t *lr = libraw_init(0);
    if (!lr) { copy_str(err, "libraw_init failed", errlen); return NULL; }
    int r = libraw_open_file(lr, path);
    if (r != LIBRAW_SUCCESS) { copy_str(err, libraw_strerror(r), errlen); libraw_close(lr); return NULL; }
    facet_raw *h = calloc(1, sizeof(facet_raw));
    h->lr = lr;
    return h;
}

void facet_raw_info_get(facet_raw *h, facet_raw_info *o) {
    libraw_data_t *lr = h->lr;
    memset(o, 0, sizeof(*o));
    int fl = lr->sizes.flip;
    int w = lr->sizes.iwidth ? lr->sizes.iwidth : lr->sizes.width;
    int hh = lr->sizes.iheight ? lr->sizes.iheight : lr->sizes.height;
    if (h->img) { w = h->img->width; hh = h->img->height; }
    else if (fl & 4) { int t = w; w = hh; hh = t; }
    o->width = w; o->height = hh;
    o->raw_width = lr->sizes.raw_width; o->raw_height = lr->sizes.raw_height;
    o->colors = lr->idata.colors;
    o->filters = lr->idata.filters;
    for (int i = 0; i < 4; i++) { o->cam_mul[i] = lr->color.cam_mul[i]; o->pre_mul[i] = lr->color.pre_mul[i]; }
    for (int i = 0; i < 3; i++) for (int j = 0; j < 4; j++) o->rgb_cam[i][j] = lr->color.rgb_cam[i][j];
    o->flip = fl;
    copy_str(o->make, lr->idata.make, sizeof o->make);
    copy_str(o->model, lr->idata.model, sizeof o->model);
    copy_str(o->lens, lr->lens.Lens, sizeof o->lens);
    copy_str(o->lens_make, lr->lens.LensMake, sizeof o->lens_make);
    o->iso = lr->other.iso_speed; o->shutter = lr->other.shutter;
    o->aperture = lr->other.aperture; o->focal = lr->other.focal_len;
    o->focal_35 = (float)lr->lens.FocalLengthIn35mmFormat;
    o->timestamp = (long long)lr->other.timestamp;
    /* Only DNGs carry it; for other files LibRaw leaves a placeholder. */
    o->baseline_exposure = lr->idata.dng_version ? lr->color.dng_levels.baseline_exposure : 0.0f;
}

/* highlight: LibRaw mode (0 clip, 1 unclip, 2 blend, 3..9 rebuild).
 * quality: demosaic (0 linear, 1 VNG, 2 PPG, 3 AHD, 4 DCB, 11 DHT, 12 AAHD).
 * Output: 16 bit linear camera RGB, white balanced as shot, upright. */
int facet_raw_process(facet_raw *h, int half_size, int highlight, int quality, char *err, int errlen) {
    libraw_data_t *lr = h->lr;
    lr->params.output_color = 0;
    lr->params.output_bps = 16;
    lr->params.gamm[0] = 1.0; lr->params.gamm[1] = 1.0;
    lr->params.no_auto_bright = 1;
    lr->params.use_camera_wb = 1;
    lr->params.use_camera_matrix = 1;
    lr->params.half_size = half_size;
    lr->params.highlight = highlight;
    lr->params.user_qual = quality;
    // LibRaw forgets the camera when unpacking fails: keep its name for the error.
    char camera[160];
    snprintf(camera, sizeof camera, "%s %s", lr->idata.make, lr->idata.model);
    int r = libraw_unpack(lr);
    if (r == LIBRAW_FILE_UNSUPPORTED && camera[0] != ' ') {
        // A camera LibRaw knows, in a compression it cannot decode.
        snprintf(err, errlen, "LibRaw %s cannot decode this %s file's compression", libraw_version(), camera);
        return r;
    }
    if (r != LIBRAW_SUCCESS) { copy_str(err, libraw_strerror(r), errlen); return r; }
    r = libraw_dcraw_process(lr);
    if (r != LIBRAW_SUCCESS) { copy_str(err, libraw_strerror(r), errlen); return r; }
    int e = 0;
    h->img = libraw_dcraw_make_mem_image(lr, &e);
    if (!h->img) { copy_str(err, libraw_strerror(e), errlen); return e ? e : -1; }
    if (h->img->bits != 16 || h->img->colors != 3) { copy_str(err, "unexpected LibRaw output format", errlen); return -2; }
    return 0;
}

const unsigned short *facet_raw_pixels(facet_raw *h, int *w, int *hh) {
    if (!h->img) return NULL;
    *w = h->img->width; *hh = h->img->height;
    return (const unsigned short *)h->img->data;
}

/* The camera's embedded preview. kind: 1 JPEG (data, len), 2 RGB bitmap
 * (w x h x colors, 8 bits). Returns 0 on success. */
int facet_raw_thumb(facet_raw *h, const unsigned char **data, int *len, int *kind, int *w, int *hh, int *colors, int *bits) {
    int r = libraw_unpack_thumb(h->lr);
    if (r != LIBRAW_SUCCESS) return r;
    int e = 0;
    h->thumb = libraw_dcraw_make_mem_thumb(h->lr, &e);
    if (!h->thumb) return e ? e : -1;
    *data = h->thumb->data; *len = (int)h->thumb->data_size;
    *kind = h->thumb->type == LIBRAW_IMAGE_JPEG ? 1 : 2;
    *w = h->thumb->width; *hh = h->thumb->height; *colors = h->thumb->colors; *bits = h->thumb->bits;
    return 0;
}

void facet_raw_close(facet_raw *h) {
    if (!h) return;
    if (h->thumb) libraw_dcraw_clear_mem(h->thumb);
    if (h->img) libraw_dcraw_clear_mem(h->img);
    libraw_close(h->lr);
    free(h);
}
