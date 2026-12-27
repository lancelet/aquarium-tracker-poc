/*
 * PNG and JPEG decoding and encoding for FishnetLarge.Image, in memory only: bytes in, bytes out.
 * Nothing here opens a file. The Lean side (FishnetLarge/Image/Codec.lean) declares these functions,
 * checks what they return and builds the Image values.
 *
 * The work is done by stb_image (v2.34) and stb_image_write (v1.19), public domain, copied beside
 * this file unchanged from https://github.com/nothings/stb at commit
 * 21866938dc8288aec83f31bb02e655a0d3847cd7. Only their PNG and JPEG decoders are compiled in.
 */
#include <lean/lean.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STBI_WRITE_NO_STDIO
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

/* A Lean ByteArray holding a copy of `size` bytes. */
static lean_obj_res byte_array(const unsigned char *bytes, size_t size) {
    lean_obj_res out = lean_alloc_sarray(1, size, size);
    if (size > 0) memcpy(lean_sarray_cptr(out), bytes, size);
    return out;
}

/* Except.error message : Except String _ */
static lean_obj_res except_error(const char *message) {
    lean_obj_res e = lean_alloc_ctor(0, 1, 0);
    lean_ctor_set(e, 0, lean_mk_string(message));
    return e;
}

/*
 * fishnet_image_decode : (bytes : @& ByteArray) → Except String (Nat × Nat × ByteArray)
 *
 * Decodes a PNG or JPEG to (width, height, pixels): three bytes a pixel (red, green, blue), row by
 * row from the top, whatever the file's own channels and bit depth. On failure, the library's reason.
 */
LEAN_EXPORT lean_obj_res fishnet_image_decode(b_lean_obj_arg bytes) {
    size_t size = lean_sarray_size(bytes);
    if (size > INT_MAX) return except_error("more bytes than the decoder accepts");
    int width = 0, height = 0, channels = 0;
    unsigned char *pixels = stbi_load_from_memory(lean_sarray_cptr(bytes), (int)size, &width, &height, &channels, 3);
    if (pixels == NULL) {
        const char *reason = stbi_failure_reason();
        return except_error(reason ? reason : "could not be decoded");
    }
    lean_obj_res data = byte_array(pixels, (size_t)width * (size_t)height * 3);
    stbi_image_free(pixels);

    lean_obj_res rest = lean_alloc_ctor(0, 2, 0);            /* (height, pixels) */
    lean_ctor_set(rest, 0, lean_usize_to_nat((size_t)height));
    lean_ctor_set(rest, 1, data);
    lean_obj_res triple = lean_alloc_ctor(0, 2, 0);          /* (width, (height, pixels)) */
    lean_ctor_set(triple, 0, lean_usize_to_nat((size_t)width));
    lean_ctor_set(triple, 1, rest);
    lean_obj_res ok = lean_alloc_ctor(1, 1, 0);              /* Except.ok */
    lean_ctor_set(ok, 0, triple);
    return ok;
}

/* The bytes an encoder has written so far. `failed` is set when memory ran out. */
typedef struct {
    unsigned char *bytes;
    size_t size, capacity;
    int failed;
} sink;

static void sink_write(void *context, void *data, int size) {
    sink *s = (sink *)context;
    if (s->failed || size <= 0) return;
    size_t needed = s->size + (size_t)size;
    if (needed > s->capacity) {
        size_t capacity = s->capacity ? s->capacity * 2 : 1 << 16;
        while (capacity < needed) capacity *= 2;
        unsigned char *grown = (unsigned char *)realloc(s->bytes, capacity);
        if (grown == NULL) { s->failed = 1; return; }
        s->bytes = grown;
        s->capacity = capacity;
    }
    memcpy(s->bytes + s->size, data, (size_t)size);
    s->size += (size_t)size;
}

/* What the encoder wrote, or an empty ByteArray if it failed (no encoded image is empty). */
static lean_obj_res sink_result(sink *s, int written) {
    lean_obj_res out = (written && !s->failed) ? byte_array(s->bytes, s->size) : byte_array(NULL, 0);
    free(s->bytes);
    return out;
}

/*
 * fishnet_image_encode_png : (width height : UInt32) → (pixels : @& ByteArray) → ByteArray
 * fishnet_image_encode_jpeg : (width height quality : UInt32) → (pixels : @& ByteArray) → ByteArray
 *
 * `pixels` must hold width * height * 3 bytes, laid out as the decoder returns them; the Lean side
 * guarantees it, and that width and height are positive and fit a C int. JPEG quality is 1 to 100.
 * An empty result means the encoder failed.
 */
LEAN_EXPORT lean_obj_res fishnet_image_encode_png(uint32_t width, uint32_t height, b_lean_obj_arg pixels) {
    sink s = {0};
    int written = stbi_write_png_to_func(sink_write, &s, (int)width, (int)height, 3, lean_sarray_cptr(pixels), (int)width * 3);
    return sink_result(&s, written);
}

LEAN_EXPORT lean_obj_res fishnet_image_encode_jpeg(uint32_t width, uint32_t height, uint32_t quality, b_lean_obj_arg pixels) {
    sink s = {0};
    int written = stbi_write_jpg_to_func(sink_write, &s, (int)width, (int)height, 3, lean_sarray_cptr(pixels), (int)quality);
    return sink_result(&s, written);
}
