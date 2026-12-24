#include "texture.h"

#include "../glx/hardext.h"
#include "../glx/streaming.h"
#include "array.h"
#include "blit.h"
#include "decompress.h"
#include "debug.h"
#include "enum_info.h"
#include "fpe.h"
#include "framebuffers.h"
#include "gles.h"
#include "init.h"
#include "loader.h"
#include "matrix.h"
#include "pixel.h"
#include "raster.h"

//#define DEBUG
#ifdef DEBUG
#define DBG(a) a
#else
#define DBG(a)
#endif

typedef void (APIENTRY_GLES *gles_teximage3d_fn)(
    GLenum target, GLint level, GLint internalformat,
    GLsizei width, GLsizei height, GLsizei depth, GLint border,
    GLenum format, GLenum type, const GLvoid *pixels);
typedef void (APIENTRY_GLES *gles_texsubimage3d_fn)(
    GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset,
    GLsizei width, GLsizei height, GLsizei depth,
    GLenum format, GLenum type, const GLvoid *pixels);
typedef void (APIENTRY_GLES *gles_copytexsubimage3d_fn)(
    GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset,
    GLint x, GLint y, GLsizei width, GLsizei height);

static void *resolve_tex3d_proc(const char *core_name, const char *oes_name) {
    const char *name = (hardext.tex3d == 2) ? core_name : oes_name;
    void *fn = proc_address(gles, name);
#if !defined(AMIGAOS4) && !defined(NOEGL) && !defined(__EMSCRIPTEN__)
    if (!fn) {
        LOAD_EGL(eglGetProcAddress);
        if (egl_eglGetProcAddress)
            fn = (void *)egl_eglGetProcAddress(name);
    }
#endif
    return fn;
}

static gles_teximage3d_fn get_gles_teximage3d(void) {
    static gles_teximage3d_fn fn = NULL;
    if (!fn && hardext.tex3d)
        fn = (gles_teximage3d_fn)resolve_tex3d_proc("glTexImage3D", "glTexImage3DOES");
    return fn;
}

static gles_texsubimage3d_fn get_gles_texsubimage3d(void) {
    static gles_texsubimage3d_fn fn = NULL;
    if (!fn && hardext.tex3d)
        fn = (gles_texsubimage3d_fn)resolve_tex3d_proc("glTexSubImage3D", "glTexSubImage3DOES");
    return fn;
}

static gles_copytexsubimage3d_fn get_gles_copytexsubimage3d(void) {
    static gles_copytexsubimage3d_fn fn = NULL;
    if (!fn && hardext.tex3d)
        fn = (gles_copytexsubimage3d_fn)resolve_tex3d_proc("glCopyTexSubImage3D", "glCopyTexSubImage3DOES");
    return fn;
}

static inline int nlevel3d(int size, int level) {
    if (size) {
        size >>= level;
        if (!size) size = 1;
    }
    return size;
}

static inline int maxlevel3d(int w, int h, int d) {
    int mlevel = 0;
    while (w > 1 || h > 1 || d > 1) {
        w >>= 1; h >>= 1; d >>= 1;
        if (!w) w = 1;
        if (!h) h = 1;
        if (!d) d = 1;
        ++mlevel;
    }
    return mlevel;
}

static int tex3d_fpe_format(GLint internalformat) {
    switch (internalformat) {
        case GL_COMPRESSED_ALPHA:
        case GL_ALPHA4:
        case GL_ALPHA8:
        case GL_ALPHA16:
        case GL_ALPHA16F:
        case GL_ALPHA32F:
        case GL_ALPHA:
            return FPE_TEX_ALPHA;
        case 1:
        case GL_COMPRESSED_LUMINANCE:
        case GL_LUMINANCE4:
        case GL_LUMINANCE8:
        case GL_LUMINANCE16:
        case GL_LUMINANCE16F:
        case GL_LUMINANCE32F:
        case GL_LUMINANCE:
            return FPE_TEX_LUM;
        case 2:
        case GL_COMPRESSED_LUMINANCE_ALPHA:
        case GL_LUMINANCE4_ALPHA4:
        case GL_LUMINANCE8_ALPHA8:
        case GL_LUMINANCE16_ALPHA16:
        case GL_LUMINANCE_ALPHA16F:
        case GL_LUMINANCE_ALPHA32F:
        case GL_LUMINANCE_ALPHA:
            return FPE_TEX_LUM_ALPHA;
        case GL_COMPRESSED_INTENSITY:
        case GL_INTENSITY8:
        case GL_INTENSITY16:
        case GL_INTENSITY16F:
        case GL_INTENSITY32F:
        case GL_INTENSITY:
            return FPE_TEX_INTENSITY;
        case 3:
        case GL_RED:
        case GL_R8:
        case GL_R16F:
        case GL_R32F:
        case GL_RG:
        case GL_RG8:
        case GL_RG16F:
        case GL_RG32F:
        case GL_RGB:
        case GL_RGB5:
        case GL_RGB565:
        case GL_RGB8:
        case GL_RGB16:
        case GL_RGB16F:
        case GL_RGB32F:
        case GL_COMPRESSED_RGB_S3TC_DXT1_EXT:
        case GL_COMPRESSED_SRGB_S3TC_DXT1_EXT:
        case GL_COMPRESSED_RGB:
            return FPE_TEX_RGB;
        default:
            return FPE_TEX_RGBA;
    }
}

static GLenum gles_tex3d_internalformat(GLenum format, GLenum *type) {
    if (hardext.tex3d != 2)
        return format; // GL_OES_texture_3D requires internalformat == format
    if (*type == GL_HALF_FLOAT_OES)
        *type = GL_HALF_FLOAT;
    switch (format) {
        case GL_RED:
            if (*type == GL_FLOAT) return GL_R32F;
            if (*type == GL_HALF_FLOAT) return GL_R16F;
            return GL_R8;
        case GL_RG:
            if (*type == GL_FLOAT) return GL_RG32F;
            if (*type == GL_HALF_FLOAT) return GL_RG16F;
            return GL_RG8;
        case GL_RGB:
            if (*type == GL_FLOAT) return GL_RGB32F;
            if (*type == GL_HALF_FLOAT) return GL_RGB16F;
            return GL_RGB;
        case GL_RGBA:
            if (*type == GL_FLOAT) return GL_RGBA32F;
            if (*type == GL_HALF_FLOAT) return GL_RGBA16F;
            return GL_RGBA;
        default:
            return format;
    }
}

static GLvoid *unpack_3d_pixels(const GLvoid *datab, GLsizei width, GLsizei height, GLsizei depth,
                                GLenum format, GLenum type) {
    if (!datab || width <= 0 || height <= 0 || depth <= 0)
        return (GLvoid *)datab;
    if (!((glstate->texture.unpack_row_length && glstate->texture.unpack_row_length != (GLuint)width) ||
          glstate->texture.unpack_skip_pixels ||
          glstate->texture.unpack_skip_rows ||
          (glstate->texture.unpack_image_height && glstate->texture.unpack_image_height != (GLuint)height) ||
          glstate->texture.unpack_skip_images))
        return (GLvoid *)datab;

    GLsizei pixelSize = pixel_sizeof(format, type);
    if (!pixelSize)
        return (GLvoid *)datab;
    GLuint align = glstate->texture.unpack_align ? glstate->texture.unpack_align : 1;
    size_t rowBytes = (size_t)width * pixelSize;
    size_t srcRowStride = widthalign(
        (size_t)(glstate->texture.unpack_row_length ? glstate->texture.unpack_row_length : (GLuint)width) * pixelSize,
        align);
    size_t dstRowStride = widthalign(rowBytes, align);
    size_t srcImgHeight = glstate->texture.unpack_image_height ? glstate->texture.unpack_image_height : (GLuint)height;
    size_t srcSliceStride = srcRowStride * srcImgHeight;

    GLubyte *dst = (GLubyte *)malloc(dstRowStride * (size_t)height * (size_t)depth);
    if (!dst)
        return (GLvoid *)datab;
    const GLubyte *srcBase = (const GLubyte *)datab
        + (size_t)glstate->texture.unpack_skip_images * srcSliceStride
        + (size_t)glstate->texture.unpack_skip_rows * srcRowStride
        + (size_t)glstate->texture.unpack_skip_pixels * pixelSize;

    GLubyte *d = dst;
    for (GLsizei z = 0; z < depth; ++z) {
        const GLubyte *srcSlice = srcBase + (size_t)z * srcSliceStride;
        for (GLsizei y = 0; y < height; ++y) {
            memcpy(d, srcSlice + (size_t)y * srcRowStride, rowBytes);
            d += dstRowStride;
        }
    }
    return (GLvoid *)dst;
}

void APIENTRY_GL4ES gl4es_glTexImage3D(GLenum target, GLint level, GLint internalFormat,
                  GLsizei width, GLsizei height, GLsizei depth, GLint border,
                  GLenum format, GLenum type, const GLvoid *data) {
    gl4es_probe_tex3d();
    if (!hardext.tex3d) {
        // Legacy fallback when the GLES backend has no hardware 3D texture support.
        gl4es_glTexImage2D(GL_TEXTURE_3D, level, internalFormat, width, height,
                     border, format, type, data);
        return;
    }

    DBG(printf("glTexImage3D(target=%s, level=%d, internal=%s, size=%dx%dx%d, format=%s, type=%s, data=%p)\n",
               PrintEnum(target), level, PrintEnum(internalFormat), width, height, depth,
               PrintEnum(format), PrintEnum(type), data);)

    if (target == GL_PROXY_TEXTURE_3D) {
        int max3d = hardext.max3dsize;
        int ok = (level >= 0 && width >= 0 && height >= 0 && depth >= 0 &&
                  (width << level) <= max3d &&
                  (height << level) <= max3d &&
                  (depth << level) <= max3d);
        glstate->proxy_width = ok ? width : 0;
        glstate->proxy_height = ok ? height : 0;
        glstate->proxy_depth = ok ? depth : 0;
        GLenum ifmt = internalFormat;
        glstate->proxy_intformat = ok ? swizzle_internalformat(&ifmt, format, type) : 0;
        noerrorShim();
        return;
    }

    if (target != GL_TEXTURE_3D) {
        errorShim(GL_INVALID_ENUM);
        return;
    }
    if (level < 0 || width < 0 || height < 0 || depth < 0) {
        errorShim(GL_INVALID_VALUE);
        return;
    }

    gles_teximage3d_fn gles_glTexImage3D = get_gles_teximage3d();
    if (!gles_glTexImage3D) {
        gl4es_glTexImage2D(GL_TEXTURE_3D, level, internalFormat, width, height,
                     border, format, type, data);
        return;
    }

    if (glstate->list.pending)
        gl4es_flush();

    realize_bound(glstate->texture.active, target);

    if (data == NULL && (internalFormat == GL_RGB16F || internalFormat == GL_RGBA16F ||
                         internalFormat == GL_R16F || internalFormat == GL_RED || internalFormat == GL_RGB))
        internal2format_type(internalFormat, &format, &type);

#ifdef __BIG_ENDIAN__
    if (type == GL_UNSIGNED_INT_8_8_8_8)
#else
    if (type == GL_UNSIGNED_INT_8_8_8_8_REV)
#endif
        type = GL_UNSIGNED_BYTE;
    if (type == GL_HALF_FLOAT)
        type = GL_HALF_FLOAT_OES;

    GLvoid *datab = (GLvoid *)data;
    if (glstate->vao->unpack)
        datab = (char *)datab + (uintptr_t)glstate->vao->unpack->data;

    GLvoid *pixels = datab;
    border = 0;
    noerrorShim();

    gltexture_t *bound = glstate->texture.bound[glstate->texture.active][ENABLED_TEX3D];
    bound->target = GL_TEXTURE_3D;
    bound->alpha = pixel_hasalpha(format);
    if (glstate->fpe_state)
        bound->fpe_format = tex3d_fpe_format(internalFormat);

    if (globals4es.automipmap) {
        if (level > 0) {
            if (globals4es.automipmap == 1 || globals4es.automipmap == 3 || bound->mipmap_need)
                return;
            else if (globals4es.automipmap == 2)
                bound->mipmap_need = 1;
        }
    }

    if (level == 0 || !bound->valid)
        bound->wanted_internal = internalFormat;
    GLenum ifmt = internalFormat;
    GLenum new_format = swizzle_internalformat(&ifmt, format, type);
    if (level == 0 || !bound->valid) {
        bound->orig_internal = ifmt;
        bound->internalformat = new_format;
    }

    GLsizei total_rows = (width > 0 && height > 0 && depth > 0) ? (height * depth) : 0;
    if (datab && total_rows > 0) {
        pixels = unpack_3d_pixels(datab, width, height, depth, format, type);
        GLvoid *old = pixels;
        pixels = swizzle_texture(width, total_rows, &format, &type, ifmt, new_format, old, bound);
        if (old != pixels && old != datab)
            free(old);
        if (!pixels) {
            errorShim(GL_INVALID_OPERATION);
            return;
        }
    } else {
        swizzle_texture(width > 0 ? width : 1, total_rows > 0 ? total_rows : 1,
                        &format, &type, ifmt, new_format, NULL, bound);
        pixels = NULL;
    }

    // GLES 3.0 / WebGL 2 does not accept float/half-float with unsized LUMINANCE/ALPHA formats.
    if (hardext.tex3d == 2 &&
        (format == GL_LUMINANCE || format == GL_ALPHA || format == GL_LUMINANCE_ALPHA) &&
        (type == GL_FLOAT || type == GL_HALF_FLOAT_OES || type == GL_HALF_FLOAT)) {
        if (pixels && total_rows > 0) {
            GLvoid *conv = pixels;
            if (pixel_convert(pixels, &conv, width, total_rows, format, type, GL_RGBA, type, 0,
                              glstate->texture.unpack_align)) {
                if (conv != pixels && pixels != datab)
                    free(pixels);
                pixels = conv;
            }
        }
        format = GL_RGBA;
        bound->format = GL_RGBA;
    }

    if (level == 0) {
        bound->width = width;
        bound->height = height;
        bound->depth = depth;
        bound->nwidth = width;
        bound->nheight = height;
        bound->ndepth = depth;
        bound->npot = (hardext.tex3d == 2 || hardext.npot >= 3) ? 0
            : (npot(width) != width || npot(height) != height || npot(depth) != depth);
        bound->adjust = 0;
        bound->adjustxy[0] = 1.0f;
        bound->adjustxy[1] = 1.0f;
        bound->compressed = 0;
        bound->valid = 1;
        bound->mipmap_done = 0;
    }

    GLenum gles_type = type;
    GLenum gles_internal = gles_tex3d_internalformat(format, &gles_type);

    errorGL();
    gles_glTexImage3D(GL_TEXTURE_3D, level, gles_internal, width, height, depth,
                      border, format, gles_type, pixels);
    DBG(CheckGLError(1);)

    if (level == 0 && (globals4es.automipmap != 3) &&
        (bound->mipmap_auto || bound->mipmap_need) && !bound->npot && bound->max_level == -1) {
        LOAD_GLES2_OR_OES(glGenerateMipmap);
        if (gles_glGenerateMipmap) {
            gles_glGenerateMipmap(GL_TEXTURE_3D);
            bound->mipmap_done = 1;
        }
    } else if (!bound->mipmap_done) {
        // the program has loaded every level, so realize_textures must not generate them
        if (level == maxlevel3d(bound->width, bound->height, bound->depth))
            bound->mipmap_done = 1;
    }

    if (pixels && pixels != datab)
        free(pixels);

    if (glstate->bound_changed < (int)glstate->texture.active + 1)
        glstate->bound_changed = glstate->texture.active + 1;
    if (glstate->fpe_state && glstate->fpe_bound_changed < (int)glstate->texture.active + 1)
        glstate->fpe_bound_changed = glstate->texture.active + 1;
}

void APIENTRY_GL4ES gl4es_glTexSubImage3D(GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset,
                     GLsizei width, GLsizei height, GLsizei depth, GLenum format,
                     GLenum type, const GLvoid *data) {
    gl4es_probe_tex3d();
    if (!hardext.tex3d) {
        gl4es_glTexSubImage2D(GL_TEXTURE_3D, level, xoffset, yoffset,
                        width, height, format, type, data);
        return;
    }

    DBG(printf("glTexSubImage3D(target=%s, level=%d, off=%d,%d,%d, size=%dx%dx%d, format=%s, type=%s, data=%p)\n",
               PrintEnum(target), level, xoffset, yoffset, zoffset, width, height, depth,
               PrintEnum(format), PrintEnum(type), data);)

    if (target != GL_TEXTURE_3D) {
        errorShim(GL_INVALID_ENUM);
        return;
    }
    if (level < 0 || width < 0 || height < 0 || depth < 0) {
        errorShim(GL_INVALID_VALUE);
        return;
    }
    if (width == 0 || height == 0 || depth == 0) {
        noerrorShim();
        return;
    }

    gles_texsubimage3d_fn gles_glTexSubImage3D = get_gles_texsubimage3d();
    if (!gles_glTexSubImage3D) {
        gl4es_glTexSubImage2D(GL_TEXTURE_3D, level, xoffset, yoffset,
                        width, height, format, type, data);
        return;
    }

    if (glstate->list.pending)
        gl4es_flush();

    realize_bound(glstate->texture.active, target);

#ifdef __BIG_ENDIAN__
    if (type == GL_UNSIGNED_INT_8_8_8_8)
#else
    if (type == GL_UNSIGNED_INT_8_8_8_8_REV)
#endif
        type = GL_UNSIGNED_BYTE;
    if (type == GL_HALF_FLOAT)
        type = GL_HALF_FLOAT_OES;

    GLvoid *datab = (GLvoid *)data;
    if (glstate->vao->unpack)
        datab = (char *)datab + (uintptr_t)glstate->vao->unpack->data;

    noerrorShim();
    gltexture_t *bound = glstate->texture.bound[glstate->texture.active][ENABLED_TEX3D];
    if (globals4es.automipmap) {
        if (level > 0) {
            if (globals4es.automipmap == 1 || globals4es.automipmap == 3 || bound->mipmap_need)
                return;
            else
                bound->mipmap_need = 1;
        }
    } else if (level && bound->mipmap_auto) {
        return;
    }

    GLsizei total_rows = height * depth;
    GLvoid *pixels = unpack_3d_pixels(datab, width, height, depth, format, type);
    GLvoid *old = pixels;
    if (pixels) {
        if (!pixel_convert(old, &pixels, width, total_rows, format, type,
                           bound->inter_format, bound->inter_type, 0, glstate->texture.unpack_align)) {
            printf("LIBGL: Error in pixel_convert while glTexSubImage3D\n");
        } else {
            format = bound->inter_format;
            type = bound->inter_type;
            if (bound->inter_format != bound->format || bound->inter_type != bound->type) {
                GLvoid *pix2 = pixels;
                if (!pixel_convert(pixels, &pix2, width, total_rows, format, type,
                                   bound->format, bound->type, 0, glstate->texture.unpack_align)) {
                    printf("LIBGL: Error in pixel_convert while glTexSubImage3D\n");
                }
                if (pixels != pix2 && pixels != old)
                    free(pixels);
                pixels = pix2;
                format = bound->format;
                type = bound->type;
            }
        }
        if (old != pixels && old != datab)
            free(old);
    }

    GLenum gles_type = type;
    if (hardext.tex3d == 2 && gles_type == GL_HALF_FLOAT_OES)
        gles_type = GL_HALF_FLOAT;

    errorGL();
    gles_glTexSubImage3D(GL_TEXTURE_3D, level, xoffset, yoffset, zoffset,
                         width, height, depth, format, gles_type, pixels);
    DBG(CheckGLError(1);)

    if (level == 0 && (globals4es.automipmap != 3) &&
        (bound->mipmap_auto || bound->mipmap_need) && !bound->npot && bound->max_level == -1) {
        LOAD_GLES2_OR_OES(glGenerateMipmap);
        if (gles_glGenerateMipmap) {
            gles_glGenerateMipmap(GL_TEXTURE_3D);
            bound->mipmap_done = 1;
        }
    }

    if (pixels && pixels != datab)
        free(pixels);
}

void APIENTRY_GL4ES gl4es_glTexStorage3D(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth) {
    gl4es_probe_tex3d();
    DBG(printf("glTexStorage3D(%s, %d, %s, %d, %d, %d)\n", PrintEnum(target), levels, PrintEnum(internalformat), width, height, depth);)
    if (levels <= 0) {
        noerrorShim();
        return;
    }
    gl4es_glTexImage3D(target, 0, internalformat, width, height, depth, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    if (!hardext.tex3d || levels == 1) {
        noerrorShim();
        return;
    }
    gltexture_t *bound = gl4es_getCurrentTexture(target);
    int mlevel = maxlevel3d(width, height, depth);
    if (mlevel > levels - 1) {
        bound->max_level = levels - 1;
        if (globals4es.automipmap != 3)
            bound->mipmap_need = 1;
    }
    for (int i = 1; i < levels; ++i)
        gl4es_glTexImage3D(target, i, internalformat,
                           nlevel3d(width, i), nlevel3d(height, i), nlevel3d(depth, i),
                           0, bound->format, bound->type, NULL);
    noerrorShim();
}

void APIENTRY_GL4ES gl4es_glCopyTexSubImage3D(GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset,
                                GLint x, GLint y, GLsizei width, GLsizei height) {
    gl4es_probe_tex3d();
    if (!hardext.tex3d) {
        gl4es_glCopyTexSubImage2D(GL_TEXTURE_3D, level, xoffset, yoffset, x, y, width, height);
        return;
    }
    if (target != GL_TEXTURE_3D) {
        errorShim(GL_INVALID_ENUM);
        return;
    }
    if (level < 0 || xoffset < 0 || yoffset < 0 || zoffset < 0 || width < 0 || height < 0) {
        errorShim(GL_INVALID_VALUE);
        return;
    }
    FLUSH_BEGINEND;
    if (globals4es.skiptexcopies) {
        noerrorShim();
        return;
    }
    if (width == 0 || height == 0) {
        noerrorShim();
        return;
    }
    gles_copytexsubimage3d_fn gles_glCopyTexSubImage3D = get_gles_copytexsubimage3d();
    if (!gles_glCopyTexSubImage3D) {
        gl4es_glCopyTexSubImage2D(GL_TEXTURE_3D, level, xoffset, yoffset, x, y, width, height);
        return;
    }

    realize_bound(glstate->texture.active, target);
    gltexture_t *bound = glstate->texture.bound[glstate->texture.active][ENABLED_TEX3D];

    readfboBegin();
    LOAD_GLES(glGetError);
    // Drain any stale GLES error before probing the direct GPU copy path? Keep
    // errorGL() semantics unless we take the format-mismatch fallback below.
    gles_glCopyTexSubImage3D(GL_TEXTURE_3D, level, xoffset, yoffset, zoffset, x, y, width, height);
    GLenum err = gles_glGetError();

    // On GLES 3.0 / WebGL 2, copying directly from a mismatched framebuffer
    // format (e.g. an RGB default framebuffer into an RGBA 3D texture, or into
    // a LUMINANCE/ALPHA 3D texture) raises GL_INVALID_OPERATION even though
    // desktop OpenGL permits it. Fall back to ReadPixels + TexSubImage3D when
    // the destination slice and bounds are valid.
    if (err == GL_INVALID_OPERATION && bound && bound->valid &&
        xoffset + width <= nlevel3d(bound->width, level) &&
        yoffset + height <= nlevel3d(bound->height, level) &&
        zoffset < nlevel3d(bound->depth, level)) {
        void *tmp = malloc((size_t)width * (size_t)height * 4);
        if (tmp) {
            glbuffer_t *pack = glstate->vao->pack;
            glbuffer_t *unpack = glstate->vao->unpack;
            GLuint pack_align = glstate->texture.pack_align;
            GLuint pack_row = glstate->texture.pack_row_length;
            GLuint pack_sp = glstate->texture.pack_skip_pixels;
            GLuint pack_sr = glstate->texture.pack_skip_rows;
            GLuint unpack_align = glstate->texture.unpack_align;
            GLuint unpack_row = glstate->texture.unpack_row_length;
            GLuint unpack_ih = glstate->texture.unpack_image_height;
            GLuint unpack_sp = glstate->texture.unpack_skip_pixels;
            GLuint unpack_sr = glstate->texture.unpack_skip_rows;
            GLuint unpack_si = glstate->texture.unpack_skip_images;

            glstate->vao->pack = NULL;
            glstate->vao->unpack = NULL;
            gl4es_glPixelStorei(GL_PACK_ALIGNMENT, 1);
            glstate->texture.pack_row_length = 0;
            glstate->texture.pack_skip_pixels = 0;
            glstate->texture.pack_skip_rows = 0;
            gl4es_glReadPixels(x, y, width, height, GL_RGBA, GL_UNSIGNED_BYTE, tmp);

            gl4es_glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
            glstate->texture.unpack_row_length = 0;
            glstate->texture.unpack_image_height = 0;
            glstate->texture.unpack_skip_pixels = 0;
            glstate->texture.unpack_skip_rows = 0;
            glstate->texture.unpack_skip_images = 0;
            gl4es_glTexSubImage3D(GL_TEXTURE_3D, level, xoffset, yoffset, zoffset,
                                  width, height, 1, GL_RGBA, GL_UNSIGNED_BYTE, tmp);

            gl4es_glPixelStorei(GL_PACK_ALIGNMENT, pack_align);
            glstate->texture.pack_row_length = pack_row;
            glstate->texture.pack_skip_pixels = pack_sp;
            glstate->texture.pack_skip_rows = pack_sr;
            gl4es_glPixelStorei(GL_UNPACK_ALIGNMENT, unpack_align);
            glstate->texture.unpack_row_length = unpack_row;
            glstate->texture.unpack_image_height = unpack_ih;
            glstate->texture.unpack_skip_pixels = unpack_sp;
            glstate->texture.unpack_skip_rows = unpack_sr;
            glstate->texture.unpack_skip_images = unpack_si;
            glstate->vao->pack = pack;
            glstate->vao->unpack = unpack;
            free(tmp);
            err = GL_NO_ERROR;
        }
    } else if (err == GL_NO_ERROR && bound && level == 0 && (globals4es.automipmap != 3) &&
               (bound->mipmap_auto || bound->mipmap_need) && !bound->npot && bound->max_level == -1) {
        LOAD_GLES2_OR_OES(glGenerateMipmap);
        if (gles_glGenerateMipmap) {
            gles_glGenerateMipmap(GL_TEXTURE_3D);
            bound->mipmap_done = 1;
        }
    }

    readfboEnd();
    if (err != GL_NO_ERROR)
        errorShim(err);
    else
        noerrorShim();
    DBG(CheckGLError(1);)
}


//Direct wrapper
AliasExport(void,glTexImage3D,,(GLenum target, GLint level, GLint internalFormat, GLsizei width, GLsizei height, GLsizei depth, GLint border, GLenum format, GLenum type, const GLvoid *data));
AliasExport(void,glTexImage3D,EXT,(GLenum target, GLint level, GLint internalFormat, GLsizei width, GLsizei height, GLsizei depth, GLint border, GLenum format, GLenum type, const GLvoid *data));
AliasExport(void,glTexSubImage3D,,(GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset,  GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, const GLvoid *data));
AliasExport(void,glCopyTexSubImage3D,,(GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLint x, GLint y, GLsizei width, GLsizei height));

//EXT mapper
AliasExport(void,glTexSubImage3D,EXT,(GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset,  GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, const GLvoid *data));
AliasExport(void,glCopyTexSubImage3D,EXT,(GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLint x, GLint y, GLsizei width, GLsizei height));

//ARB mapper
AliasExport(void,glTexSubImage3D,ARB,(GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset,  GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, const GLvoid *data));
AliasExport(void,glCopyTexSubImage3D,ARB,(GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLint x, GLint y, GLsizei width, GLsizei height));

// TexStorage
AliasExport(void,glTexStorage3D,,(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth));
