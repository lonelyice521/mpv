/*
 * This file is part of mpv.
 *
 * mpv is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * mpv is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with mpv.  If not, see <http://www.gnu.org/licenses/>.
 */

// Apple TV / iOS rendering context: Vulkan via MoltenVK into an external
// CAMetalLayer handed in through `wid`.
//
// Unlike context_mac.m (macOS, NSApplication + MacCommon-owned layer), this
// context is host-driven: the embedding application creates the CAMetalLayer,
// passes its pointer as `wid`, and owns its lifetime. mpv only renders into
// it and presents via MoltenVK's VK_EXT_metal_surface.
//
// Resizing is driven by the host updating the layer: the VO thread polls the
// layer's drawableSize on VOCTRL_CHECK_EVENTS and, when it differs from the
// current vo->dwidth/dheight, resizes the swapchain and flags VO_EVENT_RESIZE
// so vo_gpu_next recomputes the video placement (resize(vo)). The app may
// also ask for a reconfig through VOCTRL_EXTERNAL_RESIZE, which reads the
// layer's current drawable size in apple_tv_reconfig.
//
// HDR10 passthrough: for HDR10 (PQ) sources on a system that supports the
// layer's dynamic-range controls (tvOS 26+), preferred_csp() reports the
// attached display as HDR10 (BT.2020 + PQ, 1000 nit peak) when the MoltenVK
// swapchain advertises an ST2084 surface format. vo_gpu_next then sees a
// known display colour space and (with --target-colorspace-hint=auto) hints
// HDR10 to the swapchain: libplacebo's pick_surf_format() prefers the ST2084
// surface configuration over sRGB, so the output stays HDR (the TV does its
// own tone mapping) instead of being tone-mapped down to SDR. SDR sources
// keep returning an unknown colour space (the previous SDR path), and when
// ST2084 is unavailable (or tvOS < 26) the unknown colour space is returned
// as well so mpv falls back to the SDR target-peak tuning on its own.

#import <QuartzCore/QuartzCore.h>

#define VK_USE_PLATFORM_METAL_EXT 1

#include "config.h"

#include <stdint.h>
#include <stdlib.h>
#include <vulkan/vulkan.h>

#include "video/out/gpu/context.h"
#include "video/mp_image.h"

#include "common.h"
#include "context.h"
#include "utils.h"

struct priv {
    struct mpvk_ctx vk;
    CAMetalLayer *layer;
    // Last drawable size we handed to the swapchain (guards against
    // re-resizing every frame if the swapchain reports a clamped size).
    int last_w;
    int last_h;
    // -1 = not probed yet, 0 = no HDR10 surface format, 1 = ST2084 available.
    int hdr10_supported;
};

static void apple_tv_uninit(struct ra_ctx *ctx)
{
    struct priv *p = ctx->priv;

    ra_vk_ctx_uninit(ctx);
    mpvk_uninit(&p->vk);
}

static void apple_tv_swap_buffers(struct ra_ctx *ctx)
{
    // MoltenVK presents the drawable on vkQueuePresentKHR internally;
    // there is no separate platform swap call.
}

static void apple_tv_get_vsync(struct ra_ctx *ctx, struct vo_vsync_info *info)
{
    info->vsync_duration = -1;
    info->skipped_vsyncs = -1;
}

static int apple_tv_color_depth(struct ra_ctx *ctx)
{
    return 0;
}

static bool apple_tv_check_visible(struct ra_ctx *ctx)
{
    // Resizing is detected in apple_tv_control() on VOCTRL_CHECK_EVENTS.
    // Resizing the swapchain from here (inside start_frame) would leave
    // vo_gpu_next's placement at the old window size, because the VO only
    // recomputes its source/destination rectangles (resize(vo)) when the
    // ra_ctx control reports VO_EVENT_RESIZE.
    return true;
}

// Does the MoltenVK swapchain offer an HDR10 (ST2084) surface colour space?
// This is the same format list libplacebo scores in pick_surf_format(), so if
// ST2084 is missing an HDR colour-space hint could not select an HDR
// swapchain, and reporting an HDR display would make mpv tone-map to HDR
// target while still presenting through an SDR swapchain.
static bool apple_tv_probe_hdr10(struct priv *p)
{
    if (p->hdr10_supported >= 0)
        return p->hdr10_supported;
    p->hdr10_supported = 0;

    pl_vulkan vk = p->vk.vulkan;
    if (!vk || !vk->get_proc_addr || !p->vk.surface)
        return false;

    PFN_vkGetPhysicalDeviceSurfaceFormatsKHR get_formats =
        (PFN_vkGetPhysicalDeviceSurfaceFormatsKHR)vk->get_proc_addr(
            vk->instance, "vkGetPhysicalDeviceSurfaceFormatsKHR");
    if (!get_formats)
        return false;

    uint32_t count = 0;
    if (get_formats(vk->phys_device, p->vk.surface, &count, NULL) != VK_SUCCESS ||
        count == 0)
        return false;
    VkSurfaceFormatKHR *formats = talloc_array(p, VkSurfaceFormatKHR, count);
    if (get_formats(vk->phys_device, p->vk.surface, &count, formats) != VK_SUCCESS) {
        talloc_free(formats);
        return false;
    }
    for (uint32_t i = 0; i < count; i++) {
        if (formats[i].colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT) {
            p->hdr10_supported = 1;
            break;
        }
    }
    talloc_free(formats);
    return p->hdr10_supported;
}

// Preferred device colour space reported to vo_gpu_next (ra_swapchain_fns
// .target_csp). Returning HDR10 makes `target_unknown` false, which with
// --target-colorspace-hint=auto enables the colour-space hint: libplacebo
// picks the HDR10 surface configuration and the renderer targets the HDR
// display peak (1000 nits) instead of SDR, and mpv skips tone mapping to SDR
// for HDR10 sources. Also depends on the layer's dynamic-range control
// (preferredDynamicRange = .high in MPVCoreMetalView, tvOS 26+), without
// which the system has no way to request HDR output.
static pl_color_space_t apple_tv_preferred_csp(struct ra_ctx *ctx)
{
    struct priv *p = ctx->priv;
    if (!p->layer || !apple_tv_probe_hdr10(p))
        return (pl_color_space_t){0};

    // Runtime fallback: the host sets MPV_APPLE_TV_HDR_FALLBACK after a swapchain
    // failure, so the display is reported as unknown again (plain SDR path).
    if (getenv("MPV_APPLE_TV_HDR_FALLBACK"))
        return (pl_color_space_t){0};

    /* tvOS 26+: the host can request HDR via the layer's dynamic range. */
    if (@available(tvOS 26.0, *)) {
        // supported
    } else {
        return (pl_color_space_t){0};
    }

    // Only HDR sources get the HDR display report. SDR sources keep the
    // previous SDR path (unknown display colour space, target-peak tuning).
    struct mp_image_params params = vo_get_current_params(ctx->vo);
    if (!pl_color_transfer_is_hdr(params.color.transfer))
        return (pl_color_space_t){0};

    // Generic HDR10 display: BT.2020 primaries, PQ transfer, 1000 nits peak.
    return (pl_color_space_t){
        .primaries = PL_COLOR_PRIM_BT_2020,
        .transfer  = PL_COLOR_TRC_PQ,
        .hdr = {
            .prim = {
                .red   = {0.708,  0.292},
                .green = {0.170,  0.797},
                .blue  = {0.131,  0.046},
                .white = {0.3127, 0.3290},
            },
            .min_luma = 0.005f,
            .max_luma = 1000.0f,
            .max_cll  = 1000.0f,
            .max_fall = 0.0f,
        },
    };
}

static bool apple_tv_init(struct ra_ctx *ctx)
{
    struct priv *p = ctx->priv = talloc_zero(ctx, struct priv);
    struct mpvk_ctx *vk = &p->vk;
    int msgl = ctx->opts.probing ? MSGL_V : MSGL_ERR;
    p->hdr10_supported = -1;

    int64_t wid = ctx->vo->opts->WinID;
    if (wid == 0) {
        MP_ERR(ctx, "Failed to initialize apple-tv context: no CAMetalLayer "
                    "passed via wid.\n");
        goto error;
    }
    p->layer = (CAMetalLayer *)(intptr_t)wid;

    if (!mpvk_init(vk, ctx, VK_EXT_METAL_SURFACE_EXTENSION_NAME))
        goto error;

    VkMetalSurfaceCreateInfoEXT layer_info = {
        .sType = VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT,
        .pNext = NULL,
        .flags = 0,
        .pLayer = p->layer,
    };

    struct ra_ctx_params params = {
        .swap_buffers = apple_tv_swap_buffers,
        .get_vsync = apple_tv_get_vsync,
        .color_depth = apple_tv_color_depth,
        .check_visible = apple_tv_check_visible,
        .preferred_csp = apple_tv_preferred_csp,
    };

    VkInstance inst = vk->vkinst->instance;
    mp_assert(vk->vkinst->get_proc_addr);
    PFN_vkCreateMetalSurfaceEXT pCreateMetalSurfaceEXT = (PFN_vkCreateMetalSurfaceEXT)
        vk->vkinst->get_proc_addr(inst, "vkCreateMetalSurfaceEXT");
    if (!pCreateMetalSurfaceEXT) {
        MP_MSG(ctx, msgl, "Failed to load vkCreateMetalSurfaceEXT\n");
        goto error;
    }

    VkResult res = pCreateMetalSurfaceEXT(inst, &layer_info, NULL, &vk->surface);
    if (res != VK_SUCCESS) {
        MP_MSG(ctx, msgl, "Failed creating Metal surface (result=%d)\n", res);
        goto error;
    }

    if (!ra_vk_ctx_init(ctx, vk, params, VK_PRESENT_MODE_FIFO_KHR))
        goto error;

    return true;
error:
    return false;
}

static bool apple_tv_reconfig(struct ra_ctx *ctx)
{
    struct priv *p = ctx->priv;
    if (!p->layer)
        return false;

    // drawableSize is set by the host (bounds * contentScaleFactor). Fall
    // back to the frame size if the host has not configured it yet.
    CGSize size = p->layer.drawableSize;
    if (size.width <= 0 || size.height <= 0) {
        size = p->layer.frame.size;
    }
    if (size.width <= 0 || size.height <= 0) {
        return false;
    }

    return ra_vk_ctx_resize(ctx, (int)size.width, (int)size.height);
}

static int apple_tv_control(struct ra_ctx *ctx, int *events, int request, void *arg)
{
    if (request == VOCTRL_UPDATE_RENDER_OPTS) {
        // Nothing host-side to update; the layer is owned by the app.
        return VO_TRUE;
    }
    if (request == VOCTRL_CHECK_EVENTS) {
        // The host (UIKit/tvOS) owns the CAMetalLayer and can resize its
        // drawable at any time (first layout after init, rotation, host
        // relayout). Detect that here, resize the Vulkan swapchain and flag
        // VO_EVENT_RESIZE. vo_gpu_next's control handler then calls
        // resize(vo): it recomputes the source/destination rectangles from
        // the new vo->dwidth/dheight and forwards them to libplacebo
        // (mppl_video_resize), so the picture fills the new drawable.
        // Resizing only the swapchain (ra_vk_ctx_resize) is not enough: the
        // placement stays at the old layout (e.g. 1280x720 inside a
        // 1920x1080 drawable -> black bars / small centred picture).
        struct priv *p = ctx->priv;
        if (p->layer) {
            CGSize size = p->layer.drawableSize;
            if (size.width <= 0 || size.height <= 0)
                size = p->layer.frame.size;
            int w = (int)size.width, h = (int)size.height;
            if (w > 0 && h > 0 &&
                (w != ctx->vo->dwidth || h != ctx->vo->dheight) &&
                (w != p->last_w || h != p->last_h)) {
                p->last_w = w;
                p->last_h = h;
                if (ra_vk_ctx_resize(ctx, w, h)) {
                    if (events)
                        *events |= VO_EVENT_RESIZE | VO_EVENT_EXPOSE;
                    ctx->vo->want_redraw = true;
                    return VO_TRUE;
                }
            }
        }
        return VO_TRUE;
    }
    return VO_NOTIMPL;
}

static void apple_tv_update_render_opts(struct ra_ctx *ctx)
{
}

const struct ra_ctx_fns ra_ctx_vulkan_apple_tv = {
    .type               = "vulkan",
    .name               = "apple-tv",
    .description        = "Apple TV/iOS/Vulkan (via Metal)",
    .reconfig           = apple_tv_reconfig,
    .control            = apple_tv_control,
    .update_render_opts = apple_tv_update_render_opts,
    .init               = apple_tv_init,
    .uninit             = apple_tv_uninit,
};
