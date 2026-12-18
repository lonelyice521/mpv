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

#import <QuartzCore/QuartzCore.h>

#define VK_USE_PLATFORM_METAL_EXT 1

#include "config.h"

#include <stdint.h>
#include <vulkan/vulkan.h>

#include "video/out/gpu/context.h"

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

static bool apple_tv_init(struct ra_ctx *ctx)
{
    struct priv *p = ctx->priv = talloc_zero(ctx, struct priv);
    struct mpvk_ctx *vk = &p->vk;
    int msgl = ctx->opts.probing ? MSGL_V : MSGL_ERR;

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
