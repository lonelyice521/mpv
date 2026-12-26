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

#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>

#include "video/out/gpu/context.h"
#include "osdep/mac/swift.h"

#include "common.h"
#include "context.h"
#include "utils.h"

struct priv {
    struct mpvk_ctx vk;
    MacCommon *vo_mac;
    // Host-owned CAMetalLayer passed via `wid` (embedded macOS app mode).
    // When set, mpv renders directly into the host's layer instead of creating
    // a standalone MacCommon NSWindow.
    CAMetalLayer *external_layer;
    int last_w;
    int last_h;
};

static void mac_vk_uninit(struct ra_ctx *ctx)
{
    struct priv *p = ctx->priv;

    ra_vk_ctx_uninit(ctx);
    mpvk_uninit(&p->vk);
    if (p->vo_mac)
        [p->vo_mac uninit:ctx->vo];
    p->external_layer = nil;
}

static void mac_vk_swap_buffers(struct ra_ctx *ctx)
{
    struct priv *p = ctx->priv;
    if (p->vo_mac)
        [p->vo_mac swapBuffer];
}

static void mac_vk_get_vsync(struct ra_ctx *ctx, struct vo_vsync_info *info)
{
    struct priv *p = ctx->priv;
    if (p->vo_mac)
        [p->vo_mac fillVsyncWithInfo:info];
}

static int mac_vk_color_depth(struct ra_ctx *ctx)
{
    return 0;
}

static bool mac_vk_check_visible(struct ra_ctx *ctx)
{
    struct priv *p = ctx->priv;
    if (p->external_layer)
        return true;
    return p->vo_mac ? [p->vo_mac isVisible] : false;
}

static CAMetalLayer *resolve_external_metal_layer(int64_t wid)
{
    if (wid == 0 || wid == -1)
        return nil;
    id obj = (__bridge id)(void *)(intptr_t)wid;
    if ([obj isKindOfClass:[CAMetalLayer class]])
        return (CAMetalLayer *)obj;
    if ([obj isKindOfClass:[NSView class]]) {
        CALayer *layer = ((NSView *)obj).layer;
        if ([layer isKindOfClass:[CAMetalLayer class]])
            return (CAMetalLayer *)layer;
    }
    return nil;
}

static bool mac_vk_init(struct ra_ctx *ctx)
{
    struct priv *p = ctx->priv = talloc_zero(ctx, struct priv);
    struct mpvk_ctx *vk = &p->vk;
    int msgl = ctx->opts.probing ? MSGL_V : MSGL_ERR;

    if (!NSApp) {
        MP_ERR(ctx, "Failed to initialize macvk context, no NSApplication initialized.\n");
        goto error;
    }

    if (!mpvk_init(vk, ctx, VK_EXT_METAL_SURFACE_EXTENSION_NAME))
        goto error;

    p->external_layer = resolve_external_metal_layer(ctx->vo->opts->WinID);
    CAMetalLayer *target_layer = p->external_layer;
    if (!target_layer) {
        p->vo_mac = [[MacCommon alloc] init:ctx->vo];
        if (!p->vo_mac)
            goto error;
        target_layer = p->vo_mac.layer;
    }

    VkMetalSurfaceCreateInfoEXT mac_info = {
        .sType = VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT,
        .pNext = NULL,
        .flags = 0,
        .pLayer = target_layer,
    };

    struct ra_ctx_params params = {
        .swap_buffers = mac_vk_swap_buffers,
        .get_vsync = mac_vk_get_vsync,
        .color_depth = mac_vk_color_depth,
        .check_visible = mac_vk_check_visible,
    };

    VkInstance inst = vk->vkinst->instance;
    VkResult res = vkCreateMetalSurfaceEXT(inst, &mac_info, NULL, &vk->surface);
    if (res != VK_SUCCESS) {
        MP_MSG(ctx, msgl, "Failed creating metal surface\n");
        goto error;
    }

    if (!ra_vk_ctx_init(ctx, vk, params, VK_PRESENT_MODE_FIFO_KHR))
        goto error;

    return true;
error:
    if (p->vo_mac)
        [p->vo_mac uninit:ctx->vo];
    return false;
}

static bool resize(struct ra_ctx *ctx)
{
    struct priv *p = ctx->priv;

    if (p->external_layer) {
        CGSize size = p->external_layer.drawableSize;
        if (size.width <= 0 || size.height <= 0)
            size = p->external_layer.frame.size;
        if (size.width <= 0 || size.height <= 0)
            return false;
        p->last_w = (int)size.width;
        p->last_h = (int)size.height;
        return ra_vk_ctx_resize(ctx, p->last_w, p->last_h);
    }

    if (!p->vo_mac.window) {
        return false;
    }
    CGSize size = p->vo_mac.window.framePixel.size;

    return ra_vk_ctx_resize(ctx, (int)size.width, (int)size.height);
}

static bool mac_vk_reconfig(struct ra_ctx *ctx)
{
    struct priv *p = ctx->priv;
    if (p->external_layer)
        return resize(ctx);

    if (![p->vo_mac config:ctx->vo])
        return false;

    [p->vo_mac updateWithAlpha:ctx->opts.want_alpha];

    return true;
}

static int mac_vk_control(struct ra_ctx *ctx, int *events, int request, void *arg)
{
    struct priv *p = ctx->priv;
    if (p->external_layer) {
        if (request == VOCTRL_UPDATE_RENDER_OPTS)
            return VO_TRUE;
        if (request == VOCTRL_CHECK_EVENTS) {
            CGSize size = p->external_layer.drawableSize;
            if (size.width <= 0 || size.height <= 0)
                size = p->external_layer.frame.size;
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
            return VO_TRUE;
        }
        return VO_NOTIMPL;
    }

    int ret = [p->vo_mac control:ctx->vo events:events request:request data:arg];

    if (*events & VO_EVENT_RESIZE) {
        if (!resize(ctx))
            return VO_ERROR;
    }

    return ret;
}

static void mac_vk_update_render_opts(struct ra_ctx *ctx)
{
    struct priv *p = ctx->priv;
    if (p->vo_mac)
        [p->vo_mac updateWithAlpha:ctx->opts.want_alpha];
}

const struct ra_ctx_fns ra_ctx_vulkan_mac = {
    .type               = "vulkan",
    .name               = "macvk",
    .description        = "mac/Vulkan (via Metal)",
    .reconfig           = mac_vk_reconfig,
    .control            = mac_vk_control,
    .update_render_opts = mac_vk_update_render_opts,
    .init               = mac_vk_init,
    .uninit             = mac_vk_uninit,
};
