/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Internal Mesa wire layout combining DRM_ASAHI_RENDER_G18_RESOURCES with
 * DRM_ASAHI_RENDER_STAGE_PREFIXES for drm/aurora translation.
 */

#pragma once

#include "drm-uapi/asahi_drm.h"

struct agx_drm_cmd_render_g18_staged {
   struct drm_asahi_cmd_render_g18 g18;
   struct drm_asahi_render_stage_prefixes stage_prefixes;
};
