/*
 * Copyright © 2017 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#ifndef VK_SHADER_MODULE_H
#define VK_SHADER_MODULE_H

#include <vulkan/vulkan_core.h>

#include "util/mesa-blake3.h"
#include "compiler/shader_enums.h"
#include "vk_object.h"

#ifdef __cplusplus
extern "C" {
#endif

struct nir_shader;
struct nir_shader_compiler_options;
struct spirv_to_nir_options;

struct vk_shader_module {
   struct vk_object_base base;
   struct nir_shader *nir;
   blake3_hash hash;
   uint32_t size;
   char data[0];
};

extern const uint8_t vk_shaderModuleIdentifierAlgorithmUUID[VK_UUID_SIZE];

/* Shader module hashes/identifiers carry the 224-bit BLAKE3 prefix in bytes
 * 0..27 and little-endian SPIR-V pipeline-hash hints in bytes 28..31 so
 * VK_EXT_shader_module_identifier lookups recover the exact same state hash
 * hints as VkShaderModule and inline VkShaderModuleCreateInfo pipelines.
 */
#define VK_SHADER_MODULE_HASH_HINTS_OFFSET 28

static inline void
vk_shader_module_hash_encode_hints(blake3_hash hash, uint32_t hints)
{
   hash[VK_SHADER_MODULE_HASH_HINTS_OFFSET + 0] = (uint8_t)(hints & 0xffu);
   hash[VK_SHADER_MODULE_HASH_HINTS_OFFSET + 1] = (uint8_t)((hints >> 8) & 0xffu);
   hash[VK_SHADER_MODULE_HASH_HINTS_OFFSET + 2] = (uint8_t)((hints >> 16) & 0xffu);
   hash[VK_SHADER_MODULE_HASH_HINTS_OFFSET + 3] = (uint8_t)((hints >> 24) & 0xffu);
}

static inline uint32_t
vk_shader_module_hash_decode_hints(const uint8_t *identifier, uint32_t size)
{
   if (identifier == NULL || size != sizeof(blake3_hash))
      return 0;

   return ((uint32_t)identifier[VK_SHADER_MODULE_HASH_HINTS_OFFSET + 0]) |
          ((uint32_t)identifier[VK_SHADER_MODULE_HASH_HINTS_OFFSET + 1] << 8) |
          ((uint32_t)identifier[VK_SHADER_MODULE_HASH_HINTS_OFFSET + 2] << 16) |
          ((uint32_t)identifier[VK_SHADER_MODULE_HASH_HINTS_OFFSET + 3] << 24);
}

VK_DEFINE_NONDISP_HANDLE_CASTS(vk_shader_module, base, VkShaderModule,
                               VK_OBJECT_TYPE_SHADER_MODULE)

void vk_shader_module_init(struct vk_device *device,
                           struct vk_shader_module *module,
                           const VkShaderModuleCreateInfo *create_info);

uint32_t vk_spirv_type_hints(const uint32_t *code, size_t size);
uint32_t vk_spirv_fs_hash_hints(const uint32_t *code, size_t size);
uint32_t vk_spirv_module_hash_hints(const uint32_t *code, size_t size);

void vk_shader_module_hash(const VkShaderModuleCreateInfo *create_info,
                           blake3_hash hash);

uint32_t vk_shader_module_spirv_version(const struct vk_shader_module *mod);

/* this should only be used for stack-allocated, temporary objects */
#define vk_shader_module_handle_from_nir(_nir) \
   ((VkShaderModule)(uintptr_t)&(struct vk_shader_module) { \
      .base.type = VK_OBJECT_TYPE_SHADER_MODULE, \
      .nir = _nir, \
   })
#define vk_shader_module_from_nir(_nir) \
   (struct vk_shader_module) { \
      .base.type = VK_OBJECT_TYPE_SHADER_MODULE, \
      .nir = _nir, \
   }

#ifdef __cplusplus
}
#endif

#endif /* VK_SHADER_MODULE_H */
