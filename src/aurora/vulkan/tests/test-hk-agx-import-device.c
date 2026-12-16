/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * AGX import on a device (run under the no-op DRM shim, one run per chip):
 * hk_agx_import_deserialize() builds the stages the records describe, an
 * imported shader serializes as its record, also through
 * vkGetShaderBinaryDataEXT and vkCreateShadersEXT, and records the device
 * cannot run are refused, including fetch less robust than the device's.
 */
#include "util/blob.h"
#include "vulkan/runtime/vk_shader.h"

#include "hk_agx3_vdm_decode.h"
#include "hk_agx_import_records.h"
#include "hk_device.h"
#include "hk_shader.h"

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static struct hk_device *dev;

static VkResult
import(const struct buf *rec, uint32_t version, struct vk_shader **out)
{
   *out = NULL;
   return hk_agx_import_deserialize(&dev->vk, rec->b, rec->n, version, NULL, out);
}

static VkResult
import_record(const struct buf *rec, struct vk_shader **out)
{
   return import(rec, hk_shader_binary_version(dev->dev.chip), out);
}

static struct hk_shader *
variant(struct vk_shader *shader)
{
   return &container_of(shader, struct hk_api_shader, vk)->variants[0];
}

/* The shader serializes as its record, byte for byte. */
static bool
round_trips(struct vk_shader *shader, const struct buf *rec)
{
   struct blob b;
   blob_init(&b);
   const bool ok = shader->ops->serialize(&dev->vk, shader, &b) &&
                   b.size == rec->n && !memcmp(b.data, rec->b, rec->n);
   blob_finish(&b);
   return ok;
}

static void
destroy(struct vk_shader *shader)
{
   if (shader)
      shader->ops->destroy(&dev->vk, shader, NULL);
}

static int
check_render(const char *chip)
{
   const struct buf vs_rec = record(SEED_RENDER, chip, HK_AGX_IMPORT_RECORD_VERSION, 0x1);
   const struct buf fs_rec = record(SEED_RENDER, chip, HK_AGX_IMPORT_RECORD_VERSION, 0x10);
   struct vk_shader *vs, *fs;
   CHECK(import_record(&vs_rec, &vs) == VK_SUCCESS);
   CHECK(import_record(&fs_rec, &fs) == VK_SUCCESS);

   /* Vertex: the code as it is, and UVS words from the link. */
   const struct hk_shader *v = variant(vs);
   CHECK(v->info.agx_import && v->agx_import && v->info.stage == MESA_SHADER_VERTEX);
   CHECK(v->code_size == sizeof(vs_code) && !memcmp(v->code_ptr, vs_code, sizeof(vs_code)));
   CHECK(v->b.info.nr_gprs == 8 && v->b.info.push_count == 8 && !v->b.info.has_preamble);
   CHECK(v->b.info.outputs == (VARYING_BIT_POS | VARYING_BIT_VAR(0)));
   CHECK(v->info.uvs.size == 8 && v->info.uvs.user_size == 4 &&
         v->info.uvs.components[VARYING_SLOT_VAR0] == 4 &&
         v->info.uvs.group_offs[UVS_VARYINGS] == 4);
   CHECK(v->info.default_layer_zero && !v->b.info.uses_base_param);
   CHECK(round_trips(vs, &vs_rec));

   /* Fragment: 1/W then a perspective vec4, colour partition 0 and the
    * coverage class kept, one target written. */
   const struct hk_shader *f = variant(fs);
   const struct agx_varyings_fs *cf = &f->b.info.varyings.fs;
   CHECK(f->info.stage == MESA_SHADER_FRAGMENT && f->code_size == sizeof(fs_code));
   CHECK(cf->nr_bindings == 2 && cf->nr_cf == 5);
   CHECK(cf->bindings[0].slot == VARYING_SLOT_POS && cf->bindings[0].offset == 3);
   CHECK(cf->bindings[1].slot == VARYING_SLOT_VAR0 && cf->bindings[1].count == 4 &&
         cf->bindings[1].perspective && cf->bindings[1].cf_base == 1);
   CHECK(f->b.info.agx3_colour_link.colour_classes == 1 &&
         f->b.info.writes_sample_mask && !f->b.info.early_fragment_tests);
   CHECK(f->b.info.color_rts_written == 1 && f->info.fs.epilog_key.loc_written == 1);
   CHECK(f->info.reads_images && f->b.info.needs_quad_derivatives);
   CHECK(f->b.info.g17p_sampled_fragment ==
         (agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX3B));
   CHECK(f->b.info.depth_layout == FRAG_DEPTH_LAYOUT_UNCHANGED);
   CHECK(round_trips(fs, &fs_rec));
   destroy(vs);
   destroy(fs);
   return 0;
}

static int
check_inputs(const char *chip)
{
   const struct buf vs_rec = record(SEED_INPUTS, chip, HK_AGX_IMPORT_RECORD_VERSION, 0x1);
   const struct buf fs_rec = record(SEED_INPUTS, chip, HK_AGX_IMPORT_RECORD_VERSION, 0x10);
   struct vk_shader *vs, *fs;
   CHECK(import_record(&vs_rec, &vs) == VK_SUCCESS);
   CHECK(import_record(&fs_rec, &fs) == VK_SUCCESS);

   /* Vertex: a constant program in front of main. */
   const struct hk_shader *v = variant(vs);
   CHECK(v->b.info.has_preamble && v->b.info.preamble_size == 16 &&
         v->b.info.main_offset == 16 && v->b.info.main_size == 48 &&
         v->b.info.nr_preamble_gprs == 4);
   CHECK(round_trips(vs, &vs_rec));

   /* Fragment: writes depth, keeps only the coverage class. */
   const struct hk_shader *f = variant(fs);
   CHECK(f->info.fs.epilog_key.write_z && !f->info.fs.epilog_key.write_s);
   CHECK(f->b.info.depth_layout == FRAG_DEPTH_LAYOUT_ANY);
   CHECK(!f->b.info.agx3_colour_link.colour_classes && f->b.info.writes_sample_mask);
   CHECK(!f->b.info.color_rts_written && !f->info.reads_images);
   destroy(vs);
   destroy(fs);
   return 0;
}

/* Link data: 1/W, then the rasterizer values in extra ({code, spec} pairs),
 * then n perspective user varyings, vec4 but for a last of width last.
 * Returns its size. */
static size_t
user_link(uint8_t *link, uint8_t flags, uint8_t clip, const uint8_t *extra,
          unsigned pairs, unsigned n, unsigned last)
{
   const unsigned point = !!(flags & HK_AGX_IMPORT_LINK_POINT_SIZE);
   const unsigned layer = !!(flags & HK_AGX_IMPORT_LINK_LAYER);
   const unsigned user = 4 * (n - 1) + last;
   unsigned cf = 1 + user;
   for (unsigned i = 0; i < pairs; i++)
      cf += (extra[2 * i + 1] & 3) + 1;
   memcpy(link, (uint8_t[]){HK_AGX_IMPORT_LINK_VERSION, flags,
                            4 + user + point + layer + clip, cf, n, clip,
                            1 + pairs + n, HK_AGX_IMPORT_LINK_W, 0}, 9);
   size_t size = 9;
   for (unsigned i = 0; i < 2 * pairs; i++)
      link[size++] = extra[i];
   for (unsigned i = 0; i < n; i++) {
      link[size++] = HK_AGX_IMPORT_LINK_USER + i;
      link[size++] = i + 1 < n ? 3 : last - 1;
   }
   return size;
}

static int
check_refusals(const char *chip)
{
   const VkResult refused = VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   struct vk_shader *s;

   /* Another binary version, or another chip's record. */
   const struct buf vs_rec = record(SEED_RENDER, chip, HK_AGX_IMPORT_RECORD_VERSION, 0x1);
   CHECK(import(&vs_rec, hk_shader_binary_version(dev->dev.chip) + 1, &s) == refused && !s);
   const char *other = strcmp(chip, "g17p") ? "g17p" : "g17s";
   const struct buf foreign = record(SEED_RENDER, other, HK_AGX_IMPORT_RECORD_VERSION, 0x1);
   CHECK(import_record(&foreign, &s) == refused && !s);

   /* Code that does not match its digest: the first CODE byte, after the
    * 20-byte header and the section's tag and size. */
   struct buf changed = vs_rec;
   changed.b[28] ^= 1;
   CHECK(import_record(&changed, &s) == refused && !s);

   /* More UVS words than the device has: 126 user words (31 vec4 and a
    * vec2, past agx_chip_max_uvs_user_words()), point size, layer and 8 clip
    * distances (past agx_chip_max_uvs_words()), in 127 coefficients. */
   uint8_t link[7 + 2 * 35];
   size_t n = user_link(link, HK_AGX_IMPORT_LINK_POINT_SIZE | HK_AGX_IMPORT_LINK_LAYER,
                        8, NULL, 0, 32, 2);
   const struct buf wide =
      record_with_link(SEED_RENDER, chip, HK_AGX_IMPORT_RECORD_VERSION, 0x1, link, n);
   CHECK(link[2] > agx_chip_max_uvs_words(dev->dev.chip) && link[3] == 127);
   CHECK(import_record(&wide, &s) == refused && !s);

   /* More coefficient registers than a draw has (127), in 128 UVS words that
    * every device has: the same varyings, read after Z, the point
    * coordinate and the primitive ID. */
   static const uint8_t generated[] = {
      HK_AGX_IMPORT_LINK_Z, 0, HK_AGX_IMPORT_LINK_COORD, 1,
      HK_AGX_IMPORT_LINK_PRIMITIVE, 4,
   };
   n = user_link(link, 0, 0, generated, 3, 31, 4);
   const struct buf deep =
      record_with_link(SEED_RENDER, chip, HK_AGX_IMPORT_RECORD_VERSION, 0x1, link, n);
   CHECK(link[2] == 128 && link[3] == 129);
   CHECK(import_record(&deep, &s) == refused && !s);
   return 0;
}

/* Fetch less robust than the device's is refused: SEED_RENDER reads buffer
 * 0 with no bound, SEED_INPUTS bounds its fetch at D3D level. */
static int
check_robustness(const char *chip)
{
   struct vk_shader *s;
   const struct buf unbounded = record(SEED_RENDER, chip, HK_AGX_IMPORT_RECORD_VERSION, 0x1);
   CHECK(import_record(&unbounded, &s) == VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT && !s);
   const struct buf bounded = record(SEED_INPUTS, chip, HK_AGX_IMPORT_RECORD_VERSION, 0x1);
   CHECK(import_record(&bounded, &s) == VK_SUCCESS);
   destroy(s);
   return 0;
}

/* Through the API: an import's shader binary data creates the shader again,
 * which serializes as the same record. */
static int
check_api(VkDevice device, PFN_vkGetDeviceProcAddr gdpa, const char *chip)
{
   PFN_vkGetShaderBinaryDataEXT get_binary =
      (PFN_vkGetShaderBinaryDataEXT)gdpa(device, "vkGetShaderBinaryDataEXT");
   PFN_vkCreateShadersEXT create_shaders =
      (PFN_vkCreateShadersEXT)gdpa(device, "vkCreateShadersEXT");
   PFN_vkDestroyShaderEXT destroy_shader =
      (PFN_vkDestroyShaderEXT)gdpa(device, "vkDestroyShaderEXT");
   CHECK(get_binary && create_shaders && destroy_shader);

   const struct buf rec = record(SEED_RENDER, chip, HK_AGX_IMPORT_RECORD_VERSION, 0x10);
   struct vk_shader *s;
   CHECK(import_record(&rec, &s) == VK_SUCCESS);
   static uint8_t data[sizeof(rec.b) + 256];
   size_t size = sizeof(data);
   const VkResult got = get_binary(device, vk_shader_to_handle(s), &size, data);
   destroy(s);
   CHECK(got == VK_SUCCESS && size > rec.n &&
         !memcmp(data + size - rec.n, rec.b, rec.n));

   const VkShaderCreateInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
      .codeType = VK_SHADER_CODE_TYPE_BINARY_EXT,
      .codeSize = size, .pCode = data, .pName = "main",
   };
   VkShaderEXT handle;
   CHECK(create_shaders(device, 1, &info, NULL, &handle) == VK_SUCCESS);
   struct vk_shader *again = vk_shader_from_handle(handle);
   const bool same = variant(again)->info.agx_import && round_trips(again, &rec);
   destroy_shader(device, handle, NULL);
   CHECK(same);
   return 0;
}

int
main(void)
{
   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(create_instance(&instance_info, NULL, &instance) == VK_SUCCESS);
   PFN_vkEnumeratePhysicalDevices enumerate =
      (PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
   PFN_vkCreateDevice create_device = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
   PFN_vkDestroyDevice destroy_device = (PFN_vkDestroyDevice)gipa(instance, "vkDestroyDevice");
   PFN_vkDestroyInstance destroy_instance =
      (PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(enumerate(instance, &count, &pdev) >= VK_SUCCESS && count == 1);
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1, .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceShaderObjectFeaturesEXT shader_object = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT,
      .shaderObject = VK_TRUE,
   };
   const char *extension = VK_EXT_SHADER_OBJECT_EXTENSION_NAME;
   VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &shader_object,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue,
      .enabledExtensionCount = 1, .ppEnabledExtensionNames = &extension,
   };
   VkDevice device, robust;
   CHECK(create_device(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   /* A second device with robust buffer access. */
   device_info.pEnabledFeatures = &(VkPhysicalDeviceFeatures){.robustBufferAccess = VK_TRUE};
   CHECK(create_device(pdev, &device_info, NULL, &robust) == VK_SUCCESS);
   PFN_vkGetDeviceProcAddr gdpa =
      (PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
   dev = hk_device_from_handle(device);

   static const char *const names[] = {
      [AGX_CHIP_G15S] = "g15s", [AGX_CHIP_G16G] = "g16g",
      [AGX_CHIP_G17P] = "g17p", [AGX_CHIP_G17S] = "g17s",
   };
   const char *chip = dev->dev.chip < ARRAY_SIZE(names) ? names[dev->dev.chip] : NULL;
   CHECK(chip);
   int failed = check_render(chip) || check_inputs(chip) || check_refusals(chip) ||
                check_api(device, gdpa, chip);
   dev = hk_device_from_handle(robust);
   failed = failed || check_robustness(chip);
   destroy_device(robust, NULL);
   destroy_device(device, NULL);
   destroy_instance(instance, NULL);
   if (!failed)
      printf("agx import on %s: render, inputs, refusals, API and robustness pass\n",
             chip);
   return failed;
}
