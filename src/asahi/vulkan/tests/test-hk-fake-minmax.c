/* SPDX-License-Identifier: MIT */
#undef NDEBUG
#include <assert.h>
#include <string.h>

#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "vk_alloc.h"

/* Capture the descriptor produced by hk_CreateSampler without a GPU heap. */
static struct hk_native_sampler_descriptor packed;
static struct hk_rc_sampler entry;

__typeof__(hk_sampler_heap_add) __wrap_hk_sampler_heap_add;
VkResult
__wrap_hk_sampler_heap_add(struct hk_device *dev,
                           const struct hk_native_sampler_descriptor *desc,
                           struct hk_rc_sampler **out)
{
   packed = *desc;
   *out = &entry;
   return VK_SUCCESS;
}

__typeof__(hk_sampler_heap_remove) __wrap_hk_sampler_heap_remove;
void
__wrap_hk_sampler_heap_remove(struct hk_device *dev, struct hk_rc_sampler *rc)
{
   assert(rc == &entry);
}

static void
check_linear(struct hk_device *dev, enum agx_chip chip, bool fake,
             VkSamplerReductionMode mode)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   pdev->dev.chip = dev->dev.chip = chip;
   hk_physical_device_instance(pdev)->drirc.misc.fake_minmax = fake;
   const VkSamplerReductionModeCreateInfo reduction = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO,
      .reductionMode = mode,
   };
   const VkSamplerCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = &reduction,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
   };
   VkSampler sampler;
   VkResult result =
      hk_CreateSampler(hk_device_to_handle(dev), &info, NULL, &sampler);
   if (chip == AGX_CHIP_G16G && !fake) {
      assert(result == VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   assert(result == VK_SUCCESS);
   const struct hk_native_sampler_state expected = {
      .maximum_anisotropy = 1,
      .magnify = AGX_FILTER_LINEAR,
      .minify = AGX_FILTER_LINEAR,
      .wrap_s = AGX_WRAP_REPEAT,
      .wrap_t = AGX_WRAP_REPEAT,
      .wrap_r = AGX_WRAP_REPEAT,
      .reduction_mode =
         chip == AGX_CHIP_G16G ? HK_SAMPLER_REDUCTION_WEIGHTED_AVERAGE
         : mode == VK_SAMPLER_REDUCTION_MODE_MIN ? HK_SAMPLER_REDUCTION_MINIMUM
                                                 : HK_SAMPLER_REDUCTION_MAXIMUM,
   };
   struct hk_native_sampler_descriptor reference;
   assert(hk_pack_native_sampler(chip, &reference, &expected));
   assert(memcmp(&packed, &reference, sizeof(packed)) == 0);
   hk_DestroySampler(hk_device_to_handle(dev), sampler, NULL);
}

int
main(void)
{
   static struct hk_instance instance;
   static struct hk_physical_device pdev;
   static struct hk_device dev;
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   pdev.vk.instance = &instance.vk;
   dev.vk.physical = &pdev.vk;
   dev.vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);

   for (unsigned mode = VK_SAMPLER_REDUCTION_MODE_MIN;
        mode <= VK_SAMPLER_REDUCTION_MODE_MAX; ++mode) {
      check_linear(&dev, AGX_CHIP_G16G, false, mode);
      check_linear(&dev, AGX_CHIP_G16G, true, mode);
      check_linear(&dev, AGX_CHIP_G17G, false, mode);
      check_linear(&dev, AGX_CHIP_G17G, true, mode);
   }

   vk_object_base_finish(&dev.vk.base);
   return 0;
}
