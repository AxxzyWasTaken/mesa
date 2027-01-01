/* SPDX-License-Identifier: MIT */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>

#include "vk_alloc.h"
#include "vk_descriptors.h"
#include "vk_device.h"

static size_t last_alloc_size;

static VKAPI_ATTR void *VKAPI_CALL
record_alloc_size(void *data, size_t size, size_t alignment,
                  VkSystemAllocationScope scope)
{
   const VkAllocationCallbacks *alloc = vk_default_allocator();
   last_alloc_size = size;
   return alloc->pfnAllocation(alloc->pUserData, size, alignment, scope);
}

static size_t
check_bindings(struct vk_device *device, const unsigned order[4])
{
   const VkDescriptorSetLayoutBinding ascending[] = {
      { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
      { .binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
        .descriptorCount = 2, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
      { .binding = 7, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 3, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
      { .binding = 99, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
   };
   const VkDescriptorBindingFlags expected_flags[] = {
      0, VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
      VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT, 0,
   };
   const VkDescriptorType mutable_types[] = {
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   };
   VkDescriptorSetLayoutBinding bindings[4];
   VkDescriptorBindingFlags flags[4];
   VkMutableDescriptorTypeListEXT lists[4] = {0};

   for (unsigned i = 0; i < 4; i++) {
      bindings[i] = ascending[order[i]];
      flags[i] = expected_flags[order[i]];
      if (order[i] == 1) {
         lists[i].descriptorTypeCount = 2;
         lists[i].pDescriptorTypes = mutable_types;
      }
   }

   const VkMutableDescriptorTypeCreateInfoEXT mutable_info = {
      .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
      .mutableDescriptorTypeListCount = 4,
      .pMutableDescriptorTypeLists = lists,
   };
   const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .pNext = &mutable_info,
      .bindingCount = 4,
      .pBindingFlags = flags,
   };
   const VkDescriptorSetLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &flags_info,
      .bindingCount = 4,
      .pBindings = bindings,
   };
   struct vk_sorted_bindings *sorted = NULL;
   assert(vk_create_sorted_bindings(device, &info, NULL, &sorted) == VK_SUCCESS);
   assert(sorted && sorted->count == 4);
   for (unsigned i = 0; i < 4; i++) {
      assert(sorted->bindings[i].binding == ascending[i].binding);
      assert(sorted->bindings[i].descriptorType == ascending[i].descriptorType);
      assert(sorted->bindings[i].descriptorCount == ascending[i].descriptorCount);
      assert(sorted->bindings[i].stageFlags == ascending[i].stageFlags);
      assert(sorted->bindings[i].pImmutableSamplers == ascending[i].pImmutableSamplers);
      assert(sorted->flags[i] == expected_flags[i]);
      assert(sorted->mutable_type_lists[i].descriptorTypeCount == (i == 1 ? 2 : 0));
      assert(sorted->mutable_type_lists[i].pDescriptorTypes == (i == 1 ? mutable_types : NULL));
   }
   size_t size = last_alloc_size;
   vk_destroy_sorted_bindings(device, NULL, sorted);
   return size;
}

int
main(void)
{
   struct vk_device device = {0};
   device.alloc = *vk_default_allocator();
   device.alloc.pfnAllocation = record_alloc_size;
   vk_object_base_init(&device, &device.base, VK_OBJECT_TYPE_DEVICE);

   size_t ascending = check_bindings(&device, (const unsigned[]){0, 1, 2, 3});
   size_t descending = check_bindings(&device, (const unsigned[]){3, 2, 1, 0});
   size_t mixed = check_bindings(&device, (const unsigned[]){2, 0, 3, 1});
   assert(ascending < descending && descending == mixed);

   /* Preserve the positional flags and mutable lists for every permutation. */
   for (unsigned a = 0; a < 4; a++)
      for (unsigned b = 0; b < 4; b++)
         for (unsigned c = 0; c < 4; c++)
            for (unsigned d = 0; d < 4; d++) {
               if (a == b || a == c || a == d || b == c || b == d || c == d)
                  continue;
               size_t size = check_bindings(&device, (const unsigned[]){a, b, c, d});
               assert(size == ((a == 0 && b == 1 && c == 2 && d == 3) ?
                               ascending : descending));
            }

   /* Empty layouts must not need a binding array. */
   VkDescriptorSetLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
   };
   struct vk_sorted_bindings *sorted;
   assert(vk_create_sorted_bindings(&device, &info, NULL, &sorted) == VK_SUCCESS);
   assert(sorted && sorted->count == 0);
   vk_destroy_sorted_bindings(&device, NULL, sorted);
   vk_object_base_finish(&device.base);
   puts("descriptor binding order: PASS");
   return 0;
}
