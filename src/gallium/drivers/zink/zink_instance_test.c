/* SPDX-License-Identifier: MIT
 * Create an instance through a fake loader that lists the device select layer
 * but, as when its library is for another architecture, cannot load it.
 */
#include "zink_instance.h"
#include "zink_screen.h"

uint32_t zink_debug;

static bool list_layer, layer_disabled;
static unsigned creates;
static bool got_setting;
static uint32_t setting_value;

static VKAPI_ATTR VkResult VKAPI_CALL
enumerate_extensions(const char *layer, uint32_t *count, VkExtensionProperties *props)
{
   /* Without a layer name, the loader reports the extensions of the implicit
    * layers that are not disabled, e.g. by NODEVICE_SELECT=1.
    */
   bool list = list_layer && !layer_disabled;
   if (props && list)
      strcpy(props[0].extensionName, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
   *count = list;
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
enumerate_layers(uint32_t *count, VkLayerProperties *props)
{
   if (props && list_layer)
      strcpy(props[0].layerName, "VK_LAYER_MESA_device_select");
   *count = list_layer;
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
create_instance(const VkInstanceCreateInfo *info, const VkAllocationCallbacks *allocator,
                VkInstance *instance)
{
   creates++;
   if (info->enabledLayerCount)
      return VK_ERROR_LAYER_NOT_PRESENT;

   assert(info->enabledExtensionCount == (list_layer && !layer_disabled));
   if (info->enabledExtensionCount)
      assert(!strcmp(info->ppEnabledExtensionNames[0], VK_EXT_LAYER_SETTINGS_EXTENSION_NAME));

   vk_foreach_struct_const(sType, s, info->pNext) {
      if (sType != VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT)
         continue;
      const VkLayerSettingsCreateInfoEXT *settings = s;
      assert(settings->settingCount == 1);
      assert(!strcmp(settings->pSettings[0].pLayerName, "MESA_device_select"));
      assert(!strcmp(settings->pSettings[0].pSettingName, "no_device_select"));
      got_setting = true;
      setting_value = *(const uint32_t *)settings->pSettings[0].pValues;
   }
   *instance = (VkInstance)(uintptr_t)1;
   return VK_SUCCESS;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
get_proc_addr(VkInstance instance, const char *name)
{
   if (!strcmp(name, "vkEnumerateInstanceExtensionProperties"))
      return (PFN_vkVoidFunction)enumerate_extensions;
   if (!strcmp(name, "vkEnumerateInstanceLayerProperties"))
      return (PFN_vkVoidFunction)enumerate_layers;
   if (!strcmp(name, "vkCreateInstance"))
      return (PFN_vkVoidFunction)create_instance;
   return NULL;
}

static void
check(bool layer, bool disabled, bool no_device_select)
{
   struct zink_screen *screen = calloc(1, sizeof(*screen));
   struct zink_instance_info info = {
      .loader_version = VK_API_VERSION_1_3,
      .no_device_select = no_device_select,
   };

   assert(screen);
   screen->vk_GetInstanceProcAddr = get_proc_addr;
   list_layer = layer;
   layer_disabled = disabled;
   creates = 0;
   got_setting = false;

   assert(zink_create_instance(screen, &info));
   assert(creates == 1);
   assert(got_setting == (layer && !disabled));
   if (got_setting)
      assert(setting_value == no_device_select);
   free(screen);
}

int
main(void)
{
   check(false, false, false);
   check(true, false, false);
   check(true, false, true);
   check(true, true, true);
   return 0;
}
