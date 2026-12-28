/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Vulkan Video HEVC hardware encoding for Borealis, backed by Linux V4L2 M2M
 * encoders (such as Apple AVE).
 */

#include "hk_video.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/layout/layout.h"
#include "aurora/lib/agx_bo.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "hk_query_pool.h"
#include "hk_queue.h"

#include "util/bitscan.h"
#include "util/format/u_format.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_queue.h"
#include "vk_sync.h"
#include "vk_util.h"

#define HK_VIDEO_DEFAULT_BITRATE     10000000u
#define HK_VIDEO_DEFAULT_FPS         60u
#define HK_VIDEO_DEFAULT_GOP         60u
#define HK_VIDEO_DEFAULT_QP          26
#define HK_VIDEO_MAX_DPB_SLOTS       16u

bool
hk_cmd_buffer_is_video(const struct hk_cmd_buffer *cmd)
{
   if (!cmd || !cmd->vk.pool)
      return false;
   const struct hk_cmd_pool *pool =
      hk_cmd_buffer_pool((struct hk_cmd_buffer *)cmd);
   if (!pool->vk.base.device)
      return false;
   const struct hk_device *dev =
      hk_cmd_pool_device((struct hk_cmd_pool *)pool);
   if (!dev->vk.physical)
      return false;
   const struct hk_physical_device *pdev =
      hk_device_physical((struct hk_device *)dev);
   if (pool->vk.queue_family_index >= pdev->queue_family_count)
      return false;
   return (pdev->queue_families[pool->vk.queue_family_index].queue_flags &
           VK_QUEUE_VIDEO_ENCODE_BIT_KHR) != 0;
}

VkResult
hk_video_validate_profile(const struct hk_physical_device *pdev,
                          const VkVideoProfileInfoKHR *profile)
{
   if (!pdev || !pdev->video_encode.supported || !profile)
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

   if (profile->videoCodecOperation != VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR)
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

   const VkVideoEncodeH265ProfileInfoKHR *h265 =
      vk_find_struct_const(profile->pNext, VIDEO_ENCODE_H265_PROFILE_INFO_KHR);
   if (!h265)
      return VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR;

   VkResult res = vk_video_is_profile_supported(profile);
   if (res != VK_SUCCESS)
      return res;

   if (profile->chromaSubsampling != VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR)
      return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;

   const struct hk_video_encode_caps *caps = &pdev->video_encode;
   switch (h265->stdProfileIdc) {
   case STD_VIDEO_H265_PROFILE_IDC_MAIN:
      if (!caps->has_main_profile)
         return VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR;
      if (profile->lumaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR ||
          profile->chromaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR)
         return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;
      return VK_SUCCESS;

   case STD_VIDEO_H265_PROFILE_IDC_MAIN_10:
      if (!caps->has_main10_profile)
         return VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR;
      if (profile->lumaBitDepth != profile->chromaBitDepth)
         return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;
      if (profile->lumaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR &&
          profile->lumaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR)
         return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;
      return VK_SUCCESS;

   default:
      return VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR;
   }
}

static VkVideoEncodeRateControlModeFlagsKHR
hk_video_supported_rc_modes(const struct hk_video_encode_caps *caps)
{
   VkVideoEncodeRateControlModeFlagsKHR modes =
      VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DEFAULT_KHR;
   if (caps->has_cq)
      modes |= VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR;
   if (caps->has_cbr)
      modes |= VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR;
   if (caps->has_vbr)
      modes |= VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR;
   return modes;
}

static uint32_t
hk_video_max_quality_levels(const struct hk_video_encode_caps *caps)
{
   return caps->has_prioritize_speed ? 2u : 1u;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetPhysicalDeviceVideoCapabilitiesKHR(
   VkPhysicalDevice physicalDevice,
   const VkVideoProfileInfoKHR *pVideoProfile,
   VkVideoCapabilitiesKHR *pCapabilities)
{
   VK_FROM_HANDLE(hk_physical_device, pdev, physicalDevice);

   VkResult res = hk_video_validate_profile(pdev, pVideoProfile);
   if (res != VK_SUCCESS)
      return res;

   const struct hk_video_encode_caps *caps = &pdev->video_encode;

   pCapabilities->flags = 0;
   pCapabilities->minBitstreamBufferOffsetAlignment = 64;
   pCapabilities->minBitstreamBufferSizeAlignment = 1;
   pCapabilities->pictureAccessGranularity = (VkExtent2D){
      HK_V4L2_CODED_ALIGN,
      HK_V4L2_CODED_ALIGN,
   };
   pCapabilities->minCodedExtent = (VkExtent2D){
      caps->min_width,
      caps->min_height,
   };
   pCapabilities->maxCodedExtent = (VkExtent2D){
      caps->max_width,
      caps->max_height,
   };
   pCapabilities->maxDpbSlots = HK_VIDEO_MAX_DPB_SLOTS;
   pCapabilities->maxActiveReferencePictures = 1;
   memset(pCapabilities->stdHeaderVersion.extensionName, 0,
          sizeof(pCapabilities->stdHeaderVersion.extensionName));
   snprintf(pCapabilities->stdHeaderVersion.extensionName,
            sizeof(pCapabilities->stdHeaderVersion.extensionName), "%s",
            VK_STD_VULKAN_VIDEO_CODEC_H265_ENCODE_EXTENSION_NAME);
   pCapabilities->stdHeaderVersion.specVersion =
      VK_STD_VULKAN_VIDEO_CODEC_H265_ENCODE_SPEC_VERSION;

   VkVideoEncodeCapabilitiesKHR *enc_caps =
      vk_find_struct(pCapabilities->pNext, VIDEO_ENCODE_CAPABILITIES_KHR);
   if (enc_caps) {
      enc_caps->flags = 0;
      enc_caps->rateControlModes = hk_video_supported_rc_modes(caps);
      enc_caps->maxRateControlLayers = 1;
      enc_caps->maxBitrate = caps->max_bitrate;
      enc_caps->maxQualityLevels = hk_video_max_quality_levels(caps);
      enc_caps->encodeInputPictureGranularity = (VkExtent2D){
         HK_V4L2_CODED_ALIGN,
         HK_V4L2_CODED_ALIGN,
      };
      enc_caps->supportedEncodeFeedbackFlags =
         VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR |
         VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR;
   }

   VkVideoEncodeH265CapabilitiesKHR *h265_caps =
      vk_find_struct(pCapabilities->pNext, VIDEO_ENCODE_H265_CAPABILITIES_KHR);
   if (h265_caps) {
      h265_caps->flags = 0;
      h265_caps->maxLevelIdc = caps->max_level_idc;
      h265_caps->maxSliceSegmentCount = 1;
      h265_caps->maxTiles = (VkExtent2D){ 1, 1 };
      h265_caps->ctbSizes =
         VK_VIDEO_ENCODE_H265_CTB_SIZE_16_BIT_KHR |
         VK_VIDEO_ENCODE_H265_CTB_SIZE_32_BIT_KHR |
         VK_VIDEO_ENCODE_H265_CTB_SIZE_64_BIT_KHR;
      h265_caps->transformBlockSizes =
         VK_VIDEO_ENCODE_H265_TRANSFORM_BLOCK_SIZE_4_BIT_KHR |
         VK_VIDEO_ENCODE_H265_TRANSFORM_BLOCK_SIZE_8_BIT_KHR |
         VK_VIDEO_ENCODE_H265_TRANSFORM_BLOCK_SIZE_16_BIT_KHR |
         VK_VIDEO_ENCODE_H265_TRANSFORM_BLOCK_SIZE_32_BIT_KHR;
      h265_caps->maxPPictureL0ReferenceCount = 1;
      h265_caps->maxBPictureL0ReferenceCount = 0;
      h265_caps->maxL1ReferenceCount = 0;
      h265_caps->maxSubLayerCount = 1;
      h265_caps->expectDyadicTemporalSubLayerPattern = VK_FALSE;
      h265_caps->minQp = caps->min_qp;
      h265_caps->maxQp = caps->max_qp;
      h265_caps->prefersGopRemainingFrames = VK_FALSE;
      h265_caps->requiresGopRemainingFrames = VK_FALSE;
      h265_caps->stdSyntaxFlags = 0;
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetPhysicalDeviceVideoFormatPropertiesKHR(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceVideoFormatInfoKHR *pVideoFormatInfo,
   uint32_t *pVideoFormatPropertyCount,
   VkVideoFormatPropertiesKHR *pVideoFormatProperties)
{
   VK_FROM_HANDLE(hk_physical_device, pdev, physicalDevice);

   if (!pdev->video_encode.supported)
      return VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR;

   VkImageUsageFlags2KHR image_usage = pVideoFormatInfo->imageUsage;
   const VkImageUsageFlags2CreateInfoKHR *usage2 = vk_find_struct_const(
      pVideoFormatInfo->pNext, IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR);
   if (usage2)
      image_usage = usage2->usage;

   const VkImageUsageFlags2KHR allowed_video_usage =
      VK_IMAGE_USAGE_2_VIDEO_ENCODE_SRC_BIT_KHR |
      VK_IMAGE_USAGE_2_VIDEO_ENCODE_DPB_BIT_KHR;
   const VkImageUsageFlags2KHR unsupported_video_usage =
      VK_IMAGE_USAGE_2_VIDEO_DECODE_DST_BIT_KHR |
      VK_IMAGE_USAGE_2_VIDEO_DECODE_SRC_BIT_KHR |
      VK_IMAGE_USAGE_2_VIDEO_DECODE_DPB_BIT_KHR |
      VK_IMAGE_USAGE_2_VIDEO_ENCODE_DST_BIT_KHR |
      VK_IMAGE_USAGE_2_VIDEO_ENCODE_QUANTIZATION_DELTA_MAP_BIT_KHR |
      VK_IMAGE_USAGE_2_VIDEO_ENCODE_EMPHASIS_MAP_BIT_KHR;

   if ((image_usage & unsupported_video_usage) ||
       !(image_usage & allowed_video_usage))
      return VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR;

   const VkVideoProfileListInfoKHR *prof_list = vk_find_struct_const(
      pVideoFormatInfo->pNext, VIDEO_PROFILE_LIST_INFO_KHR);
   if (!prof_list || prof_list->profileCount == 0)
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

   VkFormat format = VK_FORMAT_UNDEFINED;
   for (uint32_t i = 0; i < prof_list->profileCount; i++) {
      const VkVideoProfileInfoKHR *profile = &prof_list->pProfiles[i];
      VkResult res = hk_video_validate_profile(pdev, profile);
      if (res != VK_SUCCESS)
         return res;

      VkFormat prof_fmt = VK_FORMAT_UNDEFINED;
      if (profile->lumaBitDepth == VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR) {
         prof_fmt = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
      } else if (profile->lumaBitDepth == VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR &&
                 pdev->video_encode.has_main10_profile) {
         prof_fmt = VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
      } else {
         return VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR;
      }

      if (format != VK_FORMAT_UNDEFINED && format != prof_fmt)
         return VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR;
      format = prof_fmt;
   }

   if (format == VK_FORMAT_UNDEFINED)
      return VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR;

   const bool is_src = (image_usage & VK_IMAGE_USAGE_2_VIDEO_ENCODE_SRC_BIT_KHR) != 0;
   const bool is_dpb = (image_usage & VK_IMAGE_USAGE_2_VIDEO_ENCODE_DPB_BIT_KHR) != 0;

   VkImageTiling tilings[3];
   uint32_t num_tilings = 0;
   tilings[num_tilings++] = VK_IMAGE_TILING_OPTIMAL;
   if (is_src && !is_dpb) {
      tilings[num_tilings++] = VK_IMAGE_TILING_LINEAR;
      tilings[num_tilings++] = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   }

   VkImageUsageFlags2KHR usage_flags = image_usage;
   if (is_src) {
      usage_flags |= VK_IMAGE_USAGE_2_TRANSFER_SRC_BIT_KHR |
                     VK_IMAGE_USAGE_2_TRANSFER_DST_BIT_KHR |
                     VK_IMAGE_USAGE_2_SAMPLED_BIT_KHR;
   }

   VkImageCreateFlags2KHR create_flags = 0;
   if (is_src) {
      create_flags |= VK_IMAGE_CREATE_2_MUTABLE_FORMAT_BIT_KHR |
                      VK_IMAGE_CREATE_2_EXTENDED_USAGE_BIT_KHR |
                      VK_IMAGE_CREATE_2_DISJOINT_BIT_KHR |
                      VK_IMAGE_CREATE_2_ALIAS_BIT_KHR;
   }

   VK_OUTARRAY_MAKE_TYPED(VkVideoFormatPropertiesKHR, out,
                          pVideoFormatProperties, pVideoFormatPropertyCount);
   for (uint32_t i = 0; i < num_tilings; i++) {
      vk_outarray_append_typed(VkVideoFormatPropertiesKHR, &out, p) {
         p->format = format;
         p->componentMapping = (VkComponentMapping){
            .r = VK_COMPONENT_SWIZZLE_IDENTITY,
            .g = VK_COMPONENT_SWIZZLE_IDENTITY,
            .b = VK_COMPONENT_SWIZZLE_IDENTITY,
            .a = VK_COMPONENT_SWIZZLE_IDENTITY,
         };
         p->imageCreateFlags = (VkImageCreateFlags)create_flags;
         p->imageType = VK_IMAGE_TYPE_2D;
         p->imageTiling = tilings[i];
         p->imageUsageFlags = (VkImageUsageFlags)usage_flags;

         VkImageCreateFlags2CreateInfoKHR *cf2 =
            vk_find_struct(p->pNext, IMAGE_CREATE_FLAGS_2_CREATE_INFO_KHR);
         if (cf2)
            cf2->flags = create_flags;

         VkImageUsageFlags2CreateInfoKHR *uf2 =
            vk_find_struct(p->pNext, IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR);
         if (uf2)
            uf2->usage = usage_flags;
      }
   }

   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetPhysicalDeviceVideoEncodeQualityLevelPropertiesKHR(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceVideoEncodeQualityLevelInfoKHR *pQualityLevelInfo,
   VkVideoEncodeQualityLevelPropertiesKHR *pQualityLevelProperties)
{
   VK_FROM_HANDLE(hk_physical_device, pdev, physicalDevice);

   VkResult res =
      hk_video_validate_profile(pdev, pQualityLevelInfo->pVideoProfile);
   if (res != VK_SUCCESS)
      return res;

   const struct hk_video_encode_caps *caps = &pdev->video_encode;
   if (pQualityLevelInfo->qualityLevel >= hk_video_max_quality_levels(caps))
      return VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR;

   if (caps->has_vbr) {
      pQualityLevelProperties->preferredRateControlMode =
         VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR;
   } else if (caps->has_cbr) {
      pQualityLevelProperties->preferredRateControlMode =
         VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR;
   } else {
      pQualityLevelProperties->preferredRateControlMode =
         VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR;
   }
   pQualityLevelProperties->preferredRateControlLayerCount = 1;

   VkVideoEncodeH265QualityLevelPropertiesKHR *h265_props = vk_find_struct(
      pQualityLevelProperties->pNext,
      VIDEO_ENCODE_H265_QUALITY_LEVEL_PROPERTIES_KHR);
   if (h265_props) {
      h265_props->preferredRateControlFlags = 0;
      h265_props->preferredGopFrameCount = HK_VIDEO_DEFAULT_GOP;
      h265_props->preferredIdrPeriod = HK_VIDEO_DEFAULT_GOP;
      h265_props->preferredConsecutiveBFrameCount = 0;
      h265_props->preferredSubLayerCount = 1;
      h265_props->preferredConstantQp = (VkVideoEncodeH265QpKHR){
         .qpI = HK_VIDEO_DEFAULT_QP,
         .qpP = HK_VIDEO_DEFAULT_QP,
         .qpB = HK_VIDEO_DEFAULT_QP,
      };
      h265_props->preferredMaxL0ReferenceCount = 1;
      h265_props->preferredMaxL1ReferenceCount = 0;
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateVideoSessionKHR(VkDevice _device,
                         const VkVideoSessionCreateInfoKHR *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkVideoSessionKHR *pVideoSession)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   struct hk_physical_device *pdev = hk_device_physical(dev);

   VkResult res = hk_video_validate_profile(pdev, pCreateInfo->pVideoProfile);
   if (res != VK_SUCCESS)
      return res;

   const struct hk_video_encode_caps *caps = &pdev->video_encode;
   if (pCreateInfo->maxCodedExtent.width < caps->min_width ||
       pCreateInfo->maxCodedExtent.height < caps->min_height ||
       pCreateInfo->maxCodedExtent.width > caps->max_width ||
       pCreateInfo->maxCodedExtent.height > caps->max_height)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);

   if (pCreateInfo->maxDpbSlots > HK_VIDEO_MAX_DPB_SLOTS ||
       pCreateInfo->maxActiveReferencePictures > 1)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);

   if (pCreateInfo->pStdHeaderVersion) {
      if (strcmp(pCreateInfo->pStdHeaderVersion->extensionName,
                 VK_STD_VULKAN_VIDEO_CODEC_H265_ENCODE_EXTENSION_NAME) != 0 ||
          pCreateInfo->pStdHeaderVersion->specVersion >
             VK_STD_VULKAN_VIDEO_CODEC_H265_ENCODE_SPEC_VERSION)
         return vk_error(dev, VK_ERROR_VIDEO_STD_VERSION_NOT_SUPPORTED_KHR);
   }

   struct hk_video_session *session =
      vk_zalloc2(&dev->vk.alloc, pAllocator, sizeof(*session), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!session)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   res = vk_video_session_init(&dev->vk, &session->vk, pCreateInfo);
   if (res != VK_SUCCESS) {
      vk_free2(&dev->vk.alloc, pAllocator, session);
      return res;
   }

   simple_mtx_init(&session->lock, mtx_plain);
   session->v4l2_ops = dev->v4l2_ops;
   hk_v4l2_enc_init(&session->v4l2, session->v4l2_ops);

   session->quality_level = 0;
   session->rc_mode = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DEFAULT_KHR;
   session->bitrate = HK_VIDEO_DEFAULT_BITRATE;
   session->max_bitrate = HK_VIDEO_DEFAULT_BITRATE * 2u;
   session->fps_num = HK_VIDEO_DEFAULT_FPS;
   session->fps_den = 1;
   session->gop_frame_count = HK_VIDEO_DEFAULT_GOP;
   session->idr_period = HK_VIDEO_DEFAULT_GOP;
   session->min_qp = caps->min_qp;
   session->max_qp = caps->max_qp;
   session->const_qp_i = HK_VIDEO_DEFAULT_QP;
   session->const_qp_p = HK_VIDEO_DEFAULT_QP;
   session->level_idc = caps->max_level_idc;

   *pVideoSession = hk_video_session_to_handle(session);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyVideoSessionKHR(VkDevice _device, VkVideoSessionKHR _session,
                          const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   VK_FROM_HANDLE(hk_video_session, session, _session);

   if (!session)
      return;

   simple_mtx_lock(&session->lock);
   hk_v4l2_enc_finish(&session->v4l2);
   simple_mtx_unlock(&session->lock);
   simple_mtx_destroy(&session->lock);

   vk_video_session_finish(&session->vk);
   vk_free2(&dev->vk.alloc, pAllocator, session);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetVideoSessionMemoryRequirementsKHR(
   VkDevice _device, VkVideoSessionKHR videoSession,
   uint32_t *pMemoryRequirementsCount,
   VkVideoSessionMemoryRequirementsKHR *pMemoryRequirements)
{
   (void)_device;
   (void)videoSession;

   /* The kernel V4L2 M2M encoder allocates and owns its internal session
    * buffers (reference frames, tile buffers, entropy/metadata buffers). */
   VK_OUTARRAY_MAKE_TYPED(VkVideoSessionMemoryRequirementsKHR, out,
                          pMemoryRequirements, pMemoryRequirementsCount);
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_BindVideoSessionMemoryKHR(
   VkDevice _device, VkVideoSessionKHR videoSession,
   uint32_t bindSessionMemoryInfoCount,
   const VkBindVideoSessionMemoryInfoKHR *pBindSessionMemoryInfos)
{
   (void)_device;
   (void)videoSession;
   (void)bindSessionMemoryInfoCount;
   (void)pBindSessionMemoryInfos;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateVideoSessionParametersKHR(
   VkDevice device, const VkVideoSessionParametersCreateInfoKHR *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkVideoSessionParametersKHR *pVideoSessionParameters)
{
   return vk_common_CreateVideoSessionParametersKHR(device, pCreateInfo,
                                                    pAllocator,
                                                    pVideoSessionParameters);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_UpdateVideoSessionParametersKHR(
   VkDevice device, VkVideoSessionParametersKHR videoSessionParameters,
   const VkVideoSessionParametersUpdateInfoKHR *pUpdateInfo)
{
   return vk_common_UpdateVideoSessionParametersKHR(
      device, videoSessionParameters, pUpdateInfo);
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyVideoSessionParametersKHR(
   VkDevice device, VkVideoSessionParametersKHR videoSessionParameters,
   const VkAllocationCallbacks *pAllocator)
{
   vk_common_DestroyVideoSessionParametersKHR(device, videoSessionParameters,
                                              pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetEncodedVideoSessionParametersKHR(
   VkDevice _device,
   const VkVideoEncodeSessionParametersGetInfoKHR *pVideoSessionParametersInfo,
   VkVideoEncodeSessionParametersFeedbackInfoKHR *pFeedbackInfo,
   size_t *pDataSize, void *pData)
{
   (void)_device;
   VK_FROM_HANDLE(vk_video_session_parameters, params,
                  pVideoSessionParametersInfo->videoSessionParameters);

   if (!params || params->op != VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR)
      return VK_ERROR_INVALID_VIDEO_STD_PARAMETERS_KHR;

   const VkVideoEncodeH265SessionParametersGetInfoKHR *h265_get =
      vk_find_struct_const(pVideoSessionParametersInfo->pNext,
                           VIDEO_ENCODE_H265_SESSION_PARAMETERS_GET_INFO_KHR);
   if (!h265_get)
      return VK_ERROR_INVALID_VIDEO_STD_PARAMETERS_KHR;

   VkVideoEncodeH265SessionParametersFeedbackInfoKHR *h265_fb =
      pFeedbackInfo
         ? vk_find_struct(
              pFeedbackInfo->pNext,
              VIDEO_ENCODE_H265_SESSION_PARAMETERS_FEEDBACK_INFO_KHR)
         : NULL;

   const size_t cap = pData ? *pDataSize : 0;
   size_t remaining = cap;
   size_t total_size = 0;

   if (h265_get->writeStdVPS) {
      const StdVideoH265VideoParameterSet *vps =
         vk_video_find_h265_enc_std_vps(params, h265_get->stdVPSId);
      if (!vps)
         return VK_ERROR_INVALID_VIDEO_STD_PARAMETERS_KHR;

      size_t vps_size = 0;
      char *dst = pData && remaining ? (char *)pData + total_size : NULL;
      vk_video_encode_h265_vps(vps, dst ? remaining : 0, &vps_size, dst);
      remaining = remaining > vps_size ? remaining - vps_size : 0;
      total_size += vps_size;
      if (h265_fb)
         h265_fb->hasStdVPSOverrides = VK_FALSE;
   }

   if (h265_get->writeStdSPS) {
      const StdVideoH265SequenceParameterSet *sps =
         vk_video_find_h265_enc_std_sps(params, h265_get->stdSPSId);
      if (!sps)
         return VK_ERROR_INVALID_VIDEO_STD_PARAMETERS_KHR;

      size_t sps_size = 0;
      char *dst = pData && remaining ? (char *)pData + total_size : NULL;
      vk_video_encode_h265_sps(sps, dst ? remaining : 0, &sps_size, dst);
      remaining = remaining > sps_size ? remaining - sps_size : 0;
      total_size += sps_size;
      if (h265_fb)
         h265_fb->hasStdSPSOverrides = VK_FALSE;
   }

   if (h265_get->writeStdPPS) {
      const StdVideoH265PictureParameterSet *pps =
         vk_video_find_h265_enc_std_pps(params, h265_get->stdPPSId);
      if (!pps)
         return VK_ERROR_INVALID_VIDEO_STD_PARAMETERS_KHR;

      size_t pps_size = 0;
      char *dst = pData && remaining ? (char *)pData + total_size : NULL;
      vk_video_encode_h265_pps(pps, dst ? remaining : 0, &pps_size, dst);
      remaining = remaining > pps_size ? remaining - pps_size : 0;
      total_size += pps_size;
      if (h265_fb)
         h265_fb->hasStdPPSOverrides = VK_FALSE;
   }

   if (pFeedbackInfo)
      pFeedbackInfo->hasOverrides = VK_FALSE;

   if (pData && cap < total_size) {
      *pDataSize = cap;
      return VK_INCOMPLETE;
   }

   *pDataSize = total_size;
   return VK_SUCCESS;
}

static bool
hk_video_extract_rc(const void *pNext, struct hk_video_rc_update *out)
{
   const VkVideoEncodeRateControlInfoKHR *rc =
      vk_find_struct_const(pNext, VIDEO_ENCODE_RATE_CONTROL_INFO_KHR);
   if (!rc)
      return false;

   memset(out, 0, sizeof(*out));
   out->rc_mode = rc->rateControlMode;

   if (rc->layerCount > 0 && rc->pLayers) {
      const VkVideoEncodeRateControlLayerInfoKHR *layer = &rc->pLayers[0];
      out->has_layer = true;
      out->bitrate = (uint32_t)MIN2(layer->averageBitrate, (uint64_t)UINT32_MAX);
      out->max_bitrate = (uint32_t)MIN2(layer->maxBitrate, (uint64_t)UINT32_MAX);
      out->fps_num = layer->frameRateNumerator;
      out->fps_den = layer->frameRateDenominator;

      const VkVideoEncodeH265RateControlLayerInfoKHR *h265_layer =
         vk_find_struct_const(layer->pNext,
                              VIDEO_ENCODE_H265_RATE_CONTROL_LAYER_INFO_KHR);
      if (h265_layer) {
         out->has_h265_layer = true;
         out->use_min_qp = h265_layer->useMinQp != VK_FALSE;
         out->use_max_qp = h265_layer->useMaxQp != VK_FALSE;
         if (out->use_min_qp)
            out->min_qp = MIN2(h265_layer->minQp.qpI, h265_layer->minQp.qpP);
         if (out->use_max_qp)
            out->max_qp = MAX2(h265_layer->maxQp.qpI, h265_layer->maxQp.qpP);
      }
   }

   const VkVideoEncodeH265RateControlInfoKHR *h265_rc =
      vk_find_struct_const(rc->pNext, VIDEO_ENCODE_H265_RATE_CONTROL_INFO_KHR);
   if (h265_rc) {
      out->has_h265_rc = true;
      out->gop_frame_count = h265_rc->gopFrameCount;
      out->idr_period = h265_rc->idrPeriod;
   }

   return true;
}

static bool
hk_video_push_cmd(struct hk_cmd_buffer *cmd, const struct hk_video_cmd *op)
{
   struct hk_video_cmd *dst =
      util_dynarray_grow(&cmd->video_ops, struct hk_video_cmd, 1);
   if (!dst) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return false;
   }
   *dst = *op;
   return true;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBeginVideoCodingKHR(VkCommandBuffer commandBuffer,
                          const VkVideoBeginCodingInfoKHR *pBeginInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_video_session, session, pBeginInfo->videoSession);
   VK_FROM_HANDLE(vk_video_session_parameters, params,
                  pBeginInfo->videoSessionParameters);

   cmd->video.session = session;
   cmd->video.params = params;

   struct hk_video_cmd op = {
      .type = HK_VIDEO_CMD_BEGIN_CODING,
      .begin_coding = {
         .session = session,
         .params = params,
      },
   };
   op.begin_coding.has_rc =
      hk_video_extract_rc(pBeginInfo->pNext, &op.begin_coding.rc);
   hk_video_push_cmd(cmd, &op);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdControlVideoCodingKHR(
   VkCommandBuffer commandBuffer,
   const VkVideoCodingControlInfoKHR *pCodingControlInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   struct hk_video_cmd op = {
      .type = HK_VIDEO_CMD_CONTROL,
      .control = {
         .flags = pCodingControlInfo->flags,
      },
   };

   if (pCodingControlInfo->flags & VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR) {
      op.control.has_rc =
         hk_video_extract_rc(pCodingControlInfo->pNext, &op.control.rc);
   }

   if (pCodingControlInfo->flags & VK_VIDEO_CODING_CONTROL_ENCODE_QUALITY_LEVEL_BIT_KHR) {
      const VkVideoEncodeQualityLevelInfoKHR *ql = vk_find_struct_const(
         pCodingControlInfo->pNext, VIDEO_ENCODE_QUALITY_LEVEL_INFO_KHR);
      if (ql) {
         op.control.has_quality = true;
         op.control.quality_level = ql->qualityLevel;
      }
   }

   hk_video_push_cmd(cmd, &op);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdEncodeVideoKHR(VkCommandBuffer commandBuffer,
                     const VkVideoEncodeInfoKHR *pEncodeInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, dst_buffer, pEncodeInfo->dstBuffer);
   VK_FROM_HANDLE(hk_image_view, src_view,
                  pEncodeInfo->srcPictureResource.imageViewBinding);

   struct hk_image *src_image =
      src_view ? container_of(src_view->vk.image, struct hk_image, vk) : NULL;

   struct hk_video_cmd op = {
      .type = HK_VIDEO_CMD_ENCODE,
      .encode = {
         .dst_buffer = dst_buffer,
         .dst_offset = pEncodeInfo->dstBufferOffset,
         .dst_range = pEncodeInfo->dstBufferRange,
         .src_view = src_view,
         .src_image = src_image,
         .coded_offset = pEncodeInfo->srcPictureResource.codedOffset,
         .coded_extent = pEncodeInfo->srcPictureResource.codedExtent,
         .base_array_layer =
            pEncodeInfo->srcPictureResource.baseArrayLayer +
            (src_view ? src_view->vk.base_array_layer : 0),
         .pic_type = STD_VIDEO_H265_PICTURE_TYPE_P,
         .query_pool = cmd->video.active_query_pool,
         .query_index = cmd->video.active_query,
         .query_count = cmd->video.active_query_pool ? 1u : 0u,
      },
   };

   const VkVideoEncodeH265PictureInfoKHR *h265_pic =
      vk_find_struct_const(pEncodeInfo->pNext,
                           VIDEO_ENCODE_H265_PICTURE_INFO_KHR);
   if (h265_pic) {
      if (h265_pic->pStdPictureInfo) {
         op.encode.pic_type = h265_pic->pStdPictureInfo->pic_type;
         op.encode.sps_id = h265_pic->pStdPictureInfo->pps_seq_parameter_set_id;
         op.encode.has_sps_id = true;
      }
      if (h265_pic->naluSliceSegmentEntryCount > 0 &&
          h265_pic->pNaluSliceSegmentEntries) {
         op.encode.slice_qp = h265_pic->pNaluSliceSegmentEntries[0].constantQp;
         op.encode.has_slice_qp = true;
      }
   }

   /* VK_KHR_video_maintenance1 inline query overrides begin/end query. */
   const VkVideoInlineQueryInfoKHR *inline_q =
      vk_find_struct_const(pEncodeInfo->pNext, VIDEO_INLINE_QUERY_INFO_KHR);
   if (inline_q && inline_q->queryPool != VK_NULL_HANDLE &&
       inline_q->queryCount > 0) {
      VK_FROM_HANDLE(hk_query_pool, qpool, inline_q->queryPool);
      op.encode.query_pool = qpool;
      op.encode.query_index = inline_q->firstQuery;
      op.encode.query_count = inline_q->queryCount;
   }

   hk_video_push_cmd(cmd, &op);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdEndVideoCodingKHR(VkCommandBuffer commandBuffer,
                        const VkVideoEndCodingInfoKHR *pEndCodingInfo)
{
   (void)pEndCodingInfo;
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   cmd->video.session = NULL;
   cmd->video.params = NULL;

   struct hk_video_cmd op = {
      .type = HK_VIDEO_CMD_END_CODING,
   };
   hk_video_push_cmd(cmd, &op);
}

/* --- Video query helpers (shared with hk_query_pool.c) --- */

uint32_t
hk_video_query_feedback_count(const struct hk_query_pool *pool)
{
   if (pool->vk.query_type == VK_QUERY_TYPE_RESULT_STATUS_ONLY_KHR)
      return 0;
   if (pool->vk.query_type == VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR) {
      const VkVideoEncodeFeedbackFlagsKHR supported =
         VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR |
         VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR |
         VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_HAS_OVERRIDES_BIT_KHR;
      return util_bitcount(pool->vk.encode_feedback_flags & supported);
   }
   return 0;
}

uint32_t
hk_video_query_slot_count(const struct hk_query_pool *pool)
{
   /* Store all requested feedback values in bit-order followed by the signed
    * VkQueryResultStatusKHR word in the final slot. */
   return hk_video_query_feedback_count(pool) + 1u;
}

static inline char *
hk_video_query_pool_map(const struct hk_query_pool *pool)
{
   if (pool->bo_map)
      return (char *)pool->bo_map;
   if (pool->host_storage)
      return (char *)pool->host_storage;
   return pool->bo ? (char *)agx_bo_map(pool->bo) : NULL;
}

void
hk_video_query_reset_host(struct hk_query_pool *pool, uint32_t first_query,
                          uint32_t query_count)
{
   char *map = hk_video_query_pool_map(pool);
   if (!map || !query_count || first_query > pool->vk.query_count ||
       query_count > pool->vk.query_count - first_query)
      return;

   uint32_t *avail = (uint32_t *)map;
   for (uint32_t i = 0; i < query_count; i++) {
      uint32_t q = first_query + i;
      __atomic_store_n(&avail[q], 0u, __ATOMIC_RELAXED);
      uint64_t *slots =
         (uint64_t *)(map + pool->query_start + (uint64_t)q * pool->query_stride);
      uint32_t nslots = hk_video_query_slot_count(pool);
      for (uint32_t s = 0; s < nslots; s++)
         __atomic_store_n(&slots[s], 0ull, __ATOMIC_RELAXED);
   }
   __atomic_thread_fence(__ATOMIC_RELEASE);
}

void
hk_video_query_write_result(struct hk_query_pool *pool, uint32_t query,
                            uint64_t offset, uint64_t bytes_written,
                            VkQueryResultStatusKHR status)
{
   char *map = hk_video_query_pool_map(pool);
   if (!map || query >= pool->vk.query_count)
      return;

   uint64_t *slots =
      (uint64_t *)(map + pool->query_start + (uint64_t)query * pool->query_stride);
   uint32_t idx = 0;
   if (pool->vk.query_type == VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR) {
      VkVideoEncodeFeedbackFlagsKHR fb = pool->vk.encode_feedback_flags;
      if (fb & VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR)
         slots[idx++] = offset;
      if (fb & VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR)
         slots[idx++] = bytes_written;
      if (fb & VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_HAS_OVERRIDES_BIT_KHR)
         slots[idx++] = 0;
   }
   slots[idx] = (uint64_t)(int64_t)status;

   uint32_t *avail = (uint32_t *)map;
   __atomic_store_n(&avail[query], 1u, __ATOMIC_RELEASE);
}

static inline void
hk_video_write_word(void *dst, uint32_t index, bool is_64, uint64_t val)
{
   if (is_64)
      ((uint64_t *)dst)[index] = val;
   else
      ((uint32_t *)dst)[index] = (uint32_t)val;
}

bool
hk_video_query_read_cpu(const struct hk_query_pool *pool, uint32_t query,
                        void *dst, VkQueryResultFlags flags, bool available)
{
   char *map = hk_video_query_pool_map(pool);
   if (!map || !dst || query >= pool->vk.query_count)
      return false;

   const bool is_64 = (flags & VK_QUERY_RESULT_64_BIT) != 0;
   const bool partial = (flags & VK_QUERY_RESULT_PARTIAL_BIT) != 0;
   const bool with_avail = (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
   const bool with_status = (flags & VK_QUERY_RESULT_WITH_STATUS_BIT_KHR) != 0;
   const uint32_t fb_count = hk_video_query_feedback_count(pool);
   const uint64_t *slots =
      (const uint64_t *)(map + pool->query_start +
                         (uint64_t)query * pool->query_stride);

   if (available) {
      for (uint32_t i = 0; i < fb_count; i++) {
         uint64_t v = __atomic_load_n(&slots[i], __ATOMIC_ACQUIRE);
         hk_video_write_word(dst, i, is_64, v);
      }
      if (with_status) {
         uint64_t st = __atomic_load_n(&slots[fb_count], __ATOMIC_ACQUIRE);
         hk_video_write_word(dst, fb_count, is_64, st);
      } else if (with_avail) {
         hk_video_write_word(dst, fb_count, is_64, 1u);
      }
      return true;
   }

   if (partial) {
      for (uint32_t i = 0; i < fb_count; i++)
         hk_video_write_word(dst, i, is_64, 0u);
   }
   if (with_status)
      hk_video_write_word(dst, fb_count, is_64,
                          (uint64_t)(int64_t)VK_QUERY_RESULT_STATUS_NOT_READY_KHR);
   else if (with_avail)
      hk_video_write_word(dst, fb_count, is_64, 0u);

   return partial;
}

void
hk_video_cmd_reset_query_pool(struct hk_cmd_buffer *cmd,
                              struct hk_query_pool *pool,
                              uint32_t first_query, uint32_t query_count)
{
   struct hk_video_cmd op = {
      .type = HK_VIDEO_CMD_RESET_QUERY_POOL,
      .reset_query = {
         .pool = pool,
         .first_query = first_query,
         .query_count = query_count,
      },
   };
   hk_video_push_cmd(cmd, &op);
}

void
hk_video_cmd_begin_query(struct hk_cmd_buffer *cmd, struct hk_query_pool *pool,
                         uint32_t query)
{
   cmd->video.active_query_pool = pool;
   cmd->video.active_query = query;
}

void
hk_video_cmd_end_query(struct hk_cmd_buffer *cmd, struct hk_query_pool *pool,
                       uint32_t query)
{
   if (cmd->video.active_query_pool == pool && cmd->video.active_query == query) {
      cmd->video.active_query_pool = NULL;
      cmd->video.active_query = 0;
   }
}

void
hk_video_cmd_copy_query_pool_results(struct hk_cmd_buffer *cmd,
                                     struct hk_query_pool *pool,
                                     uint32_t first_query,
                                     uint32_t query_count,
                                     struct hk_buffer *dst_buffer,
                                     VkDeviceSize dst_offset,
                                     VkDeviceSize stride,
                                     VkQueryResultFlags flags)
{
   struct hk_video_cmd op = {
      .type = HK_VIDEO_CMD_COPY_QUERY_POOL_RESULTS,
      .copy_query = {
         .pool = pool,
         .first_query = first_query,
         .query_count = query_count,
         .dst_buffer = dst_buffer,
         .dst_offset = dst_offset,
         .stride = stride,
         .flags = flags,
      },
   };
   hk_video_push_cmd(cmd, &op);
}

/* --- Execution engine (runs on the video encode queue submit thread) --- */

static void
hk_video_apply_rc_update(struct hk_video_session *session,
                         const struct hk_video_rc_update *rc)
{
   session->rc_mode = rc->rc_mode;
   if (rc->has_layer) {
      if (rc->bitrate > 0)
         session->bitrate = rc->bitrate;
      if (rc->max_bitrate > 0)
         session->max_bitrate = rc->max_bitrate;
      if (rc->fps_num > 0 && rc->fps_den > 0) {
         session->fps_num = rc->fps_num;
         session->fps_den = rc->fps_den;
      }
   }
   if (rc->has_h265_rc) {
      if (rc->idr_period > 0)
         session->idr_period = rc->idr_period;
      if (rc->gop_frame_count > 0)
         session->gop_frame_count = rc->gop_frame_count;
   }
   if (rc->has_h265_layer) {
      session->use_min_qp = rc->use_min_qp;
      session->use_max_qp = rc->use_max_qp;
      if (rc->use_min_qp)
         session->min_qp = rc->min_qp;
      if (rc->use_max_qp)
         session->max_qp = rc->max_qp;
   }
}

static uint32_t
hk_video_rc_mode_to_v4l2(const struct hk_video_encode_caps *caps,
                         VkVideoEncodeRateControlModeFlagBitsKHR mode)
{
   switch (mode) {
   case VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR:
      return V4L2_MPEG_VIDEO_BITRATE_MODE_CQ;
   case VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR:
      return V4L2_MPEG_VIDEO_BITRATE_MODE_CBR;
   case VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR:
      return V4L2_MPEG_VIDEO_BITRATE_MODE_VBR;
   case VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DEFAULT_KHR:
   default:
      if (caps->has_vbr)
         return V4L2_MPEG_VIDEO_BITRATE_MODE_VBR;
      if (caps->has_cbr)
         return V4L2_MPEG_VIDEO_BITRATE_MODE_CBR;
      return V4L2_MPEG_VIDEO_BITRATE_MODE_CQ;
   }
}

static void
hk_video_build_v4l2_cfg(const struct hk_video_session *session,
                        const struct vk_video_session_parameters *params,
                        const struct hk_video_encode_caps *caps,
                        const struct hk_video_cmd *op,
                        uint32_t width, uint32_t height, bool is_10bit,
                        bool want_dmabuf, const uint32_t dmabuf_strides[2],
                        bool force_keyframe,
                        struct hk_v4l2_enc_config *cfg)
{
   memset(cfg, 0, sizeof(*cfg));
   cfg->width = width;
   cfg->height = height;
   cfg->is_10bit = is_10bit;
   cfg->want_dmabuf = want_dmabuf;
   if (want_dmabuf && dmabuf_strides) {
      cfg->dmabuf_strides[0] = dmabuf_strides[0];
      cfg->dmabuf_strides[1] = dmabuf_strides[1];
   }

   cfg->profile =
      (session->vk.h265.profile_idc == STD_VIDEO_H265_PROFILE_IDC_MAIN_10 ||
       is_10bit)
         ? V4L2_MPEG_VIDEO_HEVC_PROFILE_MAIN_10
         : V4L2_MPEG_VIDEO_HEVC_PROFILE_MAIN;

   StdVideoH265LevelIdc std_level = session->level_idc;
   if (op->encode.has_sps_id && params) {
      const StdVideoH265SequenceParameterSet *sps =
         vk_video_find_h265_enc_std_sps(params, op->encode.sps_id);
      if (sps && sps->pProfileTierLevel)
         std_level = sps->pProfileTierLevel->general_level_idc;
   }
   if (std_level > caps->max_level_idc)
      std_level = caps->max_level_idc;
   cfg->level = hk_v4l2_h265_level_from_std(std_level);

   cfg->bitrate_mode = hk_video_rc_mode_to_v4l2(caps, session->rc_mode);
   cfg->bitrate = session->bitrate;
   cfg->peak_bitrate = session->max_bitrate;

   int32_t qp = op->encode.has_slice_qp
                   ? op->encode.slice_qp
                   : (force_keyframe ? session->const_qp_i : session->const_qp_p);
   cfg->constant_quality = hk_v4l2_qp_to_constant_quality(qp);

   uint32_t gop = session->idr_period ? session->idr_period
                                      : session->gop_frame_count;
   cfg->gop_size = gop ? gop : HK_VIDEO_DEFAULT_GOP;
   cfg->min_qp = session->use_min_qp ? session->min_qp : caps->min_qp;
   cfg->max_qp = session->use_max_qp ? session->max_qp : caps->max_qp;
   cfg->fps_num = session->fps_num ? session->fps_num : HK_VIDEO_DEFAULT_FPS;
   cfg->fps_den = session->fps_den ? session->fps_den : 1u;

   cfg->prioritize_speed =
      session->quality_level > 0 ||
      session->vk.enc_usage.tuning_mode ==
         VK_VIDEO_ENCODE_TUNING_MODE_LOW_LATENCY_KHR ||
      session->vk.enc_usage.tuning_mode ==
         VK_VIDEO_ENCODE_TUNING_MODE_ULTRA_LOW_LATENCY_KHR;
}

static bool
hk_video_try_dmabuf_encode(struct hk_device *dev,
                           struct hk_video_session *session,
                           const struct vk_video_session_parameters *params,
                           const struct hk_video_encode_caps *caps,
                           const struct hk_video_cmd *op,
                           uint32_t width, uint32_t height, bool is_10bit,
                           bool force_keyframe, uint8_t *dst_ptr,
                           size_t dst_cap,
                           struct hk_v4l2_encode_result *out_res)
{
   struct hk_image *img = op->encode.src_image;
   if (!caps->supports_dmabuf || !img || img->plane_count != 2)
      return false;
   if (is_10bit ? !caps->has_p010m : !caps->has_nv12m)
      return false;
   if (op->encode.coded_offset.x != 0 || op->encode.coded_offset.y != 0)
      return false;
   if (width != img->vk.extent.width || height != img->vk.extent.height)
      return false;

   const uint32_t layer = op->encode.base_array_layer;
   const uint32_t ch = align(height, HK_V4L2_CODED_ALIGN);
   const uint32_t sample_bytes = is_10bit ? 2u : 1u;
   uint32_t strides[2] = { 0, 0 };
   uint32_t offsets[2] = { 0, 0 };
   uint32_t lengths[2] = { 0, 0 };
   struct agx_bo *bos[2] = { NULL, NULL };

   for (uint32_t p = 0; p < 2; p++) {
      const struct hk_image_plane *pl = &img->planes[p];
      if (pl->layout.tiling != AIL_TILING_LINEAR || pl->layout.compressed ||
          pl->ax03.enabled || !pl->mem || !pl->mem->bo)
         return false;
      if (!(pl->mem->bo->flags & (AGX_BO_SHAREABLE | AGX_BO_SHARED)))
         return false;

      uint32_t stride = ail_get_linear_stride_B(&pl->layout, 0);
      uint32_t min_row = width * sample_bytes;
      if (stride < min_row || (stride % HK_V4L2_STRIDE_ALIGN) != 0)
         return false;

      uint64_t off =
         pl->bo_offset_B + ail_get_layer_level_B(&pl->layout, layer, 0);
      uint64_t rows = p == 0 ? ch : ch / 2u;
      uint64_t need = (uint64_t)stride * rows;
      if ((off % HK_V4L2_STRIDE_ALIGN) != 0 || off > UINT32_MAX ||
          pl->mem->bo->size > UINT32_MAX || off + need > pl->mem->bo->size)
         return false;

      strides[p] = stride;
      offsets[p] = (uint32_t)off;
      lengths[p] = (uint32_t)pl->mem->bo->size;
      bos[p] = pl->mem->bo;
   }

   int fds[2] = { -1, -1 };
   fds[0] = agx_bo_export(&dev->dev, bos[0]);
   if (fds[0] < 0)
      return false;
   if (bos[1] == bos[0]) {
      fds[1] = fds[0];
   } else {
      fds[1] = agx_bo_export(&dev->dev, bos[1]);
      if (fds[1] < 0) {
         close(fds[0]);
         return false;
      }
   }

   struct hk_v4l2_enc_config cfg;
   hk_video_build_v4l2_cfg(session, params, caps, op, width, height, is_10bit,
                           true, strides, force_keyframe, &cfg);

   int ret = hk_v4l2_enc_configure(&session->v4l2, caps, &cfg);
   if (ret == 0) {
      struct hk_v4l2_dmabuf_frame frame = {
         .fds = { fds[0], fds[1] },
         .offsets = { offsets[0], offsets[1] },
         .lengths = { lengths[0], lengths[1] },
         .strides = { strides[0], strides[1] },
         .num_planes = 2,
      };
      ret = hk_v4l2_enc_encode_dmabuf(&session->v4l2, caps, &frame,
                                      force_keyframe, dst_ptr, dst_cap,
                                      out_res);
   }

   if (fds[1] >= 0 && fds[1] != fds[0])
      close(fds[1]);
   close(fds[0]);

   return ret == 0;
}

static int
hk_video_prepare_cpu_plane(const struct hk_image_plane *pl, uint32_t layer,
                           uint32_t off_x, uint32_t off_y, uint32_t width_el,
                           uint32_t height_el,
                           struct hk_v4l2_linear_plane *out_plane,
                           uint8_t **scratch_out)
{
   *scratch_out = NULL;
   if (!pl->mem)
      return -EINVAL;

   const uint8_t *base = hk_device_memory_copy_map(pl->mem);
   if (!base)
      return -EFAULT;

   const uint32_t bpp = util_format_get_blocksize(pl->layout.format);
   const uint32_t row_bytes = width_el * bpp;
   const uint64_t layer_off =
      pl->bo_offset_B + ail_get_layer_level_B(&pl->layout, layer, 0);

   if (pl->layout.tiling == AIL_TILING_LINEAR) {
      const uint32_t stride = ail_get_linear_stride_B(&pl->layout, 0);
      out_plane->data =
         base + layer_off + (uint64_t)off_y * stride + (uint64_t)off_x * bpp;
      out_plane->stride = stride;
      out_plane->row_bytes = row_bytes;
      out_plane->rows = height_el;
      return 0;
   }

   /* Detile GPU-tiled source plane into a temporary linear buffer. */
   const uint32_t tmp_stride = align(row_bytes, HK_V4L2_STRIDE_ALIGN);
   if (tmp_stride == 0 || height_el == 0 ||
       (uint64_t)tmp_stride * height_el > SIZE_MAX)
      return -ENOMEM;

   uint8_t *tmp = malloc((size_t)tmp_stride * height_el);
   if (!tmp)
      return -ENOMEM;

   ail_detile((void *)(base + layer_off), tmp, &pl->layout, 0, tmp_stride,
              off_x, off_y, width_el, height_el);
   *scratch_out = tmp;
   out_plane->data = tmp;
   out_plane->stride = tmp_stride;
   out_plane->row_bytes = row_bytes;
   out_plane->rows = height_el;
   return 0;
}

static void
hk_video_exec_encode(struct hk_device *dev, struct hk_video_session *session,
                     const struct vk_video_session_parameters *params,
                     const struct hk_video_cmd *op)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   const struct hk_video_encode_caps *caps = &pdev->video_encode;
   VkQueryResultStatusKHR qstatus = VK_QUERY_RESULT_STATUS_ERROR_KHR;
   uint32_t bytes_written = 0;

   if (!session || !op->encode.dst_buffer || !op->encode.src_image ||
       op->encode.src_image->plane_count < 2)
      goto write_query;

   struct hk_buffer *dst_buf = op->encode.dst_buffer;
   struct hk_image *src_img = op->encode.src_image;

   if (!dst_buf->bound_mem || op->encode.dst_offset > dst_buf->vk.size)
      goto write_query;

   uint8_t *dst_base = hk_device_memory_copy_map(dst_buf->bound_mem);
   if (!dst_base)
      goto write_query;

   const uint64_t avail_range = dst_buf->vk.size - op->encode.dst_offset;
   const size_t dst_cap =
      (size_t)MIN2(op->encode.dst_range, avail_range);
   uint8_t *dst_ptr =
      dst_base + dst_buf->bound_offset + op->encode.dst_offset;

   const uint32_t width = op->encode.coded_extent.width
                             ? op->encode.coded_extent.width
                             : src_img->vk.extent.width;
   const uint32_t height = op->encode.coded_extent.height
                              ? op->encode.coded_extent.height
                              : src_img->vk.extent.height;
   if (width < caps->min_width || height < caps->min_height ||
       width > caps->max_width || height > caps->max_height)
      goto write_query;

   const bool is_10bit =
      src_img->vk.format == VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
   const bool force_keyframe =
      op->encode.pic_type == STD_VIDEO_H265_PICTURE_TYPE_IDR ||
      op->encode.pic_type == STD_VIDEO_H265_PICTURE_TYPE_I;

   simple_mtx_lock(&session->lock);

   struct hk_v4l2_encode_result enc_res;
   memset(&enc_res, 0, sizeof(enc_res));

   bool encoded = hk_video_try_dmabuf_encode(dev, session, params, caps, op,
                                             width, height, is_10bit,
                                             force_keyframe, dst_ptr, dst_cap,
                                             &enc_res);

   if (!encoded) {
      struct hk_v4l2_enc_config cfg;
      hk_video_build_v4l2_cfg(session, params, caps, op, width, height,
                              is_10bit, false, NULL, force_keyframe, &cfg);
      int ret = hk_v4l2_enc_configure(&session->v4l2, caps, &cfg);
      if (ret == 0) {
         struct hk_v4l2_linear_plane y_plane, uv_plane;
         uint8_t *y_scratch = NULL, *uv_scratch = NULL;
         uint32_t off_x = (uint32_t)MAX2(op->encode.coded_offset.x, 0);
         uint32_t off_y = (uint32_t)MAX2(op->encode.coded_offset.y, 0);
         uint32_t uv_w = DIV_ROUND_UP(width, 2u);
         uint32_t uv_h = DIV_ROUND_UP(height, 2u);

         ret = hk_video_prepare_cpu_plane(&src_img->planes[0],
                                          op->encode.base_array_layer,
                                          off_x, off_y, width, height,
                                          &y_plane, &y_scratch);
         if (ret == 0) {
            ret = hk_video_prepare_cpu_plane(&src_img->planes[1],
                                             op->encode.base_array_layer,
                                             off_x / 2u, off_y / 2u, uv_w, uv_h,
                                             &uv_plane, &uv_scratch);
         }
         if (ret == 0) {
            ret = hk_v4l2_enc_encode_mmap(&session->v4l2, caps,
                                          &y_plane, &uv_plane, force_keyframe,
                                          dst_ptr, dst_cap, &enc_res);
            if (ret == 0)
               encoded = true;
         }
         free(y_scratch);
         free(uv_scratch);
      }
   }

   simple_mtx_unlock(&session->lock);

   if (encoded) {
      if (enc_res.insufficient_buffer) {
         qstatus = VK_QUERY_RESULT_STATUS_INSUFFICIENT_BITSTREAM_BUFFER_RANGE_KHR;
         bytes_written = 0;
      } else {
         qstatus = VK_QUERY_RESULT_STATUS_COMPLETE_KHR;
         bytes_written = enc_res.bytes_written;
      }
   }

write_query:
   if (op->encode.query_pool && op->encode.query_count > 0) {
      for (uint32_t i = 0; i < op->encode.query_count; i++) {
         hk_video_query_write_result(op->encode.query_pool,
                                     op->encode.query_index + i, 0,
                                     i == 0 ? bytes_written : 0, qstatus);
      }
   }
}

static void
hk_video_exec_copy_query(const struct hk_video_cmd *op)
{
   struct hk_query_pool *pool = op->copy_query.pool;
   struct hk_buffer *dst_buf = op->copy_query.dst_buffer;
   if (!pool || !dst_buf || !dst_buf->bound_mem)
      return;

   uint8_t *dst_base = hk_device_memory_copy_map(dst_buf->bound_mem);
   if (!dst_base || op->copy_query.dst_offset > dst_buf->vk.size)
      return;

   const uint32_t *avail = (const uint32_t *)hk_video_query_pool_map(pool);
   if (!avail)
      return;

   for (uint32_t i = 0; i < op->copy_query.query_count; i++) {
      uint32_t q = op->copy_query.first_query + i;
      if (q >= pool->vk.query_count)
         break;

      uint64_t off = op->copy_query.dst_offset + (uint64_t)i * op->copy_query.stride;
      if (off >= dst_buf->vk.size)
         break;

      bool ready = __atomic_load_n(&avail[q], __ATOMIC_ACQUIRE) != 0;
      hk_video_query_read_cpu(pool, q,
                              dst_base + dst_buf->bound_offset + off,
                              op->copy_query.flags, ready);
   }
}

VkResult
hk_video_execute_cmd_buffer(struct hk_device *dev, struct hk_cmd_buffer *cmd)
{
   struct hk_video_session *session = NULL;
   struct vk_video_session_parameters *params = NULL;

   util_dynarray_foreach(&cmd->video_ops, struct hk_video_cmd, op) {
      switch (op->type) {
      case HK_VIDEO_CMD_BEGIN_CODING:
         session = op->begin_coding.session;
         params = op->begin_coding.params;
         if (session && op->begin_coding.has_rc) {
            simple_mtx_lock(&session->lock);
            hk_video_apply_rc_update(session, &op->begin_coding.rc);
            simple_mtx_unlock(&session->lock);
         }
         break;

      case HK_VIDEO_CMD_CONTROL:
         if (!session)
            break;
         simple_mtx_lock(&session->lock);
         if (op->control.flags & VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR)
            hk_v4l2_enc_reset(&session->v4l2);
         if (op->control.has_rc)
            hk_video_apply_rc_update(session, &op->control.rc);
         if (op->control.has_quality)
            session->quality_level = op->control.quality_level;
         simple_mtx_unlock(&session->lock);
         break;

      case HK_VIDEO_CMD_ENCODE:
         hk_video_exec_encode(dev, session, params, op);
         break;

      case HK_VIDEO_CMD_END_CODING:
         session = NULL;
         params = NULL;
         break;

      case HK_VIDEO_CMD_RESET_QUERY_POOL:
         hk_video_query_reset_host(op->reset_query.pool,
                                   op->reset_query.first_query,
                                   op->reset_query.query_count);
         break;

      case HK_VIDEO_CMD_COPY_QUERY_POOL_RESULTS:
         hk_video_exec_copy_query(op);
         break;
      }
   }

   return VK_SUCCESS;
}

VkResult
hk_video_queue_submit(struct vk_queue *vk_queue,
                      struct vk_queue_submit *submit)
{
   struct hk_queue *queue = container_of(vk_queue, struct hk_queue, vk);
   struct hk_device *dev =
      container_of(vk_queue->base.device, struct hk_device, vk);

   if (vk_device_is_lost(&dev->vk))
      return VK_ERROR_DEVICE_LOST;

   p_atomic_inc(&queue->video_inflight);
   VkResult res = VK_SUCCESS;

   if (submit->wait_count > 0) {
      res = vk_sync_wait_many(&dev->vk, submit->wait_count, submit->waits,
                              VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
      if (res != VK_SUCCESS)
         goto out;
   }

   for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
      struct hk_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
      res = hk_video_execute_cmd_buffer(dev, cmd);
      if (res != VK_SUCCESS)
         goto out;
   }

   for (uint32_t i = 0; i < submit->signal_count; i++) {
      res = vk_sync_signal(&dev->vk, submit->signals[i].sync,
                           submit->signals[i].signal_value);
      if (res != VK_SUCCESS)
         goto out;
   }

out:
   p_atomic_dec(&queue->video_inflight);
   return res;
}
