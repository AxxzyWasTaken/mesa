/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Vulkan Video hardware encoding (H.264, HEVC) and decoding (H.264, HEVC,
 * AV1, VP9) for Borealis, backed by Linux V4L2 devices (such as Apple AVE/AVD).
 */

#include "hk_video.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/layout/layout.h"
#include "aurora/lib/agx_bo.h"
#include "hk_agx3b_storage_decomp.h"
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
#include "hk_video_av1_fgs.h"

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
           (VK_QUEUE_VIDEO_ENCODE_BIT_KHR | VK_QUEUE_VIDEO_DECODE_BIT_KHR)) != 0;
}

void
hk_video_free_cmd_payloads(struct hk_cmd_buffer *cmd)
{
   if (!cmd)
      return;
   util_dynarray_foreach(&cmd->video_ops, struct hk_video_cmd, op) {
      if (op->type == HK_VIDEO_CMD_DECODE && op->decode.payload) {
         free(op->decode.payload->offsets);
         free(op->decode.payload->sizes);
         free(op->decode.payload);
         op->decode.payload = NULL;
      }
   }
}

static bool
hk_video_is_decode_op(VkVideoCodecOperationFlagsKHR op)
{
   return op == VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR ||
          op == VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR ||
          op == VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR ||
          op == VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR;
}

static uint32_t
hk_video_add_base_layer(uint32_t req_layer, uint32_t view_layer)
{
   return (view_layer > UINT32_MAX - req_layer) ? UINT32_MAX
                                                : (req_layer + view_layer);
}

static VkResult
hk_video_validate_decode_profile(const struct hk_physical_device *pdev,
                                  const VkVideoProfileInfoKHR *profile)
{
   const struct hk_video_decode_caps *dcaps = &pdev->video_decode;
   if (!dcaps->supported)
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

   const VkVideoDecodeH264ProfileInfoKHR *h264 = NULL;
   const VkVideoDecodeH265ProfileInfoKHR *h265 = NULL;
   const VkVideoDecodeAV1ProfileInfoKHR *av1 = NULL;
   const VkVideoDecodeVP9ProfileInfoKHR *vp9 = NULL;

   switch (profile->videoCodecOperation) {
   case VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR:
      if (!dcaps->h264.supported)
         return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;
      h264 = vk_find_struct_const(profile->pNext,
                                  VIDEO_DECODE_H264_PROFILE_INFO_KHR);
      if (!h264)
         return VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR;
      break;
   case VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR:
      if (!dcaps->hevc.supported)
         return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;
      h265 = vk_find_struct_const(profile->pNext,
                                  VIDEO_DECODE_H265_PROFILE_INFO_KHR);
      if (!h265)
         return VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR;
      break;
   case VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR:
      if (!dcaps->av1.supported)
         return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;
      av1 = vk_find_struct_const(profile->pNext,
                                 VIDEO_DECODE_AV1_PROFILE_INFO_KHR);
      if (!av1)
         return VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR;
      break;
   case VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR:
      if (!dcaps->vp9.supported)
         return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;
      vp9 = vk_find_struct_const(profile->pNext,
                                 VIDEO_DECODE_VP9_PROFILE_INFO_KHR);
      if (!vp9)
         return VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR;
      break;
   default:
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;
   }

   VkResult res = vk_video_is_profile_supported(profile);
   if (res != VK_SUCCESS)
      return res;

   if (profile->chromaSubsampling != VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR)
      return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;
   if (profile->lumaBitDepth != profile->chromaBitDepth)
      return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;

   const bool is_8 =
      profile->lumaBitDepth == VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR;
   const bool is_10 =
      profile->lumaBitDepth == VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR;
   if (!is_8 && !is_10)
      return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;

   switch (profile->videoCodecOperation) {
   case VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR:
      if (!is_8)
         return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;
      return VK_SUCCESS;
   case VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR:
      if (is_10 && !dcaps->hevc.has_10bit)
         return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;
      return VK_SUCCESS;
   case VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR:
      if (av1->stdProfile != STD_VIDEO_AV1_PROFILE_MAIN)
         return VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR;
      if (is_10 && !dcaps->av1.has_10bit)
         return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;
      return VK_SUCCESS;
   case VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR:
      if (vp9->stdProfile == STD_VIDEO_VP9_PROFILE_0) {
         return is_8 ? VK_SUCCESS : VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;
      }
      if (vp9->stdProfile == STD_VIDEO_VP9_PROFILE_2) {
         return (is_10 && dcaps->vp9.has_10bit)
                   ? VK_SUCCESS
                   : VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;
      }
      return VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR;
   default:
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;
   }
}

static const struct hk_v4l2_dec_codec_caps *
hk_video_dec_codec_caps(const struct hk_video_decode_caps *dcaps,
                        VkVideoCodecOperationFlagsKHR op)
{
   switch (op) {
   case VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR: return &dcaps->h264;
   case VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR: return &dcaps->hevc;
   case VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR:  return &dcaps->av1;
   case VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR:  return &dcaps->vp9;
   default:                                           return NULL;
   }
}

VkResult
hk_video_validate_profile(const struct hk_physical_device *pdev,
                          const VkVideoProfileInfoKHR *profile)
{
   if (!pdev || !profile)
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

   if (hk_video_is_decode_op(profile->videoCodecOperation))
      return hk_video_validate_decode_profile(pdev, profile);

   if (!pdev->video_encode.supported)
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

   if (profile->videoCodecOperation == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR) {
      if (!pdev->video_encode.has_h264)
         return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

      const VkVideoEncodeH264ProfileInfoKHR *h264 =
         vk_find_struct_const(profile->pNext, VIDEO_ENCODE_H264_PROFILE_INFO_KHR);
      if (!h264)
         return VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR;

      VkResult res = vk_video_is_profile_supported(profile);
      if (res != VK_SUCCESS)
         return res;

      if (profile->chromaSubsampling != VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR ||
          profile->lumaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR ||
          profile->chromaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR)
         return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;

      const struct hk_video_encode_caps *caps = &pdev->video_encode;
      switch (h264->stdProfileIdc) {
      case STD_VIDEO_H264_PROFILE_IDC_BASELINE:
         return caps->has_h264_constrained_baseline
                   ? VK_SUCCESS
                   : VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR;
      case STD_VIDEO_H264_PROFILE_IDC_MAIN:
         return caps->has_h264_main
                   ? VK_SUCCESS
                   : VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR;
      case STD_VIDEO_H264_PROFILE_IDC_HIGH:
         return caps->has_h264_high
                   ? VK_SUCCESS
                   : VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR;
      default:
         return VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR;
      }
   }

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

   if (hk_video_is_decode_op(pVideoProfile->videoCodecOperation)) {
      const struct hk_video_decode_caps *dcaps = &pdev->video_decode;
      const struct hk_v4l2_dec_codec_caps *cc =
         hk_video_dec_codec_caps(dcaps, pVideoProfile->videoCodecOperation);
      pCapabilities->flags = 0;
      pCapabilities->minBitstreamBufferOffsetAlignment = 64;
      pCapabilities->minBitstreamBufferSizeAlignment = 1;
      pCapabilities->pictureAccessGranularity = (VkExtent2D){ 16, 16 };
      pCapabilities->minCodedExtent = (VkExtent2D){ cc->min_width, cc->min_height };
      pCapabilities->maxCodedExtent = (VkExtent2D){ cc->max_width, cc->max_height };
      pCapabilities->maxDpbSlots = 17;
      pCapabilities->maxActiveReferencePictures = 16;
      memset(pCapabilities->stdHeaderVersion.extensionName, 0,
             sizeof(pCapabilities->stdHeaderVersion.extensionName));

      switch (pVideoProfile->videoCodecOperation) {
      case VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR:
         snprintf(pCapabilities->stdHeaderVersion.extensionName,
                  sizeof(pCapabilities->stdHeaderVersion.extensionName), "%s",
                  VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_EXTENSION_NAME);
         pCapabilities->stdHeaderVersion.specVersion =
            VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_SPEC_VERSION;
         break;
      case VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR:
         snprintf(pCapabilities->stdHeaderVersion.extensionName,
                  sizeof(pCapabilities->stdHeaderVersion.extensionName), "%s",
                  VK_STD_VULKAN_VIDEO_CODEC_H265_DECODE_EXTENSION_NAME);
         pCapabilities->stdHeaderVersion.specVersion =
            VK_STD_VULKAN_VIDEO_CODEC_H265_DECODE_SPEC_VERSION;
         break;
      case VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR:
         snprintf(pCapabilities->stdHeaderVersion.extensionName,
                  sizeof(pCapabilities->stdHeaderVersion.extensionName), "%s",
                  VK_STD_VULKAN_VIDEO_CODEC_AV1_DECODE_EXTENSION_NAME);
         pCapabilities->stdHeaderVersion.specVersion =
            VK_STD_VULKAN_VIDEO_CODEC_AV1_DECODE_SPEC_VERSION;
         break;
      case VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR:
         snprintf(pCapabilities->stdHeaderVersion.extensionName,
                  sizeof(pCapabilities->stdHeaderVersion.extensionName), "%s",
                  VK_STD_VULKAN_VIDEO_CODEC_VP9_DECODE_EXTENSION_NAME);
         pCapabilities->stdHeaderVersion.specVersion =
            VK_STD_VULKAN_VIDEO_CODEC_VP9_DECODE_SPEC_VERSION;
         break;
      default:
         break;
      }

      VkVideoDecodeCapabilitiesKHR *dec_caps =
         vk_find_struct(pCapabilities->pNext, VIDEO_DECODE_CAPABILITIES_KHR);
      if (dec_caps) {
         dec_caps->flags =
            VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_COINCIDE_BIT_KHR |
            VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_DISTINCT_BIT_KHR;
      }
      VkVideoDecodeH264CapabilitiesKHR *h264_dcaps =
         vk_find_struct(pCapabilities->pNext, VIDEO_DECODE_H264_CAPABILITIES_KHR);
      if (h264_dcaps) {
         h264_dcaps->maxLevelIdc = STD_VIDEO_H264_LEVEL_IDC_5_1;
         h264_dcaps->fieldOffsetGranularity = (VkOffset2D){ 0, 0 };
      }
      VkVideoDecodeH265CapabilitiesKHR *h265_dcaps =
         vk_find_struct(pCapabilities->pNext, VIDEO_DECODE_H265_CAPABILITIES_KHR);
      if (h265_dcaps) {
         h265_dcaps->maxLevelIdc = STD_VIDEO_H265_LEVEL_IDC_5_1;
      }
      VkVideoDecodeAV1CapabilitiesKHR *av1_dcaps =
         vk_find_struct(pCapabilities->pNext, VIDEO_DECODE_AV1_CAPABILITIES_KHR);
      if (av1_dcaps) {
         av1_dcaps->maxLevel = STD_VIDEO_AV1_LEVEL_6_3;
      }
      VkVideoDecodeVP9CapabilitiesKHR *vp9_dcaps =
         vk_find_struct(pCapabilities->pNext, VIDEO_DECODE_VP9_CAPABILITIES_KHR);
      if (vp9_dcaps) {
         vp9_dcaps->maxLevel = STD_VIDEO_VP9_LEVEL_6_2;
      }
      return VK_SUCCESS;
   }

   const struct hk_video_encode_caps *caps = &pdev->video_encode;
   const bool is_h264 =
      pVideoProfile->videoCodecOperation == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR;

   pCapabilities->flags = 0;
   pCapabilities->minBitstreamBufferOffsetAlignment = 64;
   pCapabilities->minBitstreamBufferSizeAlignment = 1;
   pCapabilities->pictureAccessGranularity = (VkExtent2D){
      HK_V4L2_CODED_ALIGN,
      HK_V4L2_CODED_ALIGN,
   };
   pCapabilities->minCodedExtent = (VkExtent2D){
      is_h264 ? caps->h264_min_width : caps->min_width,
      is_h264 ? caps->h264_min_height : caps->min_height,
   };
   pCapabilities->maxCodedExtent = (VkExtent2D){
      is_h264 ? caps->h264_max_width : caps->max_width,
      is_h264 ? caps->h264_max_height : caps->max_height,
   };
   pCapabilities->maxDpbSlots = HK_VIDEO_MAX_DPB_SLOTS;
   pCapabilities->maxActiveReferencePictures = 1;
   memset(pCapabilities->stdHeaderVersion.extensionName, 0,
          sizeof(pCapabilities->stdHeaderVersion.extensionName));
   if (is_h264) {
      snprintf(pCapabilities->stdHeaderVersion.extensionName,
               sizeof(pCapabilities->stdHeaderVersion.extensionName), "%s",
               VK_STD_VULKAN_VIDEO_CODEC_H264_ENCODE_EXTENSION_NAME);
      pCapabilities->stdHeaderVersion.specVersion =
         VK_STD_VULKAN_VIDEO_CODEC_H264_ENCODE_SPEC_VERSION;
   } else {
      snprintf(pCapabilities->stdHeaderVersion.extensionName,
               sizeof(pCapabilities->stdHeaderVersion.extensionName), "%s",
               VK_STD_VULKAN_VIDEO_CODEC_H265_ENCODE_EXTENSION_NAME);
      pCapabilities->stdHeaderVersion.specVersion =
         VK_STD_VULKAN_VIDEO_CODEC_H265_ENCODE_SPEC_VERSION;
   }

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

   VkVideoEncodeH264CapabilitiesKHR *h264_caps =
      vk_find_struct(pCapabilities->pNext, VIDEO_ENCODE_H264_CAPABILITIES_KHR);
   if (h264_caps) {
      h264_caps->flags = 0;
      h264_caps->maxLevelIdc = caps->h264_max_level_idc;
      h264_caps->maxSliceCount = 1;
      h264_caps->maxPPictureL0ReferenceCount = 1;
      h264_caps->maxBPictureL0ReferenceCount = 0;
      h264_caps->maxL1ReferenceCount = 0;
      h264_caps->maxTemporalLayerCount = 1;
      h264_caps->expectDyadicTemporalLayerPattern = VK_FALSE;
      h264_caps->minQp = caps->h264_min_qp;
      h264_caps->maxQp = caps->h264_max_qp;
      h264_caps->prefersGopRemainingFrames = VK_FALSE;
      h264_caps->requiresGopRemainingFrames = VK_FALSE;
      h264_caps->stdSyntaxFlags = 0;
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

   if (!pdev->video_encode.supported && !pdev->video_decode.supported)
      return VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR;

   VkImageUsageFlags2KHR image_usage = pVideoFormatInfo->imageUsage;
   const VkImageUsageFlags2CreateInfoKHR *usage2 = vk_find_struct_const(
      pVideoFormatInfo->pNext, IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR);
   if (usage2)
      image_usage = usage2->usage;

   const VkImageUsageFlags2KHR allowed_video_usage =
      VK_IMAGE_USAGE_2_VIDEO_ENCODE_SRC_BIT_KHR |
      VK_IMAGE_USAGE_2_VIDEO_ENCODE_DPB_BIT_KHR |
      VK_IMAGE_USAGE_2_VIDEO_DECODE_DST_BIT_KHR |
      VK_IMAGE_USAGE_2_VIDEO_DECODE_DPB_BIT_KHR;
   const VkImageUsageFlags2KHR unsupported_video_usage =
      VK_IMAGE_USAGE_2_VIDEO_DECODE_SRC_BIT_KHR |
      VK_IMAGE_USAGE_2_VIDEO_ENCODE_DST_BIT_KHR |
      VK_IMAGE_USAGE_2_VIDEO_ENCODE_QUANTIZATION_DELTA_MAP_BIT_KHR |
      VK_IMAGE_USAGE_2_VIDEO_ENCODE_EMPHASIS_MAP_BIT_KHR;

   if ((image_usage & unsupported_video_usage) ||
       !(image_usage & allowed_video_usage))
      return VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR;

   const VkVideoProfileListInfoKHR *prof_list = vk_find_struct_const(
      pVideoFormatInfo->pNext, VIDEO_PROFILE_LIST_INFO_KHR);
   if (!prof_list || prof_list->profileCount == 0 || !prof_list->pProfiles)
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

   VkFormat format = VK_FORMAT_UNDEFINED;
   bool has_dec_usage = (image_usage & (VK_IMAGE_USAGE_2_VIDEO_DECODE_DST_BIT_KHR |
                                        VK_IMAGE_USAGE_2_VIDEO_DECODE_DPB_BIT_KHR)) != 0;
   for (uint32_t i = 0; i < prof_list->profileCount; i++) {
      const VkVideoProfileInfoKHR *profile = &prof_list->pProfiles[i];
      VkResult res = hk_video_validate_profile(pdev, profile);
      if (res != VK_SUCCESS)
         return res;

      VkFormat prof_fmt = VK_FORMAT_UNDEFINED;
      if (profile->lumaBitDepth == VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR) {
         prof_fmt = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
      } else if (profile->lumaBitDepth == VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR &&
                 (has_dec_usage ? pdev->video_decode.has_p010
                                : pdev->video_encode.has_main10_profile)) {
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
   const bool is_dst = (image_usage & VK_IMAGE_USAGE_2_VIDEO_DECODE_DST_BIT_KHR) != 0;
   const bool is_dpb =
      (image_usage & (VK_IMAGE_USAGE_2_VIDEO_ENCODE_DPB_BIT_KHR |
                      VK_IMAGE_USAGE_2_VIDEO_DECODE_DPB_BIT_KHR)) != 0;

   VkImageTiling tilings[3];
   uint32_t num_tilings = 0;
   tilings[num_tilings++] = VK_IMAGE_TILING_OPTIMAL;
   if ((is_src || is_dst) && !is_dpb) {
      tilings[num_tilings++] = VK_IMAGE_TILING_LINEAR;
      tilings[num_tilings++] = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   }

   VkImageUsageFlags2KHR usage_flags = image_usage;
   if (is_src || is_dst) {
      usage_flags |= VK_IMAGE_USAGE_2_TRANSFER_SRC_BIT_KHR |
                     VK_IMAGE_USAGE_2_TRANSFER_DST_BIT_KHR |
                     VK_IMAGE_USAGE_2_SAMPLED_BIT_KHR;
   }

   VkImageCreateFlags2KHR create_flags = 0;
   if (is_src || is_dst) {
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

   if (!pQualityLevelInfo->pVideoProfile ||
       hk_video_is_decode_op(pQualityLevelInfo->pVideoProfile->videoCodecOperation))
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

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

   VkVideoEncodeH264QualityLevelPropertiesKHR *h264_props = vk_find_struct(
      pQualityLevelProperties->pNext,
      VIDEO_ENCODE_H264_QUALITY_LEVEL_PROPERTIES_KHR);
   if (h264_props) {
      h264_props->preferredRateControlFlags = 0;
      h264_props->preferredGopFrameCount = HK_VIDEO_DEFAULT_GOP;
      h264_props->preferredIdrPeriod = HK_VIDEO_DEFAULT_GOP;
      h264_props->preferredConsecutiveBFrameCount = 0;
      h264_props->preferredTemporalLayerCount = 1;
      h264_props->preferredConstantQp = (VkVideoEncodeH264QpKHR){
         .qpI = HK_VIDEO_DEFAULT_QP,
         .qpP = HK_VIDEO_DEFAULT_QP,
         .qpB = HK_VIDEO_DEFAULT_QP,
      };
      h264_props->preferredMaxL0ReferenceCount = 1;
      h264_props->preferredMaxL1ReferenceCount = 0;
      h264_props->preferredStdEntropyCodingModeFlag = VK_TRUE;
   }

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

   const bool is_decode =
      hk_video_is_decode_op(pCreateInfo->pVideoProfile->videoCodecOperation);
   uint32_t min_w, min_h, max_w, max_h;
   const char *expected_name = NULL;
   uint32_t expected_ver = 0;

   if (is_decode) {
      const struct hk_v4l2_dec_codec_caps *cc =
         hk_video_dec_codec_caps(&pdev->video_decode,
                                 pCreateInfo->pVideoProfile->videoCodecOperation);
      min_w = cc->min_width;
      min_h = cc->min_height;
      max_w = cc->max_width;
      max_h = cc->max_height;
      if (pCreateInfo->maxDpbSlots > HK_V4L2_DEC_MAX_DPB_SLOTS ||
          pCreateInfo->maxActiveReferencePictures > 16)
         return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
      switch (pCreateInfo->pVideoProfile->videoCodecOperation) {
      case VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR:
         expected_name = VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_EXTENSION_NAME;
         expected_ver = VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_SPEC_VERSION;
         break;
      case VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR:
         expected_name = VK_STD_VULKAN_VIDEO_CODEC_H265_DECODE_EXTENSION_NAME;
         expected_ver = VK_STD_VULKAN_VIDEO_CODEC_H265_DECODE_SPEC_VERSION;
         break;
      case VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR:
         expected_name = VK_STD_VULKAN_VIDEO_CODEC_AV1_DECODE_EXTENSION_NAME;
         expected_ver = VK_STD_VULKAN_VIDEO_CODEC_AV1_DECODE_SPEC_VERSION;
         break;
      case VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR:
         expected_name = VK_STD_VULKAN_VIDEO_CODEC_VP9_DECODE_EXTENSION_NAME;
         expected_ver = VK_STD_VULKAN_VIDEO_CODEC_VP9_DECODE_SPEC_VERSION;
         break;
      default:
         break;
      }
   } else {
      const struct hk_video_encode_caps *caps = &pdev->video_encode;
      const bool is_h264 =
         pCreateInfo->pVideoProfile->videoCodecOperation ==
         VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR;
      min_w = is_h264 ? caps->h264_min_width : caps->min_width;
      min_h = is_h264 ? caps->h264_min_height : caps->min_height;
      max_w = is_h264 ? caps->h264_max_width : caps->max_width;
      max_h = is_h264 ? caps->h264_max_height : caps->max_height;
      if (pCreateInfo->maxDpbSlots > HK_VIDEO_MAX_DPB_SLOTS ||
          pCreateInfo->maxActiveReferencePictures > 1)
         return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
      expected_name =
         is_h264 ? VK_STD_VULKAN_VIDEO_CODEC_H264_ENCODE_EXTENSION_NAME
                 : VK_STD_VULKAN_VIDEO_CODEC_H265_ENCODE_EXTENSION_NAME;
      expected_ver =
         is_h264 ? VK_STD_VULKAN_VIDEO_CODEC_H264_ENCODE_SPEC_VERSION
                 : VK_STD_VULKAN_VIDEO_CODEC_H265_ENCODE_SPEC_VERSION;
   }

   if (pCreateInfo->maxCodedExtent.width < min_w ||
       pCreateInfo->maxCodedExtent.height < min_h ||
       pCreateInfo->maxCodedExtent.width > max_w ||
       pCreateInfo->maxCodedExtent.height > max_h)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);

   if (pCreateInfo->pStdHeaderVersion && expected_name) {
      if (strcmp(pCreateInfo->pStdHeaderVersion->extensionName,
                 expected_name) != 0 ||
          pCreateInfo->pStdHeaderVersion->specVersion > expected_ver)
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
   session->is_decode = is_decode;
   session->v4l2_ops = dev->v4l2_ops;
   hk_v4l2_enc_init(&session->v4l2, session->v4l2_ops);
   hk_v4l2_dec_init(&session->v4l2_dec, session->v4l2_ops);

   const struct hk_video_encode_caps *caps = &pdev->video_encode;
   const bool is_h264 =
      pCreateInfo->pVideoProfile->videoCodecOperation ==
      VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR;
   session->quality_level = 0;
   session->rc_mode = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DEFAULT_KHR;
   session->bitrate = HK_VIDEO_DEFAULT_BITRATE;
   session->max_bitrate = HK_VIDEO_DEFAULT_BITRATE * 2u;
   session->fps_num = HK_VIDEO_DEFAULT_FPS;
   session->fps_den = 1;
   session->gop_frame_count = HK_VIDEO_DEFAULT_GOP;
   session->idr_period = HK_VIDEO_DEFAULT_GOP;
   session->min_qp = is_h264 ? caps->h264_min_qp : caps->min_qp;
   session->max_qp = is_h264 ? caps->h264_max_qp : caps->max_qp;
   session->const_qp_i = HK_VIDEO_DEFAULT_QP;
   session->const_qp_p = HK_VIDEO_DEFAULT_QP;
   session->level_idc = caps->max_level_idc;
   session->h264_level_idc = caps->h264_max_level_idc;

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
   hk_v4l2_dec_finish(&session->v4l2_dec);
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

   if (!params)
      return VK_ERROR_INVALID_VIDEO_STD_PARAMETERS_KHR;

   if (params->op == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR) {
      const VkVideoEncodeH264SessionParametersGetInfoKHR *h264_get =
         vk_find_struct_const(pVideoSessionParametersInfo->pNext,
                              VIDEO_ENCODE_H264_SESSION_PARAMETERS_GET_INFO_KHR);
      if (!h264_get)
         return VK_ERROR_INVALID_VIDEO_STD_PARAMETERS_KHR;

      VkVideoEncodeH264SessionParametersFeedbackInfoKHR *h264_fb =
         pFeedbackInfo
            ? vk_find_struct(
                 pFeedbackInfo->pNext,
                 VIDEO_ENCODE_H264_SESSION_PARAMETERS_FEEDBACK_INFO_KHR)
            : NULL;

      const size_t cap = pData ? *pDataSize : 0;
      size_t remaining = cap;
      size_t total_size = 0;

      if (h264_get->writeStdSPS) {
         const StdVideoH264SequenceParameterSet *sps =
            vk_video_find_h264_enc_std_sps(params, h264_get->stdSPSId);
         if (!sps)
            return VK_ERROR_INVALID_VIDEO_STD_PARAMETERS_KHR;

         size_t sps_size = 0;
         char *dst = pData && remaining ? (char *)pData + total_size : NULL;
         vk_video_encode_h264_sps(sps,
                                  dst ? (uint32_t)MIN2(remaining, (size_t)UINT32_MAX) : 0u,
                                  &sps_size, dst);
         remaining = remaining > sps_size ? remaining - sps_size : 0;
         total_size += sps_size;
         if (h264_fb)
            h264_fb->hasStdSPSOverrides = VK_FALSE;
      }

      if (h264_get->writeStdPPS) {
         const StdVideoH264PictureParameterSet *pps =
            vk_video_find_h264_enc_std_pps(params, h264_get->stdPPSId);
         if (!pps)
            return VK_ERROR_INVALID_VIDEO_STD_PARAMETERS_KHR;

         size_t pps_size = 0;
         char *dst = pData && remaining ? (char *)pData + total_size : NULL;
         const bool high_prof =
            params->h264_enc.profile_idc == STD_VIDEO_H264_PROFILE_IDC_HIGH;
         vk_video_encode_h264_pps(pps, high_prof,
                                  dst ? (uint32_t)MIN2(remaining, (size_t)UINT32_MAX) : 0u,
                                  &pps_size, dst);
         remaining = remaining > pps_size ? remaining - pps_size : 0;
         total_size += pps_size;
         if (h264_fb)
            h264_fb->hasStdPPSOverrides = VK_FALSE;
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

   if (params->op != VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR)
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
      vk_video_encode_h265_vps(vps,
                               dst ? (uint32_t)MIN2(remaining, (size_t)UINT32_MAX) : 0u,
                               &vps_size, dst);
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
      vk_video_encode_h265_sps(sps,
                               dst ? (uint32_t)MIN2(remaining, (size_t)UINT32_MAX) : 0u,
                               &sps_size, dst);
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
      vk_video_encode_h265_pps(pps,
                               dst ? (uint32_t)MIN2(remaining, (size_t)UINT32_MAX) : 0u,
                               &pps_size, dst);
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
      const VkVideoEncodeH264RateControlLayerInfoKHR *h264_layer =
         vk_find_struct_const(layer->pNext,
                              VIDEO_ENCODE_H264_RATE_CONTROL_LAYER_INFO_KHR);
      if (h264_layer) {
         out->has_h264_layer = true;
         out->use_min_qp = h264_layer->useMinQp != VK_FALSE;
         out->use_max_qp = h264_layer->useMaxQp != VK_FALSE;
         if (out->use_min_qp)
            out->min_qp = MIN2(h264_layer->minQp.qpI, h264_layer->minQp.qpP);
         if (out->use_max_qp)
            out->max_qp = MAX2(h264_layer->maxQp.qpI, h264_layer->maxQp.qpP);
      }
   }

   const VkVideoEncodeH264RateControlInfoKHR *h264_rc =
      vk_find_struct_const(rc->pNext, VIDEO_ENCODE_H264_RATE_CONTROL_INFO_KHR);
   if (h264_rc) {
      out->has_h264_rc = true;
      out->gop_frame_count = h264_rc->gopFrameCount;
      out->idr_period = h264_rc->idrPeriod;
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
   if (!cmd->video.session || cmd->video.session->is_decode) {
      mesa_loge("Borealis vkCmdEncodeVideoKHR: missing or non-encode session");
      return;
   }
   const VkVideoCodecOperationFlagBitsKHR sess_op =
      (VkVideoCodecOperationFlagBitsKHR)cmd->video.session->vk.op;

   VK_FROM_HANDLE(hk_buffer, dst_buffer, pEncodeInfo->dstBuffer);
   VK_FROM_HANDLE(hk_image_view, src_view,
                  pEncodeInfo->srcPictureResource.imageViewBinding);

   struct hk_image *src_image =
      src_view ? container_of(src_view->vk.image, struct hk_image, vk) : NULL;

   struct hk_video_cmd op = {
      .type = HK_VIDEO_CMD_ENCODE,
      .encode = {
         .op = 0,
         .dst_buffer = dst_buffer,
         .dst_offset = pEncodeInfo->dstBufferOffset,
         .dst_range = pEncodeInfo->dstBufferRange,
         .src_view = src_view,
         .src_image = src_image,
         .coded_offset = pEncodeInfo->srcPictureResource.codedOffset,
         .coded_extent = pEncodeInfo->srcPictureResource.codedExtent,
         .base_array_layer = hk_video_add_base_layer(
            pEncodeInfo->srcPictureResource.baseArrayLayer,
            src_view ? src_view->vk.base_array_layer : 0u),
         .pic_type = STD_VIDEO_H265_PICTURE_TYPE_P,
      },
   };
   if (cmd->video.active_query_pool &&
       hk_is_video_query_type(cmd->video.active_query_pool->vk.query_type) &&
       cmd->video.active_query < cmd->video.active_query_pool->vk.query_count) {
      op.encode.query_pool = cmd->video.active_query_pool;
      op.encode.query_index = cmd->video.active_query;
      op.encode.query_count = 1u;
   }

   const VkVideoEncodeH264PictureInfoKHR *h264_pic =
      vk_find_struct_const(pEncodeInfo->pNext,
                           VIDEO_ENCODE_H264_PICTURE_INFO_KHR);
   const VkVideoEncodeH265PictureInfoKHR *h265_pic =
      vk_find_struct_const(pEncodeInfo->pNext,
                           VIDEO_ENCODE_H265_PICTURE_INFO_KHR);
   const unsigned codec_pnext_count =
      (h264_pic != NULL) + (h265_pic != NULL);

   if (codec_pnext_count > 1) {
      mesa_loge("Borealis vkCmdEncodeVideoKHR: multiple codec pNext structs for session op=0x%x",
                sess_op);
   } else if (sess_op == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR &&
              !h265_pic) {
      op.encode.op = sess_op;
      if (h264_pic) {
         if (h264_pic->pStdPictureInfo) {
            StdVideoH264PictureType pt =
               h264_pic->pStdPictureInfo->primary_pic_type;
            op.encode.is_keyframe =
               pt == STD_VIDEO_H264_PICTURE_TYPE_IDR ||
               pt == STD_VIDEO_H264_PICTURE_TYPE_I;
            op.encode.sps_id = h264_pic->pStdPictureInfo->seq_parameter_set_id;
            op.encode.has_sps_id = true;
         }
         if (h264_pic->naluSliceEntryCount > 0 && h264_pic->pNaluSliceEntries) {
            op.encode.slice_qp = h264_pic->pNaluSliceEntries[0].constantQp;
            op.encode.has_slice_qp = true;
         }
      }
   } else if (sess_op == VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR &&
              !h264_pic) {
      op.encode.op = sess_op;
      if (h265_pic) {
         if (h265_pic->pStdPictureInfo) {
            op.encode.pic_type = h265_pic->pStdPictureInfo->pic_type;
            op.encode.is_keyframe =
               op.encode.pic_type == STD_VIDEO_H265_PICTURE_TYPE_IDR ||
               op.encode.pic_type == STD_VIDEO_H265_PICTURE_TYPE_I;
            op.encode.sps_id = h265_pic->pStdPictureInfo->pps_seq_parameter_set_id;
            op.encode.has_sps_id = true;
         }
         if (h265_pic->naluSliceSegmentEntryCount > 0 &&
             h265_pic->pNaluSliceSegmentEntries) {
            op.encode.slice_qp = h265_pic->pNaluSliceSegmentEntries[0].constantQp;
            op.encode.has_slice_qp = true;
         }
      }
   } else {
      mesa_loge("Borealis vkCmdEncodeVideoKHR: mismatched codec pNext for session op=0x%x",
                sess_op);
   }

   /* VK_KHR_video_maintenance1 inline query overrides begin/end query. */
   const VkVideoInlineQueryInfoKHR *inline_q =
      vk_find_struct_const(pEncodeInfo->pNext, VIDEO_INLINE_QUERY_INFO_KHR);
   if (inline_q && inline_q->queryPool != VK_NULL_HANDLE &&
       inline_q->queryCount > 0) {
      VK_FROM_HANDLE(hk_query_pool, qpool, inline_q->queryPool);
      if (hk_is_video_query_type(qpool->vk.query_type) &&
          inline_q->firstQuery < qpool->vk.query_count &&
          inline_q->queryCount <= qpool->vk.query_count - inline_q->firstQuery) {
         op.encode.query_pool = qpool;
         op.encode.query_index = inline_q->firstQuery;
         op.encode.query_count = inline_q->queryCount;
      } else {
         mesa_loge("Borealis vkCmdEncodeVideoKHR: invalid inline query (type=%u [%u, +%u) pool size %u)",
                   (unsigned)qpool->vk.query_type,
                   inline_q->firstQuery, inline_q->queryCount,
                   qpool->vk.query_count);
         op.encode.query_pool = NULL;
         op.encode.query_index = 0;
         op.encode.query_count = 0;
      }
   }

   hk_video_push_cmd(cmd, &op);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDecodeVideoKHR(VkCommandBuffer commandBuffer,
                     const VkVideoDecodeInfoKHR *pDecodeInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, src_buffer, pDecodeInfo->srcBuffer);
   VK_FROM_HANDLE(hk_image_view, dst_view,
                  pDecodeInfo->dstPictureResource.imageViewBinding);
   struct hk_image *dst_image =
      dst_view ? container_of(dst_view->vk.image, struct hk_image, vk) : NULL;

   struct hk_image_view *setup_view = NULL;
   struct hk_image *setup_image = NULL;
   VkOffset2D setup_offset = { 0, 0 };
   VkExtent2D setup_extent = { 0, 0 };
   uint32_t setup_base_layer = 0;
   int32_t setup_slot = -1;
   if (pDecodeInfo->pSetupReferenceSlot) {
      setup_slot = pDecodeInfo->pSetupReferenceSlot->slotIndex;
      if (pDecodeInfo->pSetupReferenceSlot->pPictureResource) {
         const VkVideoPictureResourceInfoKHR *pr =
            pDecodeInfo->pSetupReferenceSlot->pPictureResource;
         setup_view = hk_image_view_from_handle(pr->imageViewBinding);
         setup_image =
            setup_view ? container_of(setup_view->vk.image, struct hk_image, vk)
                       : NULL;
         setup_offset = pr->codedOffset;
         setup_extent = pr->codedExtent;
         setup_base_layer = hk_video_add_base_layer(
            pr->baseArrayLayer,
            setup_view ? setup_view->vk.base_array_layer : 0u);
      }
   }

   if (!cmd->video.session || !cmd->video.session->is_decode) {
      mesa_loge("Borealis vkCmdDecodeVideoKHR: missing or non-decode session");
      return;
   }
   hk_g17p_storage_cmd_note_alias_write(cmd, dst_image);
   if (setup_image && setup_image != dst_image)
      hk_g17p_storage_cmd_note_alias_write(cmd, setup_image);
   const VkVideoCodecOperationFlagBitsKHR sess_op =
      (VkVideoCodecOperationFlagBitsKHR)cmd->video.session->vk.op;

   struct hk_video_decode_payload *pl = calloc(1, sizeof(*pl));
   if (!pl) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   uint32_t rcount =
      pDecodeInfo->pReferenceSlots
         ? MIN2(pDecodeInfo->referenceSlotCount, HK_V4L2_DEC_MAX_DPB_SLOTS)
         : 0u;
   pl->ref_slot_count = rcount;
   for (uint32_t i = 0; i < rcount; i++) {
      pl->ref_slots[i].sType = VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR;
      pl->ref_slots[i].pNext = NULL;
      pl->ref_slots[i].slotIndex = pDecodeInfo->pReferenceSlots[i].slotIndex;

      if (sess_op == VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR) {
         const VkVideoDecodeH264DpbSlotInfoKHR *h264_slot = vk_find_struct_const(
            pDecodeInfo->pReferenceSlots[i].pNext,
            VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR);
         if (h264_slot && h264_slot->pStdReferenceInfo) {
            pl->h264_ref_info[i] = *h264_slot->pStdReferenceInfo;
            pl->h264_dpb_info[i] = (VkVideoDecodeH264DpbSlotInfoKHR){
               .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR,
               .pStdReferenceInfo = &pl->h264_ref_info[i],
            };
            pl->ref_slots[i].pNext = &pl->h264_dpb_info[i];
         }
      } else if (sess_op == VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR) {
         const VkVideoDecodeH265DpbSlotInfoKHR *h265_slot = vk_find_struct_const(
            pDecodeInfo->pReferenceSlots[i].pNext,
            VIDEO_DECODE_H265_DPB_SLOT_INFO_KHR);
         if (h265_slot && h265_slot->pStdReferenceInfo) {
            pl->h265_ref_info[i] = *h265_slot->pStdReferenceInfo;
            pl->h265_dpb_info[i] = (VkVideoDecodeH265DpbSlotInfoKHR){
               .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_DPB_SLOT_INFO_KHR,
               .pStdReferenceInfo = &pl->h265_ref_info[i],
            };
            pl->ref_slots[i].pNext = &pl->h265_dpb_info[i];
         }
      }
   }

   const uint32_t hk_max_slices = 4096u;
   const VkVideoDecodeH264PictureInfoKHR *h264_pic =
      vk_find_struct_const(pDecodeInfo->pNext, VIDEO_DECODE_H264_PICTURE_INFO_KHR);
   const VkVideoDecodeH265PictureInfoKHR *h265_pic =
      vk_find_struct_const(pDecodeInfo->pNext, VIDEO_DECODE_H265_PICTURE_INFO_KHR);
   const VkVideoDecodeAV1PictureInfoKHR *av1_pic =
      vk_find_struct_const(pDecodeInfo->pNext, VIDEO_DECODE_AV1_PICTURE_INFO_KHR);
   const VkVideoDecodeVP9PictureInfoKHR *vp9_pic =
      vk_find_struct_const(pDecodeInfo->pNext, VIDEO_DECODE_VP9_PICTURE_INFO_KHR);
   const unsigned codec_pnext_count =
      (h264_pic != NULL) + (h265_pic != NULL) +
      (av1_pic != NULL) + (vp9_pic != NULL);

   if (codec_pnext_count != 1) {
      mesa_loge("Borealis vkCmdDecodeVideoKHR: expected 1 codec pNext for session op=0x%x, got %u",
                sess_op, codec_pnext_count);
   } else if (sess_op == VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR &&
              h264_pic && h264_pic->pStdPictureInfo) {
      pl->op = sess_op;
      pl->h264_pic = *h264_pic->pStdPictureInfo;
      if (h264_pic->sliceCount > 0 && h264_pic->pSliceOffsets) {
         if (h264_pic->sliceCount > hk_max_slices) {
            free(pl);
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            return;
         }
         pl->offsets = malloc(h264_pic->sliceCount * sizeof(uint32_t));
         if (!pl->offsets) {
            free(pl);
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            return;
         }
         memcpy(pl->offsets, h264_pic->pSliceOffsets,
                h264_pic->sliceCount * sizeof(uint32_t));
         pl->offset_count = h264_pic->sliceCount;
      }
   } else if (sess_op == VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR &&
              h265_pic && h265_pic->pStdPictureInfo) {
      pl->op = sess_op;
      pl->h265_pic = *h265_pic->pStdPictureInfo;
      if (h265_pic->sliceSegmentCount > 0 && h265_pic->pSliceSegmentOffsets) {
         if (h265_pic->sliceSegmentCount > hk_max_slices) {
            free(pl);
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            return;
         }
         pl->offsets = malloc(h265_pic->sliceSegmentCount * sizeof(uint32_t));
         if (!pl->offsets) {
            free(pl);
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            return;
         }
         memcpy(pl->offsets, h265_pic->pSliceSegmentOffsets,
                h265_pic->sliceSegmentCount * sizeof(uint32_t));
         pl->offset_count = h265_pic->sliceSegmentCount;
      }
   } else if (sess_op == VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR &&
              av1_pic && av1_pic->pStdPictureInfo) {
      pl->op = sess_op;
      pl->av1_pic = *av1_pic->pStdPictureInfo;
      memcpy(pl->av1_ref_name_slots, av1_pic->referenceNameSlotIndices,
             sizeof(pl->av1_ref_name_slots));
      pl->av1_frame_header_offset = av1_pic->frameHeaderOffset;
      if (av1_pic->pStdPictureInfo->pTileInfo) {
         const StdVideoAV1TileInfo *ti = av1_pic->pStdPictureInfo->pTileInfo;
         pl->av1_tile_info = *ti;
         if (ti->pMiColStarts) {
            unsigned n = MIN2((unsigned)ti->TileCols, V4L2_AV1_MAX_TILE_COLS);
            memcpy(pl->av1_mi_col_starts, ti->pMiColStarts, n * sizeof(uint16_t));
            pl->av1_tile_info.pMiColStarts = pl->av1_mi_col_starts;
         }
         if (ti->pMiRowStarts) {
            unsigned n = MIN2((unsigned)ti->TileRows, V4L2_AV1_MAX_TILE_ROWS);
            memcpy(pl->av1_mi_row_starts, ti->pMiRowStarts, n * sizeof(uint16_t));
            pl->av1_tile_info.pMiRowStarts = pl->av1_mi_row_starts;
         }
         if (ti->pWidthInSbsMinus1) {
            unsigned n = MIN2((unsigned)ti->TileCols, V4L2_AV1_MAX_TILE_COLS);
            memcpy(pl->av1_width_sbs, ti->pWidthInSbsMinus1, n * sizeof(uint16_t));
            pl->av1_tile_info.pWidthInSbsMinus1 = pl->av1_width_sbs;
         }
         if (ti->pHeightInSbsMinus1) {
            unsigned n = MIN2((unsigned)ti->TileRows, V4L2_AV1_MAX_TILE_ROWS);
            memcpy(pl->av1_height_sbs, ti->pHeightInSbsMinus1, n * sizeof(uint16_t));
            pl->av1_tile_info.pHeightInSbsMinus1 = pl->av1_height_sbs;
         }
         pl->av1_pic.pTileInfo = &pl->av1_tile_info;
      }
      if (av1_pic->pStdPictureInfo->pQuantization) {
         pl->av1_quant = *av1_pic->pStdPictureInfo->pQuantization;
         pl->av1_pic.pQuantization = &pl->av1_quant;
      }
      if (av1_pic->pStdPictureInfo->pSegmentation) {
         pl->av1_seg = *av1_pic->pStdPictureInfo->pSegmentation;
         pl->av1_pic.pSegmentation = &pl->av1_seg;
      }
      if (av1_pic->pStdPictureInfo->pLoopFilter) {
         pl->av1_lf = *av1_pic->pStdPictureInfo->pLoopFilter;
         pl->av1_pic.pLoopFilter = &pl->av1_lf;
      }
      if (av1_pic->pStdPictureInfo->pCDEF) {
         pl->av1_cdef = *av1_pic->pStdPictureInfo->pCDEF;
         pl->av1_pic.pCDEF = &pl->av1_cdef;
      }
      if (av1_pic->pStdPictureInfo->pLoopRestoration) {
         pl->av1_lr = *av1_pic->pStdPictureInfo->pLoopRestoration;
         pl->av1_pic.pLoopRestoration = &pl->av1_lr;
      }
      if (av1_pic->pStdPictureInfo->pGlobalMotion) {
         pl->av1_gm = *av1_pic->pStdPictureInfo->pGlobalMotion;
         pl->av1_pic.pGlobalMotion = &pl->av1_gm;
      }
      if (av1_pic->pStdPictureInfo->pFilmGrain) {
         pl->av1_fg = *av1_pic->pStdPictureInfo->pFilmGrain;
         pl->av1_pic.pFilmGrain = &pl->av1_fg;
      }
      if (av1_pic->tileCount > 0 && av1_pic->pTileOffsets && av1_pic->pTileSizes) {
         if (av1_pic->tileCount > hk_max_slices) {
            free(pl);
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            return;
         }
         pl->offsets = malloc(av1_pic->tileCount * sizeof(uint32_t));
         pl->sizes = malloc(av1_pic->tileCount * sizeof(uint32_t));
         if (!pl->offsets || !pl->sizes) {
            free(pl->offsets);
            free(pl->sizes);
            free(pl);
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            return;
         }
         memcpy(pl->offsets, av1_pic->pTileOffsets,
                av1_pic->tileCount * sizeof(uint32_t));
         memcpy(pl->sizes, av1_pic->pTileSizes,
                av1_pic->tileCount * sizeof(uint32_t));
         pl->offset_count = av1_pic->tileCount;
      }
   } else if (sess_op == VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR &&
              vp9_pic && vp9_pic->pStdPictureInfo) {
      pl->op = sess_op;
      pl->vp9_pic = *vp9_pic->pStdPictureInfo;
      memcpy(pl->vp9_ref_name_slots, vp9_pic->referenceNameSlotIndices,
             sizeof(pl->vp9_ref_name_slots));
      pl->vp9_uncompressed_header_offset = vp9_pic->uncompressedHeaderOffset;
      pl->vp9_compressed_header_offset = vp9_pic->compressedHeaderOffset;
      pl->vp9_tiles_offset = vp9_pic->tilesOffset;
      if (vp9_pic->pStdPictureInfo->pColorConfig) {
         pl->vp9_color = *vp9_pic->pStdPictureInfo->pColorConfig;
         pl->vp9_pic.pColorConfig = &pl->vp9_color;
      }
      if (vp9_pic->pStdPictureInfo->pLoopFilter) {
         pl->vp9_lf = *vp9_pic->pStdPictureInfo->pLoopFilter;
         pl->vp9_pic.pLoopFilter = &pl->vp9_lf;
      }
      if (vp9_pic->pStdPictureInfo->pSegmentation) {
         pl->vp9_seg = *vp9_pic->pStdPictureInfo->pSegmentation;
         pl->vp9_pic.pSegmentation = &pl->vp9_seg;
      }
   } else {
      mesa_loge("Borealis vkCmdDecodeVideoKHR: mismatched codec pNext for session op=0x%x",
                sess_op);
   }

   struct hk_video_cmd op = {
      .type = HK_VIDEO_CMD_DECODE,
      .decode = {
         .src_buffer = src_buffer,
         .src_offset = pDecodeInfo->srcBufferOffset,
         .src_range = pDecodeInfo->srcBufferRange,
         .dst_view = dst_view,
         .dst_image = dst_image,
         .dst_offset = pDecodeInfo->dstPictureResource.codedOffset,
         .dst_extent = pDecodeInfo->dstPictureResource.codedExtent,
         .dst_base_layer = hk_video_add_base_layer(
            pDecodeInfo->dstPictureResource.baseArrayLayer,
            dst_view ? dst_view->vk.base_array_layer : 0u),
         .setup_view = setup_view,
         .setup_image = setup_image,
         .setup_offset = setup_offset,
         .setup_extent = setup_extent,
         .setup_base_layer = setup_base_layer,
         .setup_slot = setup_slot,
         .payload = pl,
      },
   };
   if (cmd->video.active_query_pool &&
       cmd->video.active_query_pool->vk.query_type ==
          VK_QUERY_TYPE_RESULT_STATUS_ONLY_KHR &&
       cmd->video.active_query < cmd->video.active_query_pool->vk.query_count) {
      op.decode.query_pool = cmd->video.active_query_pool;
      op.decode.query_index = cmd->video.active_query;
      op.decode.query_count = 1u;
   }

   const VkVideoInlineQueryInfoKHR *inline_q =
      vk_find_struct_const(pDecodeInfo->pNext, VIDEO_INLINE_QUERY_INFO_KHR);
   if (inline_q && inline_q->queryPool != VK_NULL_HANDLE &&
       inline_q->queryCount > 0) {
      VK_FROM_HANDLE(hk_query_pool, qpool, inline_q->queryPool);
      if (qpool->vk.query_type == VK_QUERY_TYPE_RESULT_STATUS_ONLY_KHR &&
          inline_q->firstQuery < qpool->vk.query_count &&
          inline_q->queryCount <= qpool->vk.query_count - inline_q->firstQuery) {
         op.decode.query_pool = qpool;
         op.decode.query_index = inline_q->firstQuery;
         op.decode.query_count = inline_q->queryCount;
      } else {
         mesa_loge("Borealis vkCmdDecodeVideoKHR: invalid inline query (type=%u [%u, +%u) pool size %u)",
                   (unsigned)qpool->vk.query_type,
                   inline_q->firstQuery, inline_q->queryCount,
                   qpool->vk.query_count);
         op.decode.query_pool = NULL;
         op.decode.query_index = 0;
         op.decode.query_count = 0;
      }
   }

   if (!hk_video_push_cmd(cmd, &op)) {
      free(pl->offsets);
      free(pl->sizes);
      free(pl);
   }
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
   if (!pool || !hk_is_video_query_type(pool->vk.query_type))
      return;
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
   if (!pool || !hk_is_video_query_type(pool->vk.query_type))
      return;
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
   uint8_t *out = (uint8_t *)dst;
   if (is_64) {
      memcpy(out + (size_t)index * sizeof(uint64_t), &val, sizeof(val));
   } else {
      uint32_t v32 = (uint32_t)val;
      memcpy(out + (size_t)index * sizeof(uint32_t), &v32, sizeof(v32));
   }
}

bool
hk_video_query_read_cpu(const struct hk_query_pool *pool, uint32_t query,
                        void *dst, VkQueryResultFlags flags, bool available)
{
   if (!pool || !hk_is_video_query_type(pool->vk.query_type))
      return false;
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
   if (rc->has_h265_rc || rc->has_h264_rc) {
      if (rc->idr_period > 0)
         session->idr_period = rc->idr_period;
      if (rc->gop_frame_count > 0)
         session->gop_frame_count = rc->gop_frame_count;
   }
   if (rc->has_h265_layer || rc->has_h264_layer) {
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
   cfg->is_h264 =
      session->vk.op == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR;
   cfg->is_10bit = is_10bit;
   cfg->want_dmabuf = want_dmabuf;
   if (want_dmabuf && dmabuf_strides) {
      cfg->dmabuf_strides[0] = dmabuf_strides[0];
      cfg->dmabuf_strides[1] = dmabuf_strides[1];
   }

   if (cfg->is_h264) {
      switch (session->vk.h264.profile_idc) {
      case STD_VIDEO_H264_PROFILE_IDC_BASELINE:
         cfg->profile = V4L2_MPEG_VIDEO_H264_PROFILE_CONSTRAINED_BASELINE;
         break;
      case STD_VIDEO_H264_PROFILE_IDC_HIGH:
         cfg->profile = V4L2_MPEG_VIDEO_H264_PROFILE_HIGH;
         break;
      case STD_VIDEO_H264_PROFILE_IDC_MAIN:
      default:
         cfg->profile = V4L2_MPEG_VIDEO_H264_PROFILE_MAIN;
         break;
      }

      StdVideoH264LevelIdc std_level = session->h264_level_idc;
      if (op->encode.has_sps_id && params &&
          params->op == session->vk.op) {
         const StdVideoH264SequenceParameterSet *sps =
            vk_video_find_h264_enc_std_sps(params, op->encode.sps_id);
         if (sps)
            std_level = sps->level_idc;
      }
      if (std_level > caps->h264_max_level_idc)
         std_level = caps->h264_max_level_idc;
      cfg->level = hk_v4l2_h264_level_from_std(std_level);
   } else {
      cfg->profile =
         (session->vk.h265.profile_idc == STD_VIDEO_H265_PROFILE_IDC_MAIN_10 ||
          is_10bit)
            ? V4L2_MPEG_VIDEO_HEVC_PROFILE_MAIN_10
            : V4L2_MPEG_VIDEO_HEVC_PROFILE_MAIN;

      StdVideoH265LevelIdc std_level = session->level_idc;
      if (op->encode.has_sps_id && params &&
          params->op == session->vk.op) {
         const StdVideoH265SequenceParameterSet *sps =
            vk_video_find_h265_enc_std_sps(params, op->encode.sps_id);
         if (sps && sps->pProfileTierLevel)
            std_level = sps->pProfileTierLevel->general_level_idc;
      }
      if (std_level > caps->max_level_idc)
         std_level = caps->max_level_idc;
      cfg->level = hk_v4l2_h265_level_from_std(std_level);
   }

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
   const int32_t default_min_qp = cfg->is_h264 ? caps->h264_min_qp : caps->min_qp;
   const int32_t default_max_qp = cfg->is_h264 ? caps->h264_max_qp : caps->max_qp;
   cfg->min_qp = session->use_min_qp ? session->min_qp : default_min_qp;
   cfg->max_qp = session->use_max_qp ? session->max_qp : default_max_qp;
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
hk_video_img_fits(const struct hk_image *img, uint32_t layer,
                  VkOffset2D offset, uint32_t width, uint32_t height)
{
   if (!img)
      return true;
   if (layer >= img->vk.array_layers || offset.x < 0 || offset.y < 0)
      return false;
   if ((uint32_t)offset.x > img->vk.extent.width ||
       width > img->vk.extent.width - (uint32_t)offset.x ||
       (uint32_t)offset.y > img->vk.extent.height ||
       height > img->vk.extent.height - (uint32_t)offset.y)
      return false;
   return true;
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
   if (layer >= img->vk.array_layers)
      return false;
   const uint32_t ch = align(height, HK_V4L2_CODED_ALIGN);
   const uint32_t sample_bytes = is_10bit ? 2u : 1u;
   uint32_t strides[2] = { 0, 0 };
   uint32_t offsets[2] = { 0, 0 };
   uint32_t lengths[2] = { 0, 0 };
   struct agx_bo *bos[2] = { NULL, NULL };

   for (uint32_t p = 0; p < 2; p++) {
      const struct hk_image_plane *pl = &img->planes[p];
      if (pl->layout.tiling != AIL_TILING_LINEAR || pl->layout.compressed ||
          pl->layout.sample_count_sa != 1 || pl->ax03.enabled ||
          !pl->mem || !pl->mem->bo)
         return false;
      if (!(pl->mem->bo->flags & (AGX_BO_SHAREABLE | AGX_BO_SHARED)))
         return false;

      uint32_t stride = ail_get_linear_stride_B(&pl->layout, 0);
      uint32_t min_row = width * sample_bytes;
      if (stride < min_row || (stride % HK_V4L2_STRIDE_ALIGN) != 0)
         return false;

      const uint64_t mem_size = MIN2(pl->mem->bo->size, pl->mem->vk.size);
      const uint64_t layer_level_off =
         ail_get_layer_level_B(&pl->layout, layer, 0);
      if (pl->bo_offset_B > mem_size ||
          layer_level_off > mem_size - pl->bo_offset_B)
         return false;
      const uint64_t off = pl->bo_offset_B + layer_level_off;
      const uint64_t rows = p == 0 ? ch : ch / 2u;
      const uint64_t need = (uint64_t)stride * rows;
      if ((off % HK_V4L2_STRIDE_ALIGN) != 0 || off > UINT32_MAX ||
          mem_size > UINT32_MAX || need > mem_size - off)
         return false;

      strides[p] = stride;
      offsets[p] = (uint32_t)off;
      lengths[p] = (uint32_t)mem_size;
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
hk_video_prepare_cpu_plane(const struct hk_image_plane *pl,
                           uint32_t array_layers, uint32_t layer,
                           uint32_t off_x, uint32_t off_y, uint32_t width_el,
                           uint32_t height_el,
                           struct hk_v4l2_linear_plane *out_plane,
                           uint8_t **scratch_out)
{
   *scratch_out = NULL;
   if (!pl || !pl->mem || !width_el || !height_el || layer >= array_layers)
      return -EINVAL;
   if (pl->layout.sample_count_sa != 1 || pl->ax03.enabled ||
       pl->layout.compressed)
      return -EINVAL;

   const uint8_t *base = hk_device_memory_copy_map(pl->mem);
   if (!base)
      return -EFAULT;

   const uint32_t bpp = util_format_get_blocksize(pl->layout.format);
   if (bpp == 0 || width_el > UINT32_MAX / bpp)
      return -EINVAL;
   if (off_x > pl->layout.width_px || width_el > pl->layout.width_px - off_x ||
       off_y > pl->layout.height_px || height_el > pl->layout.height_px - off_y)
      return -EINVAL;

   const uint32_t row_bytes = width_el * bpp;
   const uint64_t mem_size =
      pl->mem->bo ? MIN2(pl->mem->bo->size, pl->mem->vk.size)
                  : pl->mem->vk.size;
   const uint64_t layer_level_off = ail_get_layer_level_B(&pl->layout, layer, 0);
   if (pl->bo_offset_B > mem_size || layer_level_off > mem_size - pl->bo_offset_B)
      return -EINVAL;
   const uint64_t layer_off = pl->bo_offset_B + layer_level_off;

   if (pl->layout.tiling == AIL_TILING_LINEAR) {
      const uint32_t stride = ail_get_linear_stride_B(&pl->layout, 0);
      const uint64_t x_off_b = (uint64_t)off_x * bpp;
      if (x_off_b > stride || row_bytes > stride - x_off_b)
         return -EINVAL;
      const uint64_t last_row_rel =
         (uint64_t)(off_y + height_el - 1u) * stride + x_off_b + row_bytes;
      if (last_row_rel > mem_size - layer_off)
         return -EINVAL;
      out_plane->data =
         base + layer_off + (uint64_t)off_y * stride + x_off_b;
      out_plane->stride = stride;
      out_plane->row_bytes = row_bytes;
      out_plane->rows = height_el;
      return 0;
   }

   if (!ail_is_level_twiddled_uncompressed(&pl->layout, 0))
      return -EINVAL;
   const uint64_t level_size = ail_get_level_size_B(&pl->layout, 0);
   if (level_size > mem_size - layer_off)
      return -EINVAL;

   /* Detile GPU-tiled source plane into a temporary linear buffer. */
   const uint32_t tmp_stride = align(row_bytes, HK_V4L2_STRIDE_ALIGN);
   if (tmp_stride == 0 || (uint64_t)tmp_stride * height_el > SIZE_MAX)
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

   if (!session || session->is_decode ||
       !op->encode.dst_buffer || !op->encode.src_image ||
       op->encode.src_image->plane_count < 2) {
      mesa_loge("Borealis video encode: missing/invalid session, destination buffer, or source image");
      goto write_query;
   }
   if (op->encode.op == 0 ||
       op->encode.op != (VkVideoCodecOperationFlagBitsKHR)session->vk.op) {
      mesa_loge("Borealis video encode: op mismatch (cmd=0x%x session=0x%x)",
                op->encode.op, session->vk.op);
      goto write_query;
   }
   if (params && (VkVideoCodecOperationFlagBitsKHR)params->op !=
                    (VkVideoCodecOperationFlagBitsKHR)session->vk.op) {
      mesa_loge("Borealis video encode: mismatched session parameters (params_op=0x%x session_op=0x%x)",
                (unsigned)params->op, (unsigned)session->vk.op);
      goto write_query;
   }

   struct hk_buffer *dst_buf = op->encode.dst_buffer;
   struct hk_image *src_img = op->encode.src_image;

   if (!dst_buf->bound_mem || op->encode.dst_offset > dst_buf->vk.size) {
      mesa_loge("Borealis video encode: invalid dst buffer binding/offset (off=%" PRIu64 " size=%" PRIu64 ")",
                op->encode.dst_offset, dst_buf->vk.size);
      goto write_query;
   }
   const uint64_t dst_mem_size =
      dst_buf->bound_mem->bo
         ? MIN2(dst_buf->bound_mem->bo->size, dst_buf->bound_mem->vk.size)
         : dst_buf->bound_mem->vk.size;
   if (dst_buf->bound_offset > dst_mem_size ||
       op->encode.dst_offset > dst_mem_size - dst_buf->bound_offset) {
      mesa_loge("Borealis video encode: dst offset exceeds backing memory (bound=%" PRIu64 " off=%" PRIu64 " mem=%" PRIu64 ")",
                dst_buf->bound_offset, op->encode.dst_offset, dst_mem_size);
      goto write_query;
   }

   uint8_t *dst_base = hk_device_memory_copy_map(dst_buf->bound_mem);
   if (!dst_base)
      goto write_query;

   const uint64_t avail_range =
      MIN2(dst_buf->vk.size - op->encode.dst_offset,
           dst_mem_size - dst_buf->bound_offset - op->encode.dst_offset);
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
   const bool is_h264 =
      session->vk.op == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR;
   const uint32_t min_w = is_h264 ? caps->h264_min_width : caps->min_width;
   const uint32_t min_h = is_h264 ? caps->h264_min_height : caps->min_height;
   const uint32_t max_w = is_h264 ? caps->h264_max_width : caps->max_width;
   const uint32_t max_h = is_h264 ? caps->h264_max_height : caps->max_height;
   if (width < min_w || height < min_h || width > max_w || height > max_h) {
      mesa_loge("Borealis video encode: extent %ux%u outside codec caps [%u..%u]x[%u..%u]",
                width, height, min_w, max_w, min_h, max_h);
      goto write_query;
   }
   if (!hk_video_img_fits(src_img, op->encode.base_array_layer,
                          op->encode.coded_offset, width, height)) {
      mesa_loge("Borealis video encode: source %ux%u at (%d,%d) layer %u does not fit src image",
                width, height, op->encode.coded_offset.x,
                op->encode.coded_offset.y, op->encode.base_array_layer);
      goto write_query;
   }

   const bool is_10bit =
      src_img->vk.format == VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
   const bool force_keyframe = op->encode.is_keyframe;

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
                                          src_img->vk.array_layers,
                                          op->encode.base_array_layer,
                                          off_x, off_y, width, height,
                                          &y_plane, &y_scratch);
         if (ret == 0) {
            ret = hk_video_prepare_cpu_plane(&src_img->planes[1],
                                             src_img->vk.array_layers,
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
   if (op->encode.query_pool && op->encode.query_count > 0 &&
       op->encode.query_index < op->encode.query_pool->vk.query_count &&
       op->encode.query_count <=
          op->encode.query_pool->vk.query_count - op->encode.query_index) {
      for (uint32_t i = 0; i < op->encode.query_count; i++) {
         hk_video_query_write_result(op->encode.query_pool,
                                     op->encode.query_index + i, 0,
                                     i == 0 ? bytes_written : 0, qstatus);
      }
   }
}

static void
hk_video_write_decoded_plane(const struct hk_image_plane *pl,
                             uint32_t array_layers, uint32_t layer,
                             uint32_t off_x, uint32_t off_y,
                             const uint8_t *src, uint32_t src_stride,
                             uint32_t row_bytes, uint32_t rows)
{
   if (!pl || !pl->mem || !src || !row_bytes || !rows ||
       row_bytes > src_stride || layer >= array_layers)
      return;
   if (pl->layout.sample_count_sa != 1 || pl->ax03.enabled ||
       pl->layout.compressed)
      return;
   uint8_t *base = hk_device_memory_copy_map(pl->mem);
   if (!base)
      return;

   const uint32_t bpp = util_format_get_blocksize(pl->layout.format);
   if (bpp == 0)
      return;
   const uint32_t width_el = row_bytes / bpp;
   if (width_el == 0 ||
       off_x > pl->layout.width_px || width_el > pl->layout.width_px - off_x ||
       off_y > pl->layout.height_px || rows > pl->layout.height_px - off_y)
      return;

   const uint64_t mem_size =
      pl->mem->bo ? MIN2(pl->mem->bo->size, pl->mem->vk.size)
                  : pl->mem->vk.size;
   const uint64_t layer_level_off = ail_get_layer_level_B(&pl->layout, layer, 0);
   if (pl->bo_offset_B > mem_size || layer_level_off > mem_size - pl->bo_offset_B)
      return;
   const uint64_t layer_off = pl->bo_offset_B + layer_level_off;

   if (pl->layout.tiling == AIL_TILING_LINEAR) {
      const uint32_t dst_stride = ail_get_linear_stride_B(&pl->layout, 0);
      const uint64_t x_off_b = (uint64_t)off_x * bpp;
      if (x_off_b >= dst_stride)
         return;
      const uint32_t copy_w = MIN2(row_bytes, dst_stride - (uint32_t)x_off_b);
      const uint64_t last_row_rel =
         (uint64_t)(off_y + rows - 1u) * dst_stride + x_off_b + copy_w;
      if (last_row_rel > mem_size - layer_off)
         return;
      uint8_t *dst =
         base + layer_off + (uint64_t)off_y * dst_stride + x_off_b;
      for (uint32_t y = 0; y < rows; y++) {
         memcpy(dst + (uint64_t)y * dst_stride,
                src + (uint64_t)y * src_stride, copy_w);
      }
      return;
   }

   if (!ail_is_level_twiddled_uncompressed(&pl->layout, 0))
      return;
   const uint64_t level_size = ail_get_level_size_B(&pl->layout, 0);
   if (level_size > mem_size - layer_off)
      return;

   ail_tile((void *)(base + layer_off), (void *)src, &pl->layout, 0,
            src_stride, off_x, off_y, width_el, rows);
}

static void
hk_video_write_decoded_image(struct hk_image *img, uint32_t layer,
                             VkOffset2D offset,
                             const struct hk_v4l2_dec_frame_out *frame)
{
   if (!img || img->plane_count < 2 || layer >= img->vk.array_layers)
      return;
   if (offset.x < 0 || offset.y < 0)
      return;
   uint32_t off_x = (uint32_t)offset.x;
   uint32_t off_y = (uint32_t)offset.y;
   hk_video_write_decoded_plane(&img->planes[0], img->vk.array_layers, layer,
                                off_x, off_y,
                                frame->y_data, frame->y_stride,
                                frame->y_row_bytes, frame->y_rows);
   hk_video_write_decoded_plane(&img->planes[1], img->vk.array_layers, layer,
                                off_x / 2u, off_y / 2u,
                                frame->uv_data, frame->uv_stride,
                                frame->uv_row_bytes, frame->uv_rows);
}

static const struct hk_v4l2_dec_codec_caps *
hk_video_decode_codec_caps(const struct hk_video_decode_caps *dcaps,
                           VkVideoCodecOperationFlagBitsKHR op)
{
   switch (op) {
   case VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR:
      return &dcaps->h264;
   case VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR:
      return &dcaps->hevc;
   case VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR:
      return &dcaps->av1;
   case VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR:
      return &dcaps->vp9;
   default:
      return NULL;
   }
}

static void
hk_video_exec_decode(struct hk_device *dev, struct hk_video_session *session,
                     const struct vk_video_session_parameters *params,
                     const struct hk_video_cmd *op)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   const struct hk_video_decode_caps *dcaps = &pdev->video_decode;
   const struct hk_video_decode_payload *pl = op->decode.payload;
   VkQueryResultStatusKHR qstatus = VK_QUERY_RESULT_STATUS_ERROR_KHR;

   if (!session || !session->is_decode || !pl || !op->decode.src_buffer) {
      mesa_loge("Borealis video decode: missing session, payload, or source buffer");
      goto write_query;
   }
   if (pl->op == 0 ||
       pl->op != (VkVideoCodecOperationFlagBitsKHR)session->vk.op) {
      mesa_loge("Borealis video decode: op mismatch (payload=0x%x session=0x%x)",
                pl->op, session->vk.op);
      goto write_query;
   }

   struct hk_buffer *src_buf = op->decode.src_buffer;
   if (!src_buf->bound_mem || op->decode.src_offset > src_buf->vk.size) {
      mesa_loge("Borealis video decode: invalid source buffer binding/offset (off=%" PRIu64 " size=%" PRIu64 ")",
                op->decode.src_offset, src_buf->vk.size);
      goto write_query;
   }
   const uint64_t src_mem_size =
      src_buf->bound_mem->bo
         ? MIN2(src_buf->bound_mem->bo->size, src_buf->bound_mem->vk.size)
         : src_buf->bound_mem->vk.size;
   if (src_buf->bound_offset > src_mem_size ||
       op->decode.src_offset > src_mem_size - src_buf->bound_offset) {
      mesa_loge("Borealis video decode: source offset exceeds backing memory (bound=%" PRIu64 " off=%" PRIu64 " mem=%" PRIu64 ")",
                src_buf->bound_offset, op->decode.src_offset, src_mem_size);
      goto write_query;
   }

   const uint8_t *src_base = hk_device_memory_copy_map(src_buf->bound_mem);
   if (!src_base) {
      mesa_loge("Borealis video decode: failed to map source buffer memory");
      goto write_query;
   }

   const uint64_t avail =
      MIN2(src_buf->vk.size - op->decode.src_offset,
           src_mem_size - src_buf->bound_offset - op->decode.src_offset);
   if (op->decode.src_range != VK_WHOLE_SIZE && op->decode.src_range > avail) {
      mesa_loge("Borealis video decode: source range %" PRIu64 " exceeds available %" PRIu64,
                op->decode.src_range, avail);
      goto write_query;
   }
   const size_t src_size = (size_t)MIN2(op->decode.src_range, avail);
   if (src_size == 0) {
      mesa_loge("Borealis video decode: empty source bitstream range");
      goto write_query;
   }
   const uint8_t *src_data =
      src_base + src_buf->bound_offset + op->decode.src_offset;

   struct hk_image *dst_img = op->decode.dst_image;
   const uint32_t width = op->decode.dst_extent.width
                             ? op->decode.dst_extent.width
                             : (dst_img ? dst_img->vk.extent.width : 0);
   const uint32_t height = op->decode.dst_extent.height
                              ? op->decode.dst_extent.height
                              : (dst_img ? dst_img->vk.extent.height : 0);
   if (!width || !height) {
      mesa_loge("Borealis video decode: zero target extent (%ux%u)",
                width, height);
      goto write_query;
   }
   if ((session->vk.max_coded.width && width > session->vk.max_coded.width) ||
       (session->vk.max_coded.height && height > session->vk.max_coded.height)) {
      mesa_loge("Borealis video decode: coded extent %ux%u exceeds session max_coded %ux%u",
                width, height,
                session->vk.max_coded.width, session->vk.max_coded.height);
      goto write_query;
   }
   const struct hk_v4l2_dec_codec_caps *ccaps =
      hk_video_decode_codec_caps(dcaps, pl->op);
   if (!ccaps || !ccaps->supported) {
      mesa_loge("Borealis video decode: unsupported codec op=0x%x", pl->op);
      goto write_query;
   }
   if ((ccaps->min_width && width < ccaps->min_width) ||
       (ccaps->min_height && height < ccaps->min_height) ||
       (ccaps->max_width && width > ccaps->max_width) ||
       (ccaps->max_height && height > ccaps->max_height)) {
      mesa_loge("Borealis video decode: extent %ux%u outside codec caps [%u..%u]x[%u..%u]",
                width, height, ccaps->min_width, ccaps->max_width,
                ccaps->min_height, ccaps->max_height);
      goto write_query;
   }
   if (!hk_video_img_fits(dst_img, op->decode.dst_base_layer,
                          op->decode.dst_offset, width, height)) {
      mesa_loge("Borealis video decode: target %ux%u at (%d,%d) layer %u does not fit dst image",
                width, height, op->decode.dst_offset.x, op->decode.dst_offset.y,
                op->decode.dst_base_layer);
      goto write_query;
   }
   const bool setup_distinct =
      op->decode.setup_image != NULL &&
      (op->decode.setup_image != dst_img ||
       op->decode.setup_base_layer != op->decode.dst_base_layer ||
       op->decode.setup_offset.x != op->decode.dst_offset.x ||
       op->decode.setup_offset.y != op->decode.dst_offset.y);
   if (setup_distinct &&
       !hk_video_img_fits(op->decode.setup_image,
                          op->decode.setup_base_layer,
                          op->decode.setup_offset, width, height)) {
      mesa_loge("Borealis video decode: target %ux%u at (%d,%d) layer %u does not fit setup image",
                width, height, op->decode.setup_offset.x, op->decode.setup_offset.y,
                op->decode.setup_base_layer);
      goto write_query;
   }
   if (pl->op != VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR &&
       (!params || (VkVideoCodecOperationFlagBitsKHR)params->op != pl->op)) {
      mesa_loge("Borealis video decode: invalid/mismatched session parameters for op=0x%x (params_op=0x%x)",
                pl->op, params ? (unsigned)params->op : 0u);
      goto write_query;
   }

   const bool is_10bit =
      session->vk.luma_bit_depth == VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR;
   const uint32_t max_dpb =
      session->vk.max_dpb_slots ? session->vk.max_dpb_slots : 16u;

   struct hk_v4l2_dec_frame_out frame;
   memset(&frame, 0, sizeof(frame));
   int ret = -ENOTSUP;

   simple_mtx_lock(&session->lock);
   switch (pl->op) {
   case VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR: {
      const StdVideoH264SequenceParameterSet *sps =
         vk_video_find_h264_dec_std_sps(params, pl->h264_pic.seq_parameter_set_id);
      const StdVideoH264PictureParameterSet *pps =
         vk_video_find_h264_dec_std_pps(params, pl->h264_pic.pic_parameter_set_id);
      StdVideoH264ScalingLists sm;
      if (sps && pps)
         vk_video_derive_h264_scaling_list(sps, pps, &sm);
      ret = hk_v4l2_dec_decode_h264(
         &session->v4l2_dec, dcaps, sps, pps, (sps && pps) ? &sm : NULL,
         &pl->h264_pic, pl->offsets, pl->offset_count,
         pl->ref_slots, pl->ref_slot_count, op->decode.setup_slot,
         width, height, is_10bit, max_dpb, src_data, src_size, &frame);
      break;
   }
   case VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR: {
      const StdVideoH265SequenceParameterSet *sps =
         vk_video_find_h265_dec_std_sps(params, pl->h265_pic.pps_seq_parameter_set_id);
      const StdVideoH265PictureParameterSet *pps =
         vk_video_find_h265_dec_std_pps(params, pl->h265_pic.pps_pic_parameter_set_id);
      const StdVideoH265ScalingLists *sm = NULL;
      if (sps && pps)
         vk_video_derive_h265_scaling_list(sps, pps, &sm);
      ret = hk_v4l2_dec_decode_hevc(
         &session->v4l2_dec, dcaps, sps, pps, sm,
         &pl->h265_pic, pl->offsets, pl->offset_count,
         pl->ref_slots, pl->ref_slot_count, op->decode.setup_slot,
         width, height, is_10bit, max_dpb, src_data, src_size, &frame);
      break;
   }
   case VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR: {
      const StdVideoAV1SequenceHeader *seq = &params->av1_dec.seq_hdr.base;
      const uint32_t seq_max_w = (uint32_t)seq->max_frame_width_minus_1 + 1u;
      const uint32_t seq_max_h = (uint32_t)seq->max_frame_height_minus_1 + 1u;
      if ((session->vk.max_coded.width && seq_max_w > session->vk.max_coded.width) ||
          (session->vk.max_coded.height && seq_max_h > session->vk.max_coded.height) ||
          (ccaps->max_width && seq_max_w > ccaps->max_width) ||
          (ccaps->max_height && seq_max_h > ccaps->max_height)) {
         mesa_loge("Borealis video decode: AV1 seq max_frame %ux%u exceeds limits",
                   seq_max_w, seq_max_h);
         ret = -EINVAL;
         break;
      }
      ret = hk_v4l2_dec_decode_av1(
         &session->v4l2_dec, dcaps, seq, &pl->av1_pic,
         pl->av1_ref_name_slots, pl->av1_frame_header_offset,
         pl->offsets, pl->sizes, pl->offset_count,
         pl->ref_slots, pl->ref_slot_count, op->decode.setup_slot,
         width, height, is_10bit, max_dpb, src_data, src_size, &frame);
      break;
   }
   case VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR:
      ret = hk_v4l2_dec_decode_vp9(
         &session->v4l2_dec, dcaps, &pl->vp9_pic,
         pl->vp9_ref_name_slots,
         pl->vp9_uncompressed_header_offset,
         pl->vp9_compressed_header_offset,
         pl->vp9_tiles_offset,
         pl->ref_slots, pl->ref_slot_count, op->decode.setup_slot,
         width, height, is_10bit, max_dpb, src_data, src_size, &frame);
      break;
   default:
      break;
   }

   /* Keep session->lock held until copyout/FGS finishes reading the mmap'd
    * V4L2 CAPTURE buffer pointers returned in `frame`. */
   if (ret == 0) {
      if (setup_distinct) {
         hk_video_write_decoded_image(op->decode.setup_image,
                                      op->decode.setup_base_layer,
                                      op->decode.setup_offset, &frame);
      }
      if (dst_img) {
         if (pl->op == VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR &&
             pl->av1_pic.flags.apply_grain && pl->av1_pic.pFilmGrain) {
            const size_t y_bytes = (size_t)frame.y_row_bytes * frame.y_rows;
            const size_t uv_bytes = (size_t)frame.uv_row_bytes * frame.uv_rows;
            uint8_t *y_tmp = malloc(y_bytes);
            uint8_t *uv_tmp = malloc(uv_bytes);
            if (y_tmp && uv_tmp) {
               hk_av1_apply_film_grain(pl->av1_pic.pFilmGrain,
                                       frame.width, frame.height,
                                       frame.is_10bit,
                                       frame.y_data, frame.y_stride,
                                       frame.uv_data, frame.uv_stride,
                                       y_tmp, frame.y_row_bytes,
                                       uv_tmp, frame.uv_row_bytes);
               struct hk_v4l2_dec_frame_out fgs_frame = frame;
               fgs_frame.y_data = y_tmp;
               fgs_frame.y_stride = frame.y_row_bytes;
               fgs_frame.uv_data = uv_tmp;
               fgs_frame.uv_stride = frame.uv_row_bytes;
               hk_video_write_decoded_image(dst_img, op->decode.dst_base_layer,
                                            op->decode.dst_offset, &fgs_frame);
            } else {
               hk_video_write_decoded_image(dst_img, op->decode.dst_base_layer,
                                            op->decode.dst_offset, &frame);
            }
            free(y_tmp);
            free(uv_tmp);
         } else {
            hk_video_write_decoded_image(dst_img, op->decode.dst_base_layer,
                                         op->decode.dst_offset, &frame);
         }
      }
      qstatus = VK_QUERY_RESULT_STATUS_COMPLETE_KHR;
   } else {
      mesa_loge("Borealis video decode op=0x%x failed: ret=%d", pl->op, ret);
   }
   simple_mtx_unlock(&session->lock);

write_query:
   if (op->decode.query_pool && op->decode.query_count > 0 &&
       op->decode.query_index < op->decode.query_pool->vk.query_count &&
       op->decode.query_count <=
          op->decode.query_pool->vk.query_count - op->decode.query_index) {
      for (uint32_t i = 0; i < op->decode.query_count; i++) {
         hk_video_query_write_result(op->decode.query_pool,
                                     op->decode.query_index + i, 0, 0, qstatus);
      }
   }
}

static void
hk_video_exec_copy_query(const struct hk_video_cmd *op)
{
   struct hk_query_pool *pool = op->copy_query.pool;
   struct hk_buffer *dst_buf = op->copy_query.dst_buffer;
   if (!pool || !hk_is_video_query_type(pool->vk.query_type) ||
       !dst_buf || !dst_buf->bound_mem)
      return;
   if (op->copy_query.first_query >= pool->vk.query_count ||
       op->copy_query.query_count == 0)
      return;

   const uint32_t count =
      MIN2(op->copy_query.query_count,
           pool->vk.query_count - op->copy_query.first_query);
   const uint64_t dst_mem_size =
      dst_buf->bound_mem->bo
         ? MIN2(dst_buf->bound_mem->bo->size, dst_buf->bound_mem->vk.size)
         : dst_buf->bound_mem->vk.size;
   if (dst_buf->bound_offset > dst_mem_size)
      return;
   const uint64_t avail_bytes =
      MIN2(dst_buf->vk.size, dst_mem_size - dst_buf->bound_offset);
   if (op->copy_query.dst_offset > avail_bytes)
      return;

   uint8_t *dst_base = hk_device_memory_copy_map(dst_buf->bound_mem);
   if (!dst_base)
      return;

   const uint32_t *avail = (const uint32_t *)hk_video_query_pool_map(pool);
   if (!avail)
      return;

   const uint64_t word_bytes =
      (op->copy_query.flags & VK_QUERY_RESULT_64_BIT) ? 8ull : 4ull;
   const uint32_t fb_count = hk_video_query_feedback_count(pool);
   const uint32_t extra =
      (op->copy_query.flags &
       (VK_QUERY_RESULT_WITH_STATUS_BIT_KHR |
        VK_QUERY_RESULT_WITH_AVAILABILITY_BIT))
         ? 1u
         : 0u;
   const uint64_t entry_bytes = (uint64_t)(fb_count + extra) * word_bytes;

   for (uint32_t i = 0; i < count; i++) {
      if (op->copy_query.stride != 0 &&
          (uint64_t)i >
             (avail_bytes - op->copy_query.dst_offset) / op->copy_query.stride)
         break;
      const uint64_t off =
         op->copy_query.dst_offset + (uint64_t)i * op->copy_query.stride;
      if (off > avail_bytes || entry_bytes > avail_bytes - off)
         break;

      const uint32_t q = op->copy_query.first_query + i;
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
         if (op->control.flags & VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR) {
            hk_v4l2_enc_reset(&session->v4l2);
            hk_v4l2_dec_reset(&session->v4l2_dec);
         }
         if (op->control.has_rc)
            hk_video_apply_rc_update(session, &op->control.rc);
         if (op->control.has_quality)
            session->quality_level = op->control.quality_level;
         simple_mtx_unlock(&session->lock);
         break;

      case HK_VIDEO_CMD_ENCODE:
         hk_video_exec_encode(dev, session, params, op);
         break;

      case HK_VIDEO_CMD_DECODE:
         hk_video_exec_decode(dev, session, params, op);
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
      /* A video submit worker must also notice device loss while waiting on
       * an external semaphore that may never signal. */
      res = vk_sync_wait_many_loss_polled(&dev->vk, submit->wait_count,
                                          submit->waits, VK_SYNC_WAIT_COMPLETE,
                                          UINT64_MAX);
      if (res != VK_SUCCESS)
         goto out;

      res = vk_device_check_status(&dev->vk);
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
