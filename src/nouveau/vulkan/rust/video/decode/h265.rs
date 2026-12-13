// Copyright © 2024 Collabora, Ltd.
// SPDX-License-Identifier: MIT

//! H.265 / HEVC decode implementation for NVDEC.

use rustc_hash::{FxHashMap, FxHashSet};

use nv_push_rs::Push;
use nvidia_headers::classes::clc5b0::mthd as clc5b0;
use nvidia_headers::classes::clc7b0::mthd as clc7b0;

use crate::ffi;
use crate::ffi::{
    _nvdec_hevc_pic_s, nvk_cmd_buffer, nvk_image, nvk_image_view,
    StdVideoDecodeH265PictureInfo, StdVideoH265PictureParameterSet,
    StdVideoH265SequenceParameterSet, VkVideoBeginCodingInfoKHR,
    VkVideoReferenceSlotInfoKHR, VK_SUCCESS,
};
use crate::nvk_cmd_buffer_push;
use crate::util::vk_find_struct_const;
use crate::video::align_u32;
use crate::video::decode::VideoDecoder;
use crate::Result;

const CTU_SIZE: u32 = 64;
const MB_SIZE: u32 = 16;

// Tile size buffer: 0x900 bytes (1152 u16 entries).
// First entries store (col_width, row_height) pairs in CTBs; entries starting
// at 0x380 (byte offset 0x700) store cumulative tile column/row boundaries in
// 16-pixel units.
const TILE_SIZE_BUF_ENTRIES: usize = 0x900 / std::mem::size_of::<u16>();
const TILE_CUMULATIVE_OFFSET: usize = 0x380;

// ITU-T H.265 Table 7-6 default 8x8 scaling lists (up-right diagonal scan).
const DEFAULT_SCALING_LIST_8X8_INTRA: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 16, 17, 16, 17, 18, 17, 18, 18,
    17, 18, 21, 19, 20, 21, 20, 19, 21, 24, 22, 22, 24, 24, 22, 22, 24, 25, 25,
    27, 30, 27, 25, 25, 29, 31, 35, 35, 31, 29, 36, 41, 44, 41, 36, 47, 54, 54,
    47, 65, 70, 65, 88, 88, 115,
];

const DEFAULT_SCALING_LIST_8X8_INTER: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 18, 18, 18, 18,
    18, 18, 20, 20, 20, 20, 20, 20, 20, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25,
    25, 25, 25, 25, 25, 28, 28, 28, 28, 28, 28, 33, 33, 33, 33, 33, 41, 41, 41,
    41, 54, 54, 54, 71, 71, 91,
];

#[expect(clippy::as_conversions)]
fn i8_to_c_char(v: i8) -> std::ffi::c_char {
    v as std::ffi::c_char
}

#[repr(C)]
#[allow(non_snake_case)]
struct ScalingList {
    ScalingListDCCoeff16x16: [u8; 6],
    ScalingListDCCoeff32x32: [u8; 2],
    reserved0: [u8; 8],
    ScalingList4x4: [[u8; 16]; 6],
    ScalingList8x8: [[u8; 64]; 6],
    ScalingList16x16: [[u8; 64]; 6],
    ScalingList32x32: [[u8; 64]; 2],
}

impl ScalingList {
    fn transpose_4x4(src: [u8; 16]) -> [u8; 16] {
        let mut dst = [0u8; 16];
        for r in 0..4 {
            for c in 0..4 {
                dst[c * 4 + r] = src[r * 4 + c];
            }
        }
        dst
    }

    fn transpose_8x8(src: [u8; 64]) -> [u8; 64] {
        let mut dst = [0u8; 64];
        for r in 0..8 {
            for c in 0..8 {
                dst[c * 8 + r] = src[r * 8 + c];
            }
        }
        dst
    }

    fn default_hevc() -> Self {
        let intra = Self::transpose_8x8(DEFAULT_SCALING_LIST_8X8_INTRA);
        let inter = Self::transpose_8x8(DEFAULT_SCALING_LIST_8X8_INTER);
        Self {
            ScalingListDCCoeff16x16: [16; 6],
            ScalingListDCCoeff32x32: [16; 2],
            reserved0: [0; 8],
            ScalingList4x4: [[16; 16]; 6],
            ScalingList8x8: [intra, intra, intra, inter, inter, inter],
            ScalingList16x16: [intra, intra, intra, inter, inter, inter],
            ScalingList32x32: [intra, inter],
        }
    }

    fn from_vulkan_params(
        sps: &StdVideoH265SequenceParameterSet,
        pps: &StdVideoH265PictureParameterSet,
    ) -> Self {
        let sl_ptr = if pps.flags.pps_scaling_list_data_present_flag() != 0 {
            pps.pScalingLists
        } else if sps.flags.sps_scaling_list_data_present_flag() != 0 {
            sps.pScalingLists
        } else {
            std::ptr::null()
        };

        let Some(sl) = (unsafe { sl_ptr.as_ref() }) else {
            return Self::default_hevc();
        };

        let mut list = Self {
            ScalingListDCCoeff16x16: sl.ScalingListDCCoef16x16,
            ScalingListDCCoeff32x32: sl.ScalingListDCCoef32x32,
            reserved0: [0; 8],
            ScalingList4x4: [[0; 16]; 6],
            ScalingList8x8: [[0; 64]; 6],
            ScalingList16x16: [[0; 64]; 6],
            ScalingList32x32: [[0; 64]; 2],
        };

        for i in 0..6 {
            list.ScalingList4x4[i] = Self::transpose_4x4(sl.ScalingList4x4[i]);
            list.ScalingList8x8[i] = Self::transpose_8x8(sl.ScalingList8x8[i]);
            list.ScalingList16x16[i] =
                Self::transpose_8x8(sl.ScalingList16x16[i]);
        }
        for i in 0..2 {
            list.ScalingList32x32[i] =
                Self::transpose_8x8(sl.ScalingList32x32[i]);
        }

        list
    }
}

struct SessionBufferLayout {
    coloc_addr: u32,
    filter_addr: u32,
    intra_top_addr: Option<u32>,
    col_mv_size_256: u32,
    sao_offset_256: u32,
    bsd_offset_256: u32,
    flt_above_offset_256: u32,
    sao_above_offset_256: u32,
    slice_edge_offset_256: u32,
}

impl SessionBufferLayout {
    /// Compute buffer offsets matching `nvk_CreateVideoSessionKHR`.
    fn from_session(session: &ffi::nvk_video_session) -> Self {
        let aligned_w = u64::from(align_u32(session.vk.max_coded.width, CTU_SIZE));
        let aligned_h = u64::from(align_u32(session.vk.max_coded.height, CTU_SIZE));
        let col_mv_size = aligned_w * aligned_h / u64::from(MB_SIZE);

        let (a, b) = if aligned_w * aligned_h > 0x220000 {
            (aligned_w >> 5, aligned_h >> 5)
        } else {
            (aligned_w >> 4, aligned_h >> 4)
        };

        let align_256 = |v: u64| (v + 0xff) & !0xff;
        let filter_left_size = align_256(aligned_h * 0x260);
        let sao_left_size = align_256(aligned_h * 0x1300);
        let bsd_ctrl_size = align_256(aligned_h * 0x4c);
        let flt_above_size = align_256((b + a * b) * 0xb00);
        let sao_above_size = align_256(a * b * 0x300);

        let sao_offset_256 = u32::try_from(filter_left_size >> 8).unwrap();
        let bsd_offset_256 =
            sao_offset_256 + u32::try_from(sao_left_size >> 8).unwrap();
        let flt_above_offset_256 =
            bsd_offset_256 + u32::try_from(bsd_ctrl_size >> 8).unwrap();
        let sao_above_offset_256 =
            flt_above_offset_256 + u32::try_from(flt_above_size >> 8).unwrap();
        let slice_edge_offset_256 =
            sao_above_offset_256 + u32::try_from(sao_above_size >> 8).unwrap();

        let intra_top_addr = (session.mems[2].size_B > 0)
            .then(|| addr_hi(session.mems[2].addr));

        Self {
            coloc_addr: addr_hi(session.mems[0].addr),
            filter_addr: addr_hi(session.mems[1].addr),
            intra_top_addr,
            col_mv_size_256: u32::try_from(col_mv_size >> 8).unwrap(),
            sao_offset_256,
            bsd_offset_256,
            flt_above_offset_256,
            sao_above_offset_256,
            slice_edge_offset_256,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct GpuUploads {
    pic: u64,
    tile_sizes: u64,
    mbstatus: u64,
    scaling_list: u64,
}

unsafe fn upload_bytes(
    cmd: &mut nvk_cmd_buffer,
    data: Option<(*const u8, usize)>,
    size: u32,
) -> Result<u64> {
    let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    let mut addr = 0;
    unsafe {
        let res = ffi::nvk_cmd_buffer_upload_alloc(
            cmd, size, 256, &mut addr, &mut ptr,
        );
        if res != VK_SUCCESS {
            return Err(res);
        }
        if let Some((src, len)) = data {
            std::ptr::copy_nonoverlapping(src, ptr.cast::<u8>(), len);
        } else {
            std::ptr::write_bytes(ptr.cast::<u8>(), 0, usize::try_from(size).unwrap());
        }
    }
    Ok(addr)
}

fn upload_to_gpu(
    cmd: &mut nvk_cmd_buffer,
    nvh265: &_nvdec_hevc_pic_s,
    tile_sizes: &[u16; TILE_SIZE_BUF_ENTRIES],
    scaling_list: Option<&ScalingList>,
) -> Result<GpuUploads> {
    let pic_size: u32 = std::mem::size_of::<_nvdec_hevc_pic_s>()
        .try_into()
        .unwrap();
    let pic = unsafe {
        upload_bytes(
            cmd,
            Some((
                std::ptr::from_ref(nvh265).cast(),
                usize::try_from(pic_size).unwrap(),
            )),
            pic_size,
        )
    }?;

    let tile_size_bytes: u32 =
        std::mem::size_of_val(tile_sizes).try_into().unwrap();
    let tile_sizes = unsafe {
        upload_bytes(
            cmd,
            Some((
                tile_sizes.as_ptr().cast(),
                usize::try_from(tile_size_bytes).unwrap(),
            )),
            tile_size_bytes,
        )
    }?;

    let sl_size: u32 = std::mem::size_of::<ScalingList>().try_into().unwrap();
    let scaling_list = unsafe {
        upload_bytes(
            cmd,
            scaling_list.map(|sl| {
                (
                    std::ptr::from_ref(sl).cast(),
                    usize::try_from(sl_size).unwrap(),
                )
            }),
            sl_size,
        )
    }?;

    let mbstatus = unsafe { upload_bytes(cmd, None, 4096) }?;

    Ok(GpuUploads {
        pic,
        tile_sizes,
        mbstatus,
        scaling_list,
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct SlotKey {
    image_view: *const nvk_image_view,
    layer: u32,
    coded_offset: (i32, i32),
    coded_extent: (u32, u32),
}

fn slot_key(res: &ffi::VkVideoPictureResourceInfoKHR) -> SlotKey {
    let image_view =
        unsafe { ffi::nvk_image_view_from_handle(res.imageViewBinding) };
    SlotKey {
        image_view,
        layer: unsafe { (*image_view).vk.base_array_layer }
            + res.baseArrayLayer,
        coded_offset: (res.codedOffset.x, res.codedOffset.y),
        coded_extent: (res.codedExtent.width, res.codedExtent.height),
    }
}

fn addr_hi(addr: u64) -> u32 {
    assert!(addr & 0xff == 0, "address {addr:#x} is not 256B aligned");
    (addr >> 8).try_into().unwrap()
}

fn plane_layer_base(img: *mut nvk_image, plane: u8, layer: u32) -> u32 {
    let base = unsafe { ffi::nvk_image_base_address(img, plane) };
    let array_stride =
        unsafe { (*img).planes[usize::from(plane)].nil.array_stride_B };
    addr_hi(base + u64::from(layer) * array_stride)
}

#[derive(Debug, Default)]
struct FrameData {
    pic_idx: Option<u32>,
    slot_index: Option<i32>,
}

#[derive(Debug)]
pub(crate) struct Decoder {
    slots: FxHashMap<SlotKey, FrameData>,
    frame_num: u32,
    free_pic_slots: u32,
}

impl Default for Decoder {
    fn default() -> Self {
        Self {
            slots: FxHashMap::default(),
            frame_num: 0,
            free_pic_slots: 0xffff,
        }
    }
}

impl Decoder {
    fn get_ith_planned_slot(
        begin_info: &VkVideoBeginCodingInfoKHR,
        i: usize,
    ) -> (VkVideoReferenceSlotInfoKHR, Option<SlotKey>) {
        if i >= usize::try_from(begin_info.referenceSlotCount).unwrap() {
            panic!("Invalid reference slot index {i}");
        }

        let ref_slot = unsafe { *begin_info.pReferenceSlots.add(i) };
        let key = unsafe { ref_slot.pPictureResource.as_ref() }.map(slot_key);
        (ref_slot, key)
    }

    fn get_ith_slot_for_frame(
        frame_info: &ffi::VkVideoDecodeInfoKHR,
        i: usize,
    ) -> (VkVideoReferenceSlotInfoKHR, SlotKey) {
        if i >= usize::try_from(frame_info.referenceSlotCount).unwrap() {
            panic!("Invalid reference slot index {i}");
        }

        let ref_slot = unsafe { *frame_info.pReferenceSlots.add(i) };
        let key = slot_key(unsafe { &*ref_slot.pPictureResource });
        (ref_slot, key)
    }

    fn alloc_pic_slot(&mut self) -> u32 {
        assert!(self.free_pic_slots != 0, "No free HEVC DPB picture slots");
        let pic_idx = self.free_pic_slots.trailing_zeros();
        self.free_pic_slots &= !(1 << pic_idx);
        pic_idx
    }

    fn remove_invalid_slots(&mut self, begin_info: &VkVideoBeginCodingInfoKHR) {
        let slot_count =
            usize::try_from(begin_info.referenceSlotCount).unwrap();
        let mut keep =
            FxHashSet::with_capacity_and_hasher(slot_count, Default::default());

        for i in 0..slot_count {
            let (ref_slot, key) = Self::get_ith_planned_slot(begin_info, i);
            if ref_slot.slotIndex >= 0 {
                if let Some(key) = key {
                    keep.insert(key);
                    if let Some(fd) = self.slots.get_mut(&key) {
                        fd.slot_index = Some(ref_slot.slotIndex);
                    }
                }
            }
        }

        self.slots.retain(|key, _| keep.contains(key));

        // HEVC reference-capable DPB picture slots are 0..=15.
        self.free_pic_slots = 0xffff;
        for frame_slot in self.slots.values() {
            if let Some(pic_idx) = frame_slot.pic_idx {
                self.free_pic_slots &= !(1 << pic_idx);
            }
        }
    }

    fn get_or_alloc_pic_idx(&mut self, key: SlotKey, slot_index: i32) -> u32 {
        if let Some(fd) = self.slots.get_mut(&key) {
            fd.slot_index = Some(slot_index);
            if let Some(pic_idx) = fd.pic_idx {
                return pic_idx;
            }
        }

        let pic_idx = self.alloc_pic_slot();
        self.slots.insert(
            key,
            FrameData {
                pic_idx: Some(pic_idx),
                slot_index: Some(slot_index),
            },
        );
        pic_idx
    }

    fn fill_ref_list(
        slot_to_pic: &FxHashMap<i32, u8>,
        sets: &[&[u8; 8]],
        out: &mut [u8; 16],
    ) {
        let mut expanded = [0u8; 16];
        let mut count = 0usize;

        for set in sets {
            for &slot_idx in set.iter() {
                if slot_idx == 0xff {
                    break;
                }
                if let Some(&pic_idx) = slot_to_pic.get(&i32::from(slot_idx)) {
                    if count < 16 {
                        expanded[count] = pic_idx;
                        count += 1;
                    }
                }
            }
        }

        if count == 0 {
            return;
        }

        // Repeat the combined RPS entries to fill RefPicListTemp[0..16]
        // per HEVC spec section 8.3.4.
        for i in 0..16 {
            out[i] = expanded[i % count];
        }
    }

    fn compute_sizes_in_ctbs(
        sps: &StdVideoH265SequenceParameterSet,
    ) -> (u32, u32, u32) {
        let min_cb_log2 = u32::from(sps.log2_min_luma_coding_block_size_minus3) + 3;
        let ctb_log2 = min_cb_log2
            + u32::from(sps.log2_diff_max_min_luma_coding_block_size);
        let ctb_size = 1u32 << ctb_log2;

        let pic_width_in_ctbs = sps.pic_width_in_luma_samples.div_ceil(ctb_size);
        let pic_height_in_ctbs =
            sps.pic_height_in_luma_samples.div_ceil(ctb_size);

        (pic_width_in_ctbs, pic_height_in_ctbs, ctb_log2)
    }

    fn fill_tile_size_buffer(
        tile_sizes: &mut [u16; TILE_SIZE_BUF_ENTRIES],
        sps: &StdVideoH265SequenceParameterSet,
        pps: &StdVideoH265PictureParameterSet,
    ) {
        let (pic_width_in_ctbs, pic_height_in_ctbs, ctb_log2) =
            Self::compute_sizes_in_ctbs(sps);

        if pps.flags.tiles_enabled_flag() == 0 {
            tile_sizes[0] = u16::try_from(pic_width_in_ctbs).unwrap();
            tile_sizes[1] = u16::try_from(pic_height_in_ctbs).unwrap();
            return;
        }

        let num_col = usize::from(pps.num_tile_columns_minus1) + 1;
        let num_row = usize::from(pps.num_tile_rows_minus1) + 1;
        let num_col_u32 = u32::try_from(num_col).unwrap();
        let num_row_u32 = u32::try_from(num_row).unwrap();
        let shift = ctb_log2.saturating_sub(4);

        let mut col_widths = [0u16; 20];
        let mut row_heights = [0u16; 22];

        if pps.flags.uniform_spacing_flag() != 0 {
            for j in 0..num_col {
                let j32 = u32::try_from(j).unwrap();
                let w = (j32 + 1) * pic_width_in_ctbs / num_col_u32
                    - j32 * pic_width_in_ctbs / num_col_u32;
                col_widths[j] = u16::try_from(w).unwrap();
            }
            for i in 0..num_row {
                let i32_ = u32::try_from(i).unwrap();
                let h = (i32_ + 1) * pic_height_in_ctbs / num_row_u32
                    - i32_ * pic_height_in_ctbs / num_row_u32;
                row_heights[i] = u16::try_from(h).unwrap();
            }
        } else {
            let mut sum_w = 0u32;
            for j in 0..num_col.saturating_sub(1) {
                let w = u32::from(pps.column_width_minus1[j]) + 1;
                col_widths[j] = u16::try_from(w).unwrap();
                sum_w += w;
            }
            col_widths[num_col - 1] =
                u16::try_from(pic_width_in_ctbs.saturating_sub(sum_w)).unwrap();

            let mut sum_h = 0u32;
            for i in 0..num_row.saturating_sub(1) {
                let h = u32::from(pps.row_height_minus1[i]) + 1;
                row_heights[i] = u16::try_from(h).unwrap();
                sum_h += h;
            }
            row_heights[num_row - 1] =
                u16::try_from(pic_height_in_ctbs.saturating_sub(sum_h)).unwrap();
        }

        let mut idx = 0;
        for i in 0..num_row {
            for j in 0..num_col {
                tile_sizes[idx] = col_widths[j];
                tile_sizes[idx + 1] = row_heights[i];
                idx += 2;
            }
        }

        // Cumulative tile boundaries in 16-pixel units at offset 0x380.
        let mut cum_idx = TILE_CUMULATIVE_OFFSET;
        let mut sum = 0u32;
        for j in 0..num_col {
            sum += u32::from(col_widths[j]);
            tile_sizes[cum_idx] = u16::try_from(sum << shift).unwrap();
            cum_idx += 1;
        }
        sum = 0;
        for i in 0..num_row {
            sum += u32::from(row_heights[i]);
            tile_sizes[cum_idx] = u16::try_from(sum << shift).unwrap();
            cum_idx += 1;
        }
    }

    /// Compute the slice-header bit count NVDEC skips between
    /// `pic_output_flag` and `slice_temporal_mvp_enabled_flag` (HEVC 7.3.6.1).
    fn compute_sw_hdr_skip_len(
        sps: &StdVideoH265SequenceParameterSet,
        pps: &StdVideoH265PictureParameterSet,
        std_pic_info: &StdVideoDecodeH265PictureInfo,
    ) -> u16 {
        let mut skip = 0u16;

        if pps.flags.output_flag_present_flag() != 0 {
            skip += 1;
        }
        if sps.flags.separate_colour_plane_flag() != 0 {
            skip += 2;
        }

        if std_pic_info.flags.IdrPicFlag() == 0 {
            skip += u16::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4;
            skip += 1; // short_term_ref_pic_set_sps_flag

            if std_pic_info.flags.short_term_ref_pic_set_sps_flag() == 0 {
                skip += std_pic_info.NumBitsForSTRefPicSetInSlice;
            } else if sps.num_short_term_ref_pic_sets > 1 {
                let n = sps.num_short_term_ref_pic_sets;
                skip += u16::try_from(n.ilog2()).unwrap();
                if !n.is_power_of_two() {
                    skip += 1;
                }
            }

            // When long_term_ref_pics_present_flag is set and no LT refs are
            // active in the slice, num_long_term_sps (if present) and
            // num_long_term_pics are each ue(0) = 1 bit.
            if sps.flags.long_term_ref_pics_present_flag() != 0
                && std_pic_info.RefPicSetLtCurr[0] == 0xff
            {
                skip += 1;
                if sps.num_long_term_ref_pics_sps > 0 {
                    skip += 1;
                }
            }
        }

        skip
    }
}

impl VideoDecoder for Decoder {
    fn begin(
        &mut self,
        _cmd: &mut nvk_cmd_buffer,
        begin_info: &ffi::VkVideoBeginCodingInfoKHR,
    ) {
        self.remove_invalid_slots(begin_info);
    }

    fn decode(
        &mut self,
        cmd: &mut nvk_cmd_buffer,
        frame_info: &ffi::VkVideoDecodeInfoKHR,
    ) -> Result {
        let h265_pic_info = vk_find_struct_const!(
            frame_info.pNext,
            VIDEO_DECODE_H265_PICTURE_INFO,
            KHR
        );
        let std_pic_info = unsafe { *h265_pic_info.pStdPictureInfo };

        let mut sps_ptr: *const StdVideoH265SequenceParameterSet =
            std::ptr::null();
        let mut pps_ptr: *const StdVideoH265PictureParameterSet =
            std::ptr::null();
        unsafe {
            ffi::vk_video_get_h265_parameters(
                &(*cmd.state.video.vid).vk,
                cmd.state.video.params,
                frame_info,
                &h265_pic_info,
                &mut sps_ptr,
                &mut pps_ptr,
            );
        }
        let sps = unsafe { *sps_ptr };
        let pps = unsafe { *pps_ptr };

        let dst_key = slot_key(&frame_info.dstPictureResource);
        let dst_img_ptr =
            unsafe { (*dst_key.image_view).vk.image.cast::<nvk_image>() };
        let dst_img = unsafe { &*dst_img_ptr };
        let dst_luma = plane_layer_base(dst_img_ptr, 0, dst_key.layer);
        let dst_chroma = plane_layer_base(dst_img_ptr, 1, dst_key.layer);

        let session = unsafe { cmd.state.video.vid.as_ref().unwrap() };
        let layout = SessionBufferLayout::from_session(session);

        let mut nvh265 = _nvdec_hevc_pic_s::default();
        nvh265.stream_len = u32::try_from(frame_info.srcBufferRange).unwrap();
        // Watchdog timeout matching h264.rs so a corrupt stream cannot hang
        // the engine indefinitely.
        nvh265.gptimer_timeout_value = 81000000;

        nvh265.set_tileformat(1);
        let y_log2 = dst_img.planes[0].nil.levels[0].tiling.y_log2;
        nvh265.set_gob_height(y_log2.saturating_sub(1).into());
        nvh265.sw_start_code_e = 1;

        let bit_depth_luma = u32::from(sps.bit_depth_luma_minus8) + 8;
        let bit_depth_chroma = u32::from(sps.bit_depth_chroma_minus8) + 8;
        let output_mode: u8 = if bit_depth_luma >= 10 { 1 } else { 0 };
        nvh265.disp_output_mode = output_mode;

        nvh265.framestride[0] = dst_img.planes[0].nil.levels[0].row_stride_B;
        nvh265.framestride[1] = dst_img.planes[1].nil.levels[0].row_stride_B;
        if output_mode == 1 {
            nvh265.framestride[0] /= 2;
            nvh265.framestride[1] /= 2;
        }

        nvh265.colMvBuffersize = layout.col_mv_size_256;
        nvh265.HevcSaoBufferOffset = layout.sao_offset_256;
        nvh265.HevcBsdCtrlOffset = layout.bsd_offset_256;

        nvh265.pic_width_in_luma_samples =
            sps.pic_width_in_luma_samples.try_into().unwrap();
        nvh265.pic_height_in_luma_samples =
            sps.pic_height_in_luma_samples.try_into().unwrap();

        nvh265.set_chroma_format_idc(1);
        nvh265.set_bit_depth_luma(bit_depth_luma);
        nvh265.set_bit_depth_chroma(bit_depth_chroma);

        let log2_min_cb =
            u32::from(sps.log2_min_luma_coding_block_size_minus3) + 3;
        let log2_max_cb =
            log2_min_cb + u32::from(sps.log2_diff_max_min_luma_coding_block_size);
        let log2_min_tb =
            u32::from(sps.log2_min_luma_transform_block_size_minus2) + 2;
        let log2_max_tb = log2_min_tb
            + u32::from(sps.log2_diff_max_min_luma_transform_block_size);

        nvh265.set_log2_min_luma_coding_block_size(log2_min_cb);
        nvh265.set_log2_max_luma_coding_block_size(log2_max_cb);
        nvh265.set_log2_min_transform_block_size(log2_min_tb);
        nvh265.set_log2_max_transform_block_size(log2_max_tb);

        nvh265.set_max_transform_hierarchy_depth_inter(u32::from(
            sps.max_transform_hierarchy_depth_inter,
        ));
        nvh265.set_max_transform_hierarchy_depth_intra(u32::from(
            sps.max_transform_hierarchy_depth_intra,
        ));
        nvh265.set_scalingListEnable(sps.flags.scaling_list_enabled_flag());
        nvh265.set_amp_enable_flag(sps.flags.amp_enabled_flag());
        nvh265.set_sample_adaptive_offset_enabled_flag(
            sps.flags.sample_adaptive_offset_enabled_flag(),
        );
        nvh265.set_pcm_enabled_flag(sps.flags.pcm_enabled_flag());
        if sps.flags.pcm_enabled_flag() != 0 {
            nvh265.set_pcm_sample_bit_depth_luma(
                u32::from(sps.pcm_sample_bit_depth_luma_minus1) + 1,
            );
            nvh265.set_pcm_sample_bit_depth_chroma(
                u32::from(sps.pcm_sample_bit_depth_chroma_minus1) + 1,
            );
            let log2_min_pcm =
                u32::from(sps.log2_min_pcm_luma_coding_block_size_minus3) + 3;
            let log2_max_pcm = log2_min_pcm
                + u32::from(sps.log2_diff_max_min_pcm_luma_coding_block_size);
            nvh265.set_log2_min_pcm_luma_coding_block_size(log2_min_pcm);
            nvh265.set_log2_max_pcm_luma_coding_block_size(log2_max_pcm);
        }
        nvh265.set_pcm_loop_filter_disabled_flag(
            sps.flags.pcm_loop_filter_disabled_flag(),
        );
        nvh265.set_sps_temporal_mvp_enabled_flag(
            sps.flags.sps_temporal_mvp_enabled_flag(),
        );
        nvh265.set_strong_intra_smoothing_enabled_flag(
            sps.flags.strong_intra_smoothing_enabled_flag(),
        );

        nvh265.set_dependent_slice_segments_enabled_flag(
            pps.flags.dependent_slice_segments_enabled_flag(),
        );
        nvh265
            .set_output_flag_present_flag(pps.flags.output_flag_present_flag());
        nvh265.set_num_extra_slice_header_bits(u32::from(
            pps.num_extra_slice_header_bits,
        ));
        nvh265.set_sign_data_hiding_enabled_flag(
            pps.flags.sign_data_hiding_enabled_flag(),
        );
        nvh265.set_cabac_init_present_flag(pps.flags.cabac_init_present_flag());
        nvh265.set_num_ref_idx_l0_default_active(
            u32::from(pps.num_ref_idx_l0_default_active_minus1) + 1,
        );
        nvh265.set_num_ref_idx_l1_default_active(
            u32::from(pps.num_ref_idx_l1_default_active_minus1) + 1,
        );

        let init_qp = i32::from(pps.init_qp_minus26)
            + 26
            + i32::from(sps.bit_depth_luma_minus8) * 6;
        nvh265.set_init_qp(init_qp.try_into().unwrap());

        nvh265.set_constrained_intra_pred_flag(
            pps.flags.constrained_intra_pred_flag(),
        );
        nvh265.set_transform_skip_enabled_flag(
            pps.flags.transform_skip_enabled_flag(),
        );
        nvh265
            .set_cu_qp_delta_enabled_flag(pps.flags.cu_qp_delta_enabled_flag());
        nvh265
            .set_diff_cu_qp_delta_depth(u32::from(pps.diff_cu_qp_delta_depth));

        nvh265.pps_cb_qp_offset = i8_to_c_char(pps.pps_cb_qp_offset);
        nvh265.pps_cr_qp_offset = i8_to_c_char(pps.pps_cr_qp_offset);
        nvh265.pps_beta_offset = i8_to_c_char(pps.pps_beta_offset_div2 * 2);
        nvh265.pps_tc_offset = i8_to_c_char(pps.pps_tc_offset_div2 * 2);
        nvh265.set_pps_slice_chroma_qp_offsets_present_flag(
            pps.flags.pps_slice_chroma_qp_offsets_present_flag(),
        );
        nvh265.set_weighted_pred_flag(pps.flags.weighted_pred_flag());
        nvh265.set_weighted_bipred_flag(pps.flags.weighted_bipred_flag());
        nvh265.set_transquant_bypass_enabled_flag(
            pps.flags.transquant_bypass_enabled_flag(),
        );
        nvh265.set_tiles_enabled_flag(pps.flags.tiles_enabled_flag());
        nvh265.set_entropy_coding_sync_enabled_flag(
            pps.flags.entropy_coding_sync_enabled_flag(),
        );
        if pps.flags.tiles_enabled_flag() != 0 {
            nvh265.set_num_tile_columns(
                u32::from(pps.num_tile_columns_minus1) + 1,
            );
            nvh265.set_num_tile_rows(u32::from(pps.num_tile_rows_minus1) + 1);
            nvh265.set_loop_filter_across_tiles_enabled_flag(
                pps.flags.loop_filter_across_tiles_enabled_flag(),
            );
        }
        nvh265.set_loop_filter_across_slices_enabled_flag(
            pps.flags.pps_loop_filter_across_slices_enabled_flag(),
        );
        nvh265.set_deblocking_filter_control_present_flag(
            pps.flags.deblocking_filter_control_present_flag(),
        );
        nvh265.set_deblocking_filter_override_enabled_flag(
            pps.flags.deblocking_filter_override_enabled_flag(),
        );
        nvh265.set_pps_deblocking_filter_disabled_flag(
            pps.flags.pps_deblocking_filter_disabled_flag(),
        );
        nvh265.set_lists_modification_present_flag(
            pps.flags.lists_modification_present_flag(),
        );
        nvh265.set_log2_parallel_merge_level(
            u32::from(pps.log2_parallel_merge_level_minus2) + 2,
        );
        nvh265.set_slice_segment_header_extension_present_flag(
            pps.flags.slice_segment_header_extension_present_flag(),
        );

        nvh265.IDR_picture_flag =
            std_pic_info.flags.IdrPicFlag().try_into().unwrap();
        nvh265.RAP_picture_flag =
            std_pic_info.flags.IrapPicFlag().try_into().unwrap();
        // Disable dithering for native 8-bit/10-bit output.
        nvh265.pattern_id = 2;
        nvh265.sw_hdr_skip_length =
            Self::compute_sw_hdr_skip_len(&sps, &pps, &std_pic_info);

        nvh265.set_separate_colour_plane_flag(
            sps.flags.separate_colour_plane_flag(),
        );
        nvh265.set_log2_max_pic_order_cnt_lsb_minus4(u32::from(
            sps.log2_max_pic_order_cnt_lsb_minus4,
        ));
        nvh265.set_num_short_term_ref_pic_sets(u32::from(
            sps.num_short_term_ref_pic_sets,
        ));
        nvh265.set_num_long_term_ref_pics_sps(u32::from(
            sps.num_long_term_ref_pics_sps,
        ));
        nvh265.set_long_term_ref_pics_present_flag(
            sps.flags.long_term_ref_pics_present_flag(),
        );
        nvh265.set_num_delta_pocs_of_rps_idx(u32::from(
            std_pic_info.NumDeltaPocsOfRefRpsIdx,
        ));
        if std_pic_info.flags.short_term_ref_pic_set_sps_flag() == 0 {
            nvh265.num_bits_short_term_ref_pics_in_slice =
                u32::from(std_pic_info.NumBitsForSTRefPicSetInSlice);
        } else if sps.num_short_term_ref_pic_sets > 1 {
            let n = sps.num_short_term_ref_pic_sets;
            let mut bits = n.ilog2();
            if !n.is_power_of_two() {
                bits += 1;
            }
            nvh265.num_bits_short_term_ref_pics_in_slice = bits;
        }

        // v1 (NVDEC3+) extensions and filter-above / SAO-above offsets.
        nvh265.v1.set_error_recovery_start_pos(1);
        let ext = &mut nvh265.v1.hevc_main10_444_ext;
        ext.HevcFltAboveOffset = layout.flt_above_offset_256;
        ext.HevcSaoAboveOffset = layout.sao_above_offset_256;
        ext.set_transformSkipRotationEnableFlag(
            sps.flags.transform_skip_rotation_enabled_flag(),
        );
        ext.set_transformSkipContextEnableFlag(
            sps.flags.transform_skip_context_enabled_flag(),
        );
        ext.set_implicitRdpcmEnableFlag(
            sps.flags.implicit_rdpcm_enabled_flag(),
        );
        ext.set_explicitRdpcmEnableFlag(
            sps.flags.explicit_rdpcm_enabled_flag(),
        );
        ext.set_extendedPrecisionProcessingFlag(
            sps.flags.extended_precision_processing_flag(),
        );
        ext.set_intraSmoothingDisabledFlag(
            sps.flags.intra_smoothing_disabled_flag(),
        );
        ext.set_highPrecisionOffsetsEnableFlag(
            sps.flags.high_precision_offsets_enabled_flag(),
        );
        ext.set_fastRiceAdaptationEnableFlag(
            sps.flags.persistent_rice_adaptation_enabled_flag(),
        );
        ext.set_cabacBypassAlignmentEnableFlag(
            sps.flags.cabac_bypass_alignment_enabled_flag(),
        );
        ext.set_log2MaxTransformSkipSize(
            u32::from(pps.log2_max_transform_skip_block_size_minus2) + 2,
        );
        ext.set_crossComponentPredictionEnableFlag(
            pps.flags.cross_component_prediction_enabled_flag(),
        );
        ext.set_chromaQpAdjustmentEnableFlag(
            pps.flags.chroma_qp_offset_list_enabled_flag(),
        );
        ext.set_diffCuChromaQpAdjustmentDepth(u32::from(
            pps.diff_cu_chroma_qp_offset_depth,
        ));
        if pps.flags.chroma_qp_offset_list_enabled_flag() != 0 {
            ext.set_chromaQpAdjustmentTableSize(
                u32::from(pps.chroma_qp_offset_list_len_minus1) + 1,
            );
            for i in 0..6 {
                ext.cb_qp_adjustment[i] = i8_to_c_char(pps.cb_qp_offset_list[i]);
                ext.cr_qp_adjustment[i] = i8_to_c_char(pps.cr_qp_offset_list[i]);
            }
        }
        ext.set_log2SaoOffsetScaleLuma(u32::from(pps.log2_sao_offset_scale_luma));
        ext.set_log2SaoOffsetScaleChroma(u32::from(
            pps.log2_sao_offset_scale_chroma,
        ));

        // v3 slice edge offset.
        nvh265.v3.set_slice_ec_mv_type(1);
        nvh265
            .v3
            .set_slice_ec_slice_type(u32::from(nvh265.IDR_picture_flag));
        nvh265.v3.HevcSliceEdgeOffset = layout.slice_edge_offset_256;

        // Reference pictures and DPB slots.
        let mut luma_base = [0u32; 17];
        let mut chroma_base = [0u32; 17];
        let mut used_mask = 0u32;
        let mut slot_to_pic = FxHashMap::default();
        let mut scratch_luma = dst_luma;
        let mut scratch_chroma = dst_chroma;
        let mut scratch_diff_poc = 0i16;
        let mut has_scratch = false;

        let ref_count = usize::try_from(frame_info.referenceSlotCount).unwrap();
        for i in 0..ref_count {
            let (vk_ref_slot, key) = Self::get_ith_slot_for_frame(frame_info, i);
            let dpb_slot = vk_find_struct_const!(
                vk_ref_slot.pNext,
                VIDEO_DECODE_H265_DPB_SLOT_INFO,
                KHR
            );
            let vk_ref_info = unsafe { *dpb_slot.pStdReferenceInfo };
            let pic_idx = self.get_or_alloc_pic_idx(key, vk_ref_slot.slotIndex);
            let pic_usize = usize::try_from(pic_idx).unwrap();
            let pic_u8 = u8::try_from(pic_idx).unwrap();

            slot_to_pic.insert(vk_ref_slot.slotIndex, pic_u8);
            used_mask |= 1 << pic_idx;

            let diff_poc = (i64::from(std_pic_info.PicOrderCntVal)
                - i64::from(vk_ref_info.PicOrderCntVal))
                .clamp(-128, 127);
            let diff_poc_i16 = i16::try_from(diff_poc).unwrap();
            assert!(
                pic_usize < nvh265.RefDiffPicOrderCnts.len(),
                "HEVC reference picture slot {pic_usize} out of range 0..16"
            );
            nvh265.RefDiffPicOrderCnts[pic_usize] = diff_poc_i16;
            if vk_ref_info.flags.used_for_long_term_reference() != 0 {
                nvh265.longtermflag |= 1u16 << (15 - pic_usize);
            }

            let img =
                unsafe { (*key.image_view).vk.image.cast::<nvk_image>() };
            luma_base[pic_usize] = plane_layer_base(img, 0, key.layer);
            chroma_base[pic_usize] = plane_layer_base(img, 1, key.layer);

            if !has_scratch {
                scratch_luma = luma_base[pic_usize];
                scratch_chroma = chroma_base[pic_usize];
                scratch_diff_poc = diff_poc_i16;
                has_scratch = true;
            }
        }

        // Current picture slot.
        let cur_pic_idx = if let Some(setup_slot) =
            unsafe { frame_info.pSetupReferenceSlot.as_ref() }
        {
            if setup_slot.slotIndex >= 0 {
                let idx =
                    self.get_or_alloc_pic_idx(dst_key, setup_slot.slotIndex);
                slot_to_pic
                    .insert(setup_slot.slotIndex, u8::try_from(idx).unwrap());
                idx
            } else if self.free_pic_slots != 0 {
                self.free_pic_slots.trailing_zeros()
            } else {
                16
            }
        } else if self.free_pic_slots != 0 {
            self.free_pic_slots.trailing_zeros()
        } else {
            16
        };
        assert!(cur_pic_idx < 17, "Invalid HEVC current picture slot");
        let cur_usize = usize::try_from(cur_pic_idx).unwrap();
        used_mask |= 1 << cur_pic_idx;
        luma_base[cur_usize] = dst_luma;
        chroma_base[cur_usize] = dst_chroma;
        nvh265.curr_pic_idx = u8::try_from(cur_pic_idx).unwrap();

        // Point unused slots at a valid surface so NVDEC never faults on 0.
        for i in 0..17 {
            if (used_mask & (1 << i)) == 0 {
                luma_base[i] = scratch_luma;
                chroma_base[i] = scratch_chroma;
                if i < nvh265.RefDiffPicOrderCnts.len() {
                    nvh265.RefDiffPicOrderCnts[i] = scratch_diff_poc;
                }
            }
        }

        Self::fill_ref_list(
            &slot_to_pic,
            &[
                &std_pic_info.RefPicSetStCurrBefore,
                &std_pic_info.RefPicSetStCurrAfter,
                &std_pic_info.RefPicSetLtCurr,
            ],
            &mut nvh265.initreflistidxl0,
        );
        Self::fill_ref_list(
            &slot_to_pic,
            &[
                &std_pic_info.RefPicSetStCurrAfter,
                &std_pic_info.RefPicSetStCurrBefore,
                &std_pic_info.RefPicSetLtCurr,
            ],
            &mut nvh265.initreflistidxl1,
        );

        nvh265.num_ref_frames = u8::try_from(ref_count).unwrap();
        if pps.flags.pps_curr_pic_ref_enabled_flag() != 0 {
            nvh265.num_ref_frames += 1;
        }

        let mut tile_sizes = [0u16; TILE_SIZE_BUF_ENTRIES];
        Self::fill_tile_size_buffer(&mut tile_sizes, &sps, &pps);

        let scaling_list = (sps.flags.scaling_list_enabled_flag() != 0)
            .then(|| ScalingList::from_vulkan_params(&sps, &pps));

        let uploads =
            upload_to_gpu(cmd, &nvh265, &tile_sizes, scaling_list.as_ref())?;

        let src_buffer =
            unsafe { ffi::nvk_buffer_from_handle(frame_info.srcBuffer) };
        let src_address = unsafe {
            ffi::vk_buffer_address(
                &(*src_buffer).vk,
                frame_info.srcBufferOffset,
            )
        };

        let mut push = Push::new();

        push.push_mthd(clc5b0::SetApplicationId {
            id: clc5b0::SetApplicationIdId::Hevc,
        });

        push.push_mthd(clc5b0::SetControlParams {
            codec_type: clc5b0::SetControlParamsCodecType::Hevc,
            gptimer_on: 1,
            err_conceal_on: 1,
            mbtimer_on: 1,
            error_frm_idx: 0,
            ret_error: 0,
            ec_intra_frame_using_pslc: 0,
            all_intra_frame: 0,
            reserved: Default::default(),
        });

        push.push_mthd(clc5b0::SetPictureIndex {
            index: self.frame_num,
        });

        push.push_mthd(clc5b0::SetDrvPicSetupOffset {
            offset: addr_hi(uploads.pic),
        });

        push.push_mthd(clc5b0::SetInBufBaseOffset {
            offset: addr_hi(src_address),
        });

        push.push_mthd(clc5b0::SetNvdecStatusOffset {
            offset: addr_hi(uploads.mbstatus),
        });

        push.push_mthd(clc5b0::SetColocDataOffset {
            offset: layout.coloc_addr,
        });

        push.push_mthd(clc5b0::HevcSetFilterBufferOffset {
            offset: layout.filter_addr,
        });

        push.push_mthd(clc5b0::HevcSetTileSizesOffset {
            offset: addr_hi(uploads.tile_sizes),
        });

        push.push_mthd(clc5b0::HevcSetScalingListOffset {
            offset: addr_hi(uploads.scaling_list),
        });

        for (i, &offset) in luma_base.iter().enumerate() {
            push.push_array_mthd(i, clc5b0::SetPictureLumaOffset { offset });
        }

        for (i, &offset) in chroma_base.iter().enumerate() {
            push.push_array_mthd(i, clc5b0::SetPictureChromaOffset { offset });
        }

        if let Some(intra_top_addr) = layout.intra_top_addr {
            push.push_mthd(clc7b0::SetIntraTopBufOffset {
                offset: intra_top_addr,
            });
        }

        push.push_mthd(clc5b0::Execute {
            notify: clc5b0::ExecuteNotify::Disable,
            notify_on: clc5b0::ExecuteNotifyOn::End,
            awaken: clc5b0::ExecuteAwaken::Disable,
        });

        nvk_cmd_buffer_push(cmd, push);
        self.frame_num = self.frame_num.wrapping_add(1);

        Ok(())
    }
}
