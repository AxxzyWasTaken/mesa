/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * G18G CDM launch batching: launches in a record window merge into one
 * CDM stream up to this cap; the stream seals with a strong flush tail
 * (see hk_cmd_buffer.c hk_g18_record_seal and hk_pack.h).
 *
 * Kept in a dedicated header so tests that cannot include hk_cmd_buffer.h
 * (the DRM-shim runtime tests link only libvulkan) can still derive
 * boundary sizes from it.
 */
#ifndef HK_AGX3D_BATCH_H
#define HK_AGX3D_BATCH_H

/* G18G: most dependent compute launches share one CDM stream (one
 * submit, one fence; hk_dispatch_g17g_native(), merge_control_streams(),
 * hk_pack_runs()).
 *
 * The cap was 64, set by llama-bench on a 7B model where decode
 * throughput stopped rising (7B Q4_0, -fa off -p 0 -n 32 -r 3, in
 * 07a390b08a9): 1.83 (batch 8), 2.76 (16), 3.14 (32), 3.44 (64), 3.43
 * (128) and 3.40 (256) tokens per second, with identical generated text
 * and no G18 failure lines. Prefill (pp512, pp2048 at -ub 512 and 2048)
 * did not regress at 64 in that measurement. The earlier ceiling of 8
 * (ba6b26abb75) came from a firmware stall above 9 launches per stream
 * on large flat grids (G18_RECOVERY_PB restart loop -> G18_APP_JOB_FAILED
 * EIO); it did not reproduce at batch 10 to 256 on decode or at 64 on
 * prefill, but its cause is not known.
 *
 * Newer measurement on M6 G18G B1 (kernel 7.3.0-m6-union+,
 * aurora-7.3.0-6) puts the knee at 256 for a smaller model: an 8-pair
 * interleaved ABBA on real Qwen3-4B-4bit decode (ctx 512, greedy, 128
 * tokens) gives 40.9 vs 36.3 tok/s median for batch 256 vs 64 (+12.8%,
 * every leg separated), 512 adds nothing (40.8), and greedy output-ids
 * sha256 is identical on every arm. The cdm_turnaround_vk probe shows
 * the same shape on synthetic dispatch: ~16.3 us/disp at 64 vs ~7.0 at
 * 256 (57% cut). Prefill does not regress at 256 either (ctx-512
 * 169.8 -> 170.6 tok/s, ctx-2048 110.1 -> 110.0 tok/s), and large flat
 * grids at 512 to 4096 workgroups per dispatch complete without
 * G18_RECOVERY_PB or G18_APP_JOB_FAILED lines in the kernel log
 * (receipts/2026-12-18-g18g-batch256-decode-abba.md).
 */
#define HK_AGX3D_BATCH_LAUNCHES 256u

#endif
