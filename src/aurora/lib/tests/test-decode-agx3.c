/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <agx_pack.h>
#include "aurora/lib/decode.h"
#include "util/macros.h"

struct mock_region {
   uint64_t addr;
   const uint8_t *data;
   size_t size;
};

static struct mock_region mock_regions[4];
static unsigned mock_region_count;

static char captured_output[65536];
static size_t captured_len;

static void
reset_capture(void)
{
   captured_len = 0;
   captured_output[0] = '\0';
}

static size_t
mock_read_gpu_mem(uint64_t addr, size_t size, void *data)
{
   for (unsigned i = 0; i < mock_region_count; ++i) {
      const struct mock_region *r = &mock_regions[i];
      if (addr >= r->addr && addr < r->addr + r->size) {
         size_t off = (size_t)(addr - r->addr);
         size_t avail = r->size - off;
         size_t copy = size < avail ? size : avail;
         memcpy(data, r->data + off, copy);
         return copy;
      }
   }
   return 0;
}

static ssize_t
mock_stream_write(const char *buffer, size_t size)
{
   if (captured_len + size >= sizeof(captured_output))
      size = sizeof(captured_output) - 1 - captured_len;
   if (size) {
      memcpy(captured_output + captured_len, buffer, size);
      captured_len += size;
      captured_output[captured_len] = '\0';
   }
   return (ssize_t)size;
}

static void
put_le16(uint8_t *dst, uint16_t v)
{
   dst[0] = (uint8_t)(v & 0xffu);
   dst[1] = (uint8_t)(v >> 8);
}

static void
encode_agx3b_ldshdr(uint8_t out[10], uint64_t shader_va)
{
   assert((shader_va & 0x3fu) == 0);
   put_le16(out + 0, 0x0177u);
   put_le16(out + 2, (uint16_t)(((shader_va >> 6) & 0x1ffu) << 7));
   put_le16(out + 4, (uint16_t)((shader_va >> 15) & 0xffffu));
   put_le16(out + 6, (uint16_t)((shader_va >> 31) & 0xffffu));
   put_le16(out + 8, (uint16_t)((shader_va >> 47) & 0x1u));
}

static void
encode_agx3c_ldshdr(uint8_t out[10], uint64_t shader_va)
{
   assert((shader_va & 0x3fu) == 0);
   put_le16(out + 0, (uint16_t)(0x0007u | (((shader_va >> 6) & 0x3ffu) << 6)));
   put_le16(out + 2, 0x0e00u);
   put_le16(out + 4, 0x0000u);
   put_le16(out + 6, (uint16_t)((shader_va >> 16) & 0xffffu));
   put_le16(out + 8, (uint16_t)((shader_va >> 32) & 0xffffu));
}

static void
encode_agx3d_ldshdr(uint8_t out[10], uint64_t shader_va)
{
   assert((shader_va & 0x3fu) == 0);
   put_le16(out + 0, 0xd100u);
   put_le16(out + 2, (uint16_t)(((shader_va >> 6) & 0x3ffu) << 6));
   put_le16(out + 4, (uint16_t)((shader_va >> 16) & 0xffffu));
   put_le16(out + 6, (uint16_t)((shader_va >> 32) & 0xffffu));
   put_le16(out + 8, 0x0000u);
}

static void
run_agx3_case(uint32_t chip_id, enum agx_isa_encoding enc, uint64_t ioto_va,
              uint64_t shader_va, const char *expected_va_hex)
{
   uint8_t ioto_program[14] = {0};
   uint8_t shader_program[6] = {0};
   size_t ioto_len = 0;
   size_t shader_len = 0;

   switch (enc) {
   case AGX_ISA_ENCODING_AGX3B:
      encode_agx3b_ldshdr(ioto_program, shader_va);
      /* AGX3b canonical end: 0x0000000e */
      ioto_program[10] = 0x0e;
      ioto_len = 14;
      /* AGX3b nop_ep0 (0x0006) + end (0x0000000e) */
      shader_program[0] = 0x06;
      shader_program[2] = 0x0e;
      shader_len = 6;
      break;
   case AGX_ISA_ENCODING_AGX3C:
      encode_agx3c_ldshdr(ioto_program, shader_va);
      /* AGX3c canonical end: 0x0000000e */
      ioto_program[10] = 0x0e;
      ioto_len = 14;
      /* AGX3c nop_ep0 (0x0006) + end (0x0000000e) */
      shader_program[0] = 0x06;
      shader_program[2] = 0x0e;
      shader_len = 6;
      break;
   case AGX_ISA_ENCODING_AGX3D:
      encode_agx3d_ldshdr(ioto_program, shader_va);
      /* AGX3d end_ep0: 0x0408 */
      ioto_program[10] = 0x08;
      ioto_program[11] = 0x04;
      ioto_len = 12;
      /* AGX3d nop_ep0 (0x0008) + end_ep0 (0x0408) */
      shader_program[0] = 0x08;
      shader_program[1] = 0x00;
      shader_program[2] = 0x08;
      shader_program[3] = 0x04;
      shader_len = 4;
      break;
   default:
      UNREACHABLE("unexpected encoding");
   }

   mock_regions[0] = (struct mock_region){ioto_va, ioto_program, ioto_len};
   mock_regions[1] = (struct mock_region){shader_va, shader_program, shader_len};
   mock_region_count = 2;

   reset_capture();
   struct libagxdecode_config cfg = {
      .chip_id = chip_id,
      .read_gpu_mem = mock_read_gpu_mem,
      .stream_write = mock_stream_write,
   };
   libagxdecode_init(&cfg);
   libagxdecode_usc(NULL, ioto_va, "Ioto pipeline", false);
   libagxdecode_shutdown();

   if (!strstr(captured_output, "ldshdr") ||
       !strstr(captured_output, expected_va_hex) ||
       !strstr(captured_output, "nop") ||
       !strstr(captured_output, "end") ||
       strstr(captured_output, "<unknown instr>") != NULL ||
       strstr(captured_output, "Unknown or truncated") != NULL) {
      fprintf(stderr,
              "FAIL chip_id=0x%x enc=%d: unexpected decode output:\n%s\n",
              chip_id, (int)enc, captured_output);
      exit(1);
   }
}

static void
run_agx2_case(uint32_t chip_id)
{
   const uint64_t usc_va = 0x10000u;
   const uint64_t shader_va = 0x20000u;

   uint8_t usc_buf[AGX_USC_SHADER_LENGTH + AGX_USC_NO_PRESHADER_LENGTH + 4] = {0};
   agx_pack(usc_buf, USC_SHADER, cfg) {
      cfg.code = shader_va;
   }
   agx_pack(usc_buf + AGX_USC_SHADER_LENGTH, USC_NO_PRESHADER, cfg) {
   }

   /* AGX2 stop (0x0088) + trap (0x0008). */
   const uint8_t shader_buf[4] = {0x88, 0x00, 0x08, 0x00};

   mock_regions[0] = (struct mock_region){
      usc_va, usc_buf, AGX_USC_SHADER_LENGTH + AGX_USC_NO_PRESHADER_LENGTH};
   mock_regions[1] =
      (struct mock_region){shader_va, shader_buf, sizeof(shader_buf)};
   mock_region_count = 2;

   reset_capture();
   struct libagxdecode_config cfg = {
      .chip_id = chip_id,
      .read_gpu_mem = mock_read_gpu_mem,
      .stream_write = mock_stream_write,
   };
   libagxdecode_init(&cfg);
   libagxdecode_usc(NULL, usc_va, "USC pipeline", false);
   libagxdecode_shutdown();

   if (!strstr(captured_output, "Shader") ||
       !strstr(captured_output, "stop") ||
       strstr(captured_output, "Unknown") != NULL) {
      fprintf(stderr, "FAIL AGX2 chip_id=0x%x: unexpected decode output:\n%s\n",
              chip_id, captured_output);
      exit(1);
   }
}

int
main(void)
{
   /* AGX2: M1 / M1 Pro / M2 / M2 Max */
   const uint32_t agx2_chips[] = {0x8103, 0x6000, 0x8112, 0x6021};
   for (unsigned i = 0; i < ARRAY_SIZE(agx2_chips); ++i)
      run_agx2_case(agx2_chips[i]);

   /* AGX3B: M3 / M3 Pro / M3 Max (both bins) / M3 Ultra / M4 / M4 Pro / M4 Max / A18 Pro */
   const uint32_t agx3b_chips[] = {
      0x8122, 0x6030, 0x6031, 0x6034, 0x6032, 0x8132, 0x6040, 0x6041, 0x8140,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(agx3b_chips); ++i) {
      run_agx3_case(agx3b_chips[i], AGX_ISA_ENCODING_AGX3B, 0x100000000ULL,
                    0x1234560000ULL, "Shader (1234560000)");
   }

   /* AGX3C: M5 / M5 Pro / M5 Max / M5 Ultra */
   const uint32_t agx3c_chips[] = {0x8142, 0x6050, 0x6051, 0x6052};
   for (unsigned i = 0; i < ARRAY_SIZE(agx3c_chips); ++i) {
      run_agx3_case(agx3c_chips[i], AGX_ISA_ENCODING_AGX3C, 0x200000000ULL,
                    0x2468ac0000ULL, "Shader (2468ac0000)");
   }

   /* AGX3D: M6 */
   run_agx3_case(0x8152, AGX_ISA_ENCODING_AGX3D, 0x300000000ULL,
                 0x369cf00000ULL, "Shader (369cf00000)");

   printf("test-decode-agx3: OK\n");
   return 0;
}
