#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#define AGX3_RT_GEN1_AABB_SLOT 109u
#define AGX3B_RT_GEN1_COMPACT_AABB_SLOT 29u
bool agx3_rt_gen1_aabb_body_generate(uint8_t *out, size_t capacity, size_t *length);
bool agx3b_rt_gen1_compact_aabb_body_generate(uint8_t *out, size_t capacity, size_t *length);
void agx3_rt_gen1_aabb_constants(const uint8_t **data, size_t *length);
