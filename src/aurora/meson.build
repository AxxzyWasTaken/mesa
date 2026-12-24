# Copyright 2018 Rob Clark
# Copyright 2019 Collabora, Ltd.
# SPDX-License-Identifier: MIT

# This is used only for the r/e tooling on macOS
dep_iokit = dependency('IOKit', required : false)

inc_asahi = include_directories([
   '.', 'layout', 'lib', 'genxml', 'compiler'
])

subdir('isa')

with_asahi_common = with_gallium_aurora or with_aurora_vk or \
                    with_tools.contains('aurora')

if with_asahi_common
   subdir('genxml')
   subdir('libagx')
   subdir('compiler')
   subdir('clc')
endif

if with_gallium_aurora or with_aurora_vk
   subdir('layout')
   subdir('lib')
elif dep_iokit.found()
   # Just build enough for libwrap.dylib
   if not with_asahi_common
      subdir('genxml')
   endif
   subdir('lib')
endif

if with_aurora_vk
   subdir('vulkan')
endif

if with_tools.contains('drm-shim')
  subdir('drm-shim')

  if with_aurora_vk and with_tests and meson.can_run_host_binaries()
    dual_source_glslang = find_program('glslangValidator', required : false)
    if dual_source_glslang.found()
      test(
        'hk_dual_source_gpl',
        prog_python,
        args : [
          files('vulkan/tests/run-dual-source-gpl.py'),
          hk_dual_source_gpl_test, libvulkan_aurora, libasahi_noop_drm_shim,
          dual_source_glslang.full_path(),
        ],
        suite : ['asahi'],
      )
    endif
  endif
endif

if with_tools.contains('drm-shim') and with_aurora_vk and with_tests
  # AGX import records on a device of each chip they are made for.
  foreach chip : ['g15s', 'g16g', 'g17p', 'g17s']
    test(
      'hk-' + chip + '-agx-import',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_agx_import_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Submit packing while memory may get a second GPU address: compute command
  # buffers still become one command, whose barriers do not depend on whether an
  # alias existed when it was built.
  foreach chip : ['g15s', 'g16g', 'g17p']
    test(
      'hk-' + chip + '-pack-alias',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_pack_alias_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
      timeout : 120,
    )
  endforeach

  # An event is set for the host once the data of the renders and the compute
  # commands ahead of it is in memory.
  foreach chip : ['g13g', 'g15s', 'g16g', 'g17p', 'g17s', 'g17s-kernel', 'g17d',
                  'g18g']
    test(
      'hk-' + chip + '-event-final',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_event_final_device_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach
  test(
    'hk-g17p-queues-event-final',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim, hk_event_final_device_test,
    ],
    env : [
      'ASAHI_SHIM_CHIP=g17p', 'ASAHI_SHIM_INDEPENDENT_QUEUES=1',
      'MESA_SHADER_CACHE_DISABLE=true',
    ],
    suite : ['asahi'],
  )

  # The flush before a query's availability and an event, which the host polls
  # while the submission runs, has memory scope where the chip has it.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'hk-' + chip + '-query-publish',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_query_publish_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Uploads that a chain of barriers orders stay in one compute stream.
  foreach chip : ['g15s', 'g16g', 'g17p', 'g17s', 'g17d']
    test(
      'hk-' + chip + '-upload-chain',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_upload_chain_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Dispatching queued tiled uploads keeps the state of the meta operation that
  # is being recorded.
  foreach chip : ['g15s', 'g16g', 'g17p', 'g17s', 'g17d']
    test(
      'hk-' + chip + '-tiled-batch-drain',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_tiled_batch_drain_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Uploads to different images share a launch across the layout transitions
  # that streaming records between them, on the chips that queue uploads.
  foreach chip : ['g15g', 'g15s', 'g16g', 'g17p', 'g17s', 'g17d']
    test(
      'hk-' + chip + '-streaming-upload',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_streaming_upload_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Without soft faults, a zero guard page follows the memory of a sparse buffer.
  foreach chip : ['g13g', 'g15s', 'g16g', 'g17p', 'g17s']
    test(
      'hk-' + chip + '-sparse-guard',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_sparse_guard_device_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_MESA_DEBUG=nosoft',
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  # Transfers targeting sparse residency buffers must guard stores to unbound
  # pages or flush unmapped lines through the MMU so soft-fault single-VA reads
  # never hit stale dirty cache lines.
  foreach chip : ['g15s', 'g16g', 'g17p', 'g17s', 'g17d', 'g18g']
    test(
      'hk-' + chip + '-sparse-transfer-dest',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_sparse_transfer_dest_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Buffer copies, fills and updates run beside the launch before them unless a
  # barrier or the bytes they share order the two.
  foreach chip : ['g15g', 'g15s', 'g16g', 'g17p', 'g17s', 'g17d', 'g18g']
    test(
      'hk-' + chip + '-xfer-overlap',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_xfer_overlap_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Full-screen passes in one compute stream: a barrier from color attachment
  # output orders what an earlier pass samples before a later pass writes it.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s']
    test(
      'hk-' + chip + '-fs2cs-order',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_fs2cs_order_device_test,
      ],
      # The statistics name why a pass stayed a render.
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'HK_FS2CS_STATS=true',
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  # Full-screen passes with untouched depth/stencil attachments admitted to
  # FS2CS, refusal paths, RAW/WAR ordering, and contrasting workloads.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g17d', 'g18g']
    test(
      'hk-' + chip + '-fs2cs-ds',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_fs2cs_ds_device_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'HK_FS2CS_STATS=true',
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  # The scissor of a draw in a viewport with an edge between two pixels.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'hk-' + chip + '-viewport-edge',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_viewport_edge_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # A point size only in the vertices of points.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'hk-' + chip + '-point-twin',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_point_twin_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # The line width of lines and of triangles drawn as lines, and the size of the
  # corners of triangles drawn as points.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g17d', 'g18g']
    test(
      'hk-' + chip + '-line-width',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_line_width_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Geometry and tessellation shaders that make points, lines or triangles. Only
  # M1 and M2 have to be told when this changes; the packers of the other chips
  # compare the type itself.
  foreach chip : ['g13g', 'g14g']
    test(
      'hk-' + chip + '-object-type',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_object_type_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Full-screen passes recorded in a secondary command buffer, as DXVK does.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'hk-' + chip + '-fs2cs-secondary',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_fs2cs_secondary_device_test,
      ],
      # The test reads the statistics.
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'HK_FS2CS_STATS=true',
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  # AGX3B 2-MRT compressed block-store FS2CS (dual-compressed, mixed, and refusals).
  foreach chip : ['g15g', 'g16g', 'g17p', 'g17s', 'g18g']
    test(
      'hk-' + chip + '-fs2cs-2mrt-blockstore',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_fs2cs_2mrt_blockstore_device_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'HK_FS2CS_STATS=true',
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  # G15 on 27.2 firmware (COMPUTE_TI_SPILL_LAUNCH) enables compute CProg
  # preambles and unlocks 2-MRT compressed block-store FS2CS.
  foreach chip : ['g15g', 'g15s']
    test(
      'hk-' + chip + '-spill-fs2cs-2mrt-blockstore',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_fs2cs_2mrt_blockstore_device_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_SHIM_G15_TI_SPILL_LAUNCH=1',
        'HK_FS2CS_STATS=true',
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  # AGX3B >48-GPR rolled-loop 1-RT compressed block-store FS2CS across chips.
  foreach chip : ['g15g', 'g16g', 't6041', 'g17p', 'g17s']
    test(
      'hk-' + chip + '-fs2cs-rolled-blockstore',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_fs2cs_rolled_blockstore_device_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'HK_FS2CS_STATS=true',
        # M5 renders blended quads this small unless told not to.
        'HK_FS2CS_TINY_QUADS=true',
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  # G15 on 27.2 firmware (COMPUTE_TI_SPILL_LAUNCH) enables compute CProg
  # preambles and unlocks >48-GPR rolled-loop compressed block-store FS2CS.
  foreach chip : ['g15g', 'g15s']
    test(
      'hk-' + chip + '-spill-fs2cs-rolled-blockstore',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_fs2cs_rolled_blockstore_device_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_SHIM_G15_TI_SPILL_LAUNCH=1',
        'HK_FS2CS_STATS=true',
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  # A render pass object that only reads an input attachment waits for the render
  # that drew it.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'hk-' + chip + '-input-attachment-wait',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_input_attachment_wait_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # A render pass object that clears an attachment waits for an earlier render
  # that samples it: the transition of the attachment comes without a barrier.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'hk-' + chip + '-render-pass-clear-order',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_render_pass_clear_order_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # What a render's shaders stored is flushed before memory with a second GPU
  # address is used again, where a flush reaches it.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'hk-' + chip + '-render-stores',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_render_stores_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # A barrier for shader memory at the start of a resumed render pass keeps the
  # part before it out of its render.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'hk-' + chip + '-resumed-pass-barrier',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_resumed_pass_barrier_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # A pass that resolves in the tile resolves every tile, also those without
  # geometry after a partial render.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'hk-' + chip + '-tile-resolve',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_tile_resolve_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # The tile-memory program of a fragment shader reads its PerVertexKHR inputs
  # like the normal program does.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'hk-' + chip + '-local-read-per-vertex',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_local_read_per_vertex_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Render passes do not load what a layout transition discarded, and wait for
  # what they waited for before. The frame anatomy records what each tile
  # program loads and stores.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s']
    test(
      'hk-' + chip + '-undef-load',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_undef_load_device_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'HK_FRAME_ANATOMY=/dev/null',
        'HK_FRAME_ANATOMY_NOTES=0',
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
      timeout : 120,
    )
  endforeach

  # Records the passes of the program that checks on a Mac what survives if the
  # hardware or the driver splits a pass. The shim's G18G takes no submissions.
  foreach chip : ['g13g', 'g15s', 'g16g', 'g16s', 'g17p', 'g17s']
    foreach split, split_args : {'hardware-split' : [],
                                 'driver-split' : ['--driver-split']}
      test(
        'hk-' + chip + '-' + split,
        prog_python,
        args : [
          files('../gallium/drivers/aurora/tests/run-shim.py'),
          libasahi_noop_drm_shim, hk_vulkan_hardware_split, '--shim',
          split_args,
        ],
        env : [
          'ASAHI_SHIM_CHIP=' + chip,
          'MESA_SHADER_CACHE_DISABLE=true',
          'VK_DRIVER_FILES=' + _dev_icd.full_path(),
        ],
        depends : [_dev_icd, libvulkan_aurora],
        suite : ['asahi'],
        timeout : 120,
      )
    endforeach
  endforeach

  # What a render pass clears but doesn't store survives a split of the pass.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g16s', 'g17p',
                  'g17s', 'g18g']
    test(
      'hk-' + chip + '-split-clear',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_split_clear_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # On M5 and M6 renders make the clears of compressed images.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g16s', 'g17p',
                  'g17s', 'g18g']
    test(
      'hk-' + chip + '-clear-image',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_clear_image_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Array views of linear images can be stored to across AGX2, Gen9 and Gen10.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g16s', 'g17p',
                  'g17g-compile-only', 'g17s', 'g17d', 'g18g', 't6041']
    test(
      'hk-' + chip + '-linear-array-view',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_linear_array_view_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Buffer markers between render passes neither split renders nor get lost.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g16s', 'g17p',
                  'g17s', 'g18g']
    test(
      'hk-' + chip + '-marker-batch',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_marker_batch_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # A clear in one command buffer and a pass that loads the image in the next.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g16s', 'g17p',
                  'g17s', 'g18g']
    test(
      'hk-' + chip + '-cclear',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_cclear_device_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'HK_FRAME_ANATOMY=/dev/null',
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  # A pass that clears several depth layers, and passes that load one each.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g16s', 'g17p',
                  'g17s', 'g18g']
    test(
      'hk-' + chip + '-layered-zclear',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_layered_zclear_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # A draw that stores to memory and splits its render pass: the render it lands
  # in counts as one that wrote memory.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'hk-' + chip + '-split-draw-stores',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_split_draw_stores_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # A draw that reads what its pass cleared, as an input attachment and without
  # a barrier, gets the clear.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'hk-' + chip + '-read-cleared-input',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_read_cleared_input_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # A draw that reads what an earlier pass left, as an input attachment, gets it
  # although the driver can run both passes in the same tiles.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'hk-' + chip + '-read-merged-input',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_read_merged_input_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # A draw that samples what its pass cleared, in a feedback loop and after a
  # barrier, gets the clear.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'hk-' + chip + '-feedback-loop-clear',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_feedback_loop_clear_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Acceleration structure builds share a batch across a barrier unless their
  # memory can have a second address. Both native builders; only the aurora
  # interface of the shim takes host pointers.
  foreach chip : ['g15s', 'g16g-rt', 'g17p', 'g17s', 'aurora']
    test(
      'hk-' + chip + '-as-batch-memory',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_as_batch_memory_test,
      ],
      env : [
        chip == 'aurora' ? 'ASAHI_SHIM_AURORA=1' : 'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_SHIM_RENDER_RAY_QUERY=1',
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
      timeout : 120,
    )
  endforeach

  # A compute stream starts with a flush for the host's writes while earlier work
  # may still run, on the chips that need it.
  foreach chip : ['g13g', 'g13x', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p',
                  'g17s', 'g17d', 'g18g']
    test(
      'hk-' + chip + '-host-write-flush',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_host_write_flush_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Multi-usage HOST_VISIBLE | HOST_COHERENT readback buffers strip timestamp
  # query copies to host_qcopy, guard same-submit and cross-submit GPU/BDA
  # hazards, force head host-write flush on conflicts, and stickily demote
  # conflicting slabs.
  foreach chip : ['g16g', 't6041', 'g17p', 'g17s-kernel']
    test(
      'hk-' + chip + '-host-qcopy-readback',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_host_qcopy_readback_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Shaders whose Tier 1 compile was cancelled at exit get it from the next run.
  if with_shader_cache
    foreach chip : ['g13g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s', 'g18g']
      test(
        'hk-' + chip + '-tier1-recovery',
        prog_python,
        args : [
          files('../gallium/drivers/aurora/tests/run-shim.py'),
          libasahi_noop_drm_shim, hk_tier1_recovery_test,
        ],
        env : ['ASAHI_SHIM_CHIP=' + chip],
        suite : ['asahi'],
        timeout : 120,
      )
    endforeach
  endif

  # Lazy compilation of first_fan_variant on AGX3 and AGX2 invariance.
  foreach chip : ['g13g', 'g16g', 'g17p', 'g17s', 'g18g']
    test(
      'hk-' + chip + '-lazy-first-fan',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_lazy_first_fan_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip],
      suite : ['asahi'],
    )
  endforeach

  # Descriptors written on the GPU are flushed before a dispatch fetches them,
  # also when the barriers in between go through graphics stages, and also where
  # ordering records have memory scope (g17d).
  foreach chip : ['g15s', 'g16g', 'g17p', 'g17s', 'g17d']
    test(
      'hk-' + chip + '-descriptor-chain',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_descriptor_chain_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # A dependency on ALL_GRAPHICS orders indirect and predicated dispatches: they
  # read their parameters in stages it includes. It orders no other dispatch.
  foreach chip : ['g13g', 'g14g', 'g15s', 'g16g', 'g17p', 'g17s', 'g17d']
    test(
      'hk-' + chip + '-indirect-barrier',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_indirect_barrier_device_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_SHIM_RENDER_RAY_QUERY=1',
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  # Generated commands record the draws and dispatches they stand for, with the
  # state their tokens set.
  foreach chip : ['g13g', 'g14g', 'g15s', 'g16g', 'g16g-usc-inval', 'g17p', 'g17s', 'g18g']
    test(
      'hk-' + chip + '-generated-commands',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_generated_commands_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
      timeout : 120,
    )
  endforeach

  foreach chip : ['g16g-usc-inval', 'g17p', 'g17s', 'g18g']
    test(
      'hk-' + chip + '-dgc-gpu-vdm',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_dgc_gpu_vdm_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
      timeout : 120,
    )
  endforeach

  # Traces with several ray generation groups. drm/asahi reads the compute
  # streams of M3 and M4 at submit and refuses a Stream Link with return, so
  # there the launches are in the stream; the A18 Pro stream may call the chosen
  # one. The submit has to pass as well: on M4 the shim walks the stream, on M3
  # with the 27.2 firmware it checks the packet only.
  _g15_rt_env = [
    'ASAHI_SHIM_G15_TI_SPILL_LAUNCH=1',
    'ASAHI_SHIM_G15S_EXPECT_VALID=1',
  ]
  foreach chip : [
    ['g15s', 'inline', _g15_rt_env],
    ['g15c', 'inline', _g15_rt_env],
    ['g16g', 'inline', ['ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
                        'ASAHI_SHIM_G17P_EXPECT_VALID_STREAM=1']],
    ['g17p', 'calls', []],
    ['g18g', 'inline', ['ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1']],
  ]
    test(
      'hk-' + chip[0] + '-rt-multi-raygen',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_rt_multi_raygen_device_test, chip[1],
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip[0],
        'ASAHI_SHIM_RENDER_RAY_QUERY=1',
        'MESA_SHADER_CACHE_DISABLE=true',
      ] + chip[2],
      suite : ['asahi'],
    )
  endforeach

  # Shader-object binaries: an exported binary imports and exports again
  # unchanged; one whose root prefix or root metadata was edited and resealed
  # is refused. All tested chips carry the trimmed root prefix.
  foreach chip : [['g17s', ['--expect-root-size']],
                  ['g17p', ['--expect-root-size']],
                  ['g13g', ['--expect-root-size']]]
    test(
      'hk-' + chip[0] + '-shader-binary-root',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_shader_binary_root,
      ] + chip[1],
      env : [
        'ASAHI_SHIM_CHIP=' + chip[0],
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # A query that a render counts reads as available only once its submission
  # completed; one that compute work counts, as soon as the GPU marks it. That
  # also holds if another thread submits while the read waits.
  foreach chip : ['g13g', 'g15s', 'g16g', 'g17p', 'g17s']
    test(
      'hk-' + chip + '-query-final',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_query_final_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # A parked submission that needs a decompression pass is submitted from
  # vkSignalSemaphore without waiting for itself.
  foreach chip : ['g15g', 'g16g', 'g17p']
    test(
      'hk-' + chip + '-storage-prep-parked',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_storage_prep_parked_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Draws of one and of several instances in a pass that changes nothing else:
  # each links a fragment program for its instance count.
  foreach chip : ['g13g', 'g15s', 'g16g', 'g17p', 'g17s']
    test(
      'hk-' + chip + '-single-instance-flat',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, brl_vulkan_single_instance_flat, '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Which shaders creating a pipeline and recording a draw compile, on which
  # thread: creation compiles each shader once, a draw compiles nothing, and the
  # inline-blend program of its fragment shader is compiled in the background.
  # The emulating twins and multisample variants come from the disk cache in the
  # next run. One chip of each family; AGX2 needs no multisample variant.
  foreach chip : ['g13g', 'g15s', 'g17p', 'g17s']
    compile_count_tests = {
      'gpl-fast-link' : [g17p_vulkan_gpl_fast_link],
      'inline-blend-async' : [brl_vulkan_inline_blend_async, '--shim'],
      'border-emulation-cache' : [vulkan_border_emulation_cache, '--shim'],
      'min-lod-emulation-cache' : [vulkan_min_lod_emulation_cache, '--shim'],
      'emulation-pipeline-cache' : [vulkan_emulation_pipeline_cache, '--shim'],
    }
    if chip != 'g13g'
      compile_count_tests += {
        'sample-variant-cache' : [vulkan_sample_variant_cache, '--shim'],
      }
    endif
    foreach name, command : compile_count_tests
      test(
        'hk-' + chip + '-' + name,
        prog_python,
        args : [
          files('../gallium/drivers/aurora/tests/run-shim.py'),
          libasahi_noop_drm_shim,
        ] + command,
        env : [
          'ASAHI_SHIM_CHIP=' + chip,
          'VK_DRIVER_FILES=' + _dev_icd.full_path(),
        ],
        depends : [_dev_icd, libvulkan_aurora],
        suite : ['asahi'],
      )
    endforeach
  endforeach

  # depthBounds as DOOM: The Dark Ages gets it: bounds [0, 1] draw, and bounds
  # that need a test fail the command buffer.
  foreach chip : ['g17s', 'g17p', 'g13g']
    test(
      'hk-' + chip + '-identity-depth-bounds',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_identity_depth_bounds,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'DRIRC_CONFIGDIR=' + meson.current_source_dir() / 'vulkan',
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # The D3D12 feature level that stock vkd3d-proton derives from the driver.
  # M6 has no shaderResourceResidency, so no tiled resources tier 2.
  foreach chip, level : {
    'g13g' : '12_1',
    'g13x' : '12_1',
    'g14g' : '12_1',
    'g15g' : '12_1',
    'g15s' : '12_1',
    'g16g' : '12_1',
    'g17p' : '12_1',
    't6041' : '12_1',
    'g17s' : '12_1',
    'g17d' : '12_1',
    'g18g' : '11_1',
  }
    test(
      'hk-' + chip + '-d3d12-feature-level',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_d3d12_feature_level,
        level,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'DRIRC_CONFIGDIR=' + meson.current_source_dir() / 'vulkan',
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Creating a compute pipeline returns for an Unroll-hinted loop whose body
  # ends in its only exit: nir_opt_loop peels it once per round, and the dead
  # loop left behind the exit must not be peeled again forever.
  test(
    'hk-g15s-unroll-peel',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim,
      hk_vulkan_unroll_peel,
    ],
    env : [
      'ASAHI_SHIM_CHIP=g15s',
      'MESA_SHADER_CACHE_DISABLE=true',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  # The BVH planners solve the budgets of a node without a loop. For shaderdb
  # the driver compiles its optimized binary at once, not a quick one first.
  foreach chip : ['g15s', 'g16g', 'g17p', 'g17s']
    test(
      'hk-' + chip + '-plan-loops',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_plan_loops,
      ],
      env : [
        'AGX_MESA_DEBUG=shaderdb',
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Pipelines whose ray queries the optimizer removes, all or none of them, on
  # kernels that admit the native queries of G15, G16G and G17P. M5 (G17S) has
  # another lowering.
  foreach chip : ['g15s', 'g16g', 'g17p', 'g17s']
    test(
      'hk-' + chip + '-dead-ray-query',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_dead_ray_query,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_SHIM_RENDER_RAY_QUERY=1',
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Pipeline statistics with no fragment shader (issue #4021).
  foreach chip : ['g13g', 'g14g', 'g15s', 'g16g', 'g17p', 'g17s', 'g17d', 'g18g']
    test(
      'hk-' + chip + '-null-fs-stats',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_null_fs_stats,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Vertex shaders that store to and load from an image and write the point size.
  foreach chip : ['g15s', 'g16g', 'g17p', 'g17s', 'g18g']
    test(
      'hk-' + chip + '-vertex-storage-image',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_vertex_storage_image,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
      timeout : 120,
    )
  endforeach

  # Arrays of arrays of ray queries in compute, tessellation evaluation and
  # geometry shaders (issue #3986).
  foreach chip : ['g13g', 'g14g', 'g15s', 'g16g', 'g17p', 'g17s-kernel', 'g18g']
    test(
      'hk-' + chip + '-ray-query-aoa',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_ray_query_aoa,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_SHIM_G15_TI_SPILL_LAUNCH=1',
        'ASAHI_SHIM_RENDER_RAY_QUERY=1',
        'ASAHI_SHIM_G18_COMPUTE_RESOURCES=1',
        'ASAHI_SHIM_G18_GRAPHICS_SCRATCH=1',
        'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Ray queries in tessellation and geometry shaders, and in vertex shaders
  # ahead of them: direct and indirect draws must record on the chips that run
  # these stages with native queries. An M3 launches a compute kernel with a
  # query only on a kernel that reports the spill launch, as those that report
  # ray queries do. The second test has arrays of queries.
  foreach chip : ['g15s', 'g16g', 'g17p']
    foreach name, options : {
      'geometry-ray-query' : ['--shim'],
      'geometry-ray-query-array' : ['--shim', '--arrays'],
    }
      test(
        'hk-' + chip + '-' + name,
        prog_python,
        args : [
          files('../gallium/drivers/aurora/tests/run-shim.py'),
          libasahi_noop_drm_shim,
          hk_vulkan_geometry_ray_query,
          options,
        ],
        env : [
          'ASAHI_SHIM_CHIP=' + chip,
          'ASAHI_SHIM_G15_TI_SPILL_LAUNCH=1',
          'ASAHI_SHIM_RENDER_RAY_QUERY=1',
          'MESA_SHADER_CACHE_DISABLE=true',
          'VK_DRIVER_FILES=' + _dev_icd.full_path(),
        ],
        depends : [_dev_icd, libvulkan_aurora],
        suite : ['asahi'],
      )
    endforeach
  endforeach

  # Ray queries in vertex shaders, in renders and in compute kernels, with and
  # without a texture, with direct and indirect draws, and a draw without a whole
  # triangle in front of a geometry shader with a query: all must record on the
  # same chips.
  foreach chip : ['g15s', 'g16g', 'g17p']
    test(
      'hk-' + chip + '-vertex-ray-query',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_vertex_ray_query,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_SHIM_G15_TI_SPILL_LAUNCH=1',
        'ASAHI_SHIM_RENDER_RAY_QUERY=1',
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # A pipeline statistics query around tessellated draws: direct, indexed,
  # indirect, with a count buffer and in a secondary command buffer. All must
  # record on each generation. What the query counts shows only on a GPU.
  foreach chip : ['g13g', 'g14g', 'g15s', 'g16g', 'g17p', 'g17s', 'g18g']
    test(
      'hk-' + chip + '-patch-statistics',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_patch_statistics,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Pipelines whose shaders clamp an absolute value to [0, 1].
  foreach chip : ['g16g', 'g17s', 'g18g']
    test(
      'hk-' + chip + '-abs-clamp',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_abs_clamp,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Colour passes that store no colour (layered, multiview, MSAA, spilled):
  # HAL300 empty EOT and every other generation must record all cases.
  foreach chip : ['g13g', 'g14g', 'g15s', 'g16g', 'g17p', 'g17s', 'g17d', 'g18g']
    test(
      'hk-' + chip + '-m5-empty-eot',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_m5_empty_eot,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Layered and multiview passes that store or resolve only one colour at a
  # non-zero tile offset must compile and record across all generations.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s', 'g17d', 'g18g']
    test(
      'hk-' + chip + '-layered-single-store',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_layered_single_store,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # 2x/4x MSAA passes mixing RGBA8/RGBA16F with RGBA32F that spill attachments:
  # G18G must pad intermediate 24/32/40-byte spilled layouts to 48 bytes.
  foreach chip : ['g13g', 'g14g', 'g15s', 'g16g', 'g17p', 'g17s', 'g17d', 'g18g']
    test(
      'hk-' + chip + '-msaa-mixed-spill',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_msaa_mixed_spill,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Merged passes must not sample an earlier pass attachment that an image
  # barrier moved to a descriptor-readable layout before being stored to memory.
  foreach chip : ['g13g', 'g14g', 'g15s', 'g16g', 'g17p', 'g17s', 'g17d', 'g18g']
    test(
      'hk-' + chip + '-pass-merge-barrier-layout',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_pass_merge_barrier_layout,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # A pass that leaves a render target alone (LOAD_OP_NONE, STORE_OP_NONE)
  # continues the pass before it, also with its draws in a secondary.
  foreach chip : ['g13g', 'g14g', 'g15s', 'g16g', 'g17p', 'g17s', 'g17d', 'g18g']
    test(
      'hk-' + chip + '-pass-merge-unaccessed',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_pass_merge_unaccessed,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Pipeline-library fragment shader reading input attachment 0 when the
  # subpass lists its depth/stencil attachment twice (0 & 1, or 0 & 8).
  foreach chip : ['g13g', 'g14g', 'g15s', 'g16g', 'g17p', 'g17s', 'g17d', 'g18g']
    test(
      'hk-' + chip + '-gpl-dup-zs-input',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_gpl_dup_zs_input,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Resubmitted command buffers with a geometry shader and a pipeline
  # statistics or primitives-generated query must not accumulate counts across
  # submits.
  foreach chip : ['g13g', 'g14g', 'g15s', 'g16g', 'g17p', 'g17s', 'g17d', 'g18g']
    test(
      'hk-' + chip + '-gs-query-resubmit',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_gs_query_resubmit,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # 16-bit outputs of vertex and evaluation shaders in the draws for which the
  # driver adds a geometry shader: all must record on each generation.
  foreach chip : ['g14g', 'g15s', 'g16g', 'g17p', 'g17s', 'g18g']
    test(
      'hk-' + chip + '-vertex-output16',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_vertex_output16,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Tessellated draws whose last patch lacks vertices: all must record on each
  # generation.
  foreach chip : ['g13g', 'g14g', 'g15s', 'g16g', 'g17p', 'g17s', 'g18g']
    test(
      'hk-' + chip + '-leftover-vertices',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_leftover_vertices,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Draws of mesh shaders with ray queries, on kernels that admit both: what
  # hk_gen1_mesh_query cannot see without a device.
  foreach chip : ['g16g-mesh', 'g17p']
    test(
      'hk-' + chip + '-gen1-mesh-query-draw',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_gen1_mesh_query_draw_test,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_SHIM_RENDER_RAY_QUERY=1',
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  # Which draws make overlapping submissions of a simultaneous-use command
  # buffer wait for each other, on each generation.
  foreach chip : ['g14g', 'g15s', 'g16g', 'g17p', 'g17s', 'g18g']
    test(
      'hk-' + chip + '-simultaneous-draw',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_simultaneous_draw_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  # What viewports that the hardware cannot take do to the state of the draws
  # around them, on each generation.
  foreach chip : ['g14g', 'g15s', 'g16g', 'g17p', 'g17s', 'g18g']
    test(
      'hk-' + chip + '-viewport-remap-draw',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_viewport_remap_draw_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  # Draws that the driver adds a geometry shader to, on each generation: the
  # kernels of indirect draws behind the count must not run, and the first
  # direct draw must count the primitives that the shader can emit.
  foreach chip : ['g14g', 'g15s', 'g16g', 'g17p', 'g17s', 'g18g']
    test(
      'hk-' + chip + '-count-added-gs',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_count_added_gs_test,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  # A geometry shader draw that rasterizes nothing: its kernels wait for the
  # image that they read.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'hk-' + chip + '-empty-draw-waits',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_empty_draw_waits_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Draws of task shaders that write memory, on both M5 kernels with task
  # shaders: what hk_m5_task_writes cannot see without a device.
  foreach chip : ['g17s-kernel', 'g17s-task']
    test(
      'hk-' + chip + '-task-writes-draw',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_m5_task_writes_draw_test,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  # Draws of task and mesh shaders with update-after-bind descriptors, one of
  # which turns out to need an emulation once they are recorded.
  foreach chip : ['g16g-mesh', 'g17p', 'g17s-task']
    test(
      'hk-' + chip + '-late-desc-lazy-mesh-twins',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_late_desc_lazy_mesh_twins_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_SHIM_RENDER_RAY_QUERY=1',
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
      timeout : 240,
    )
  endforeach

  # A Wayland surface is supported exactly when it has a format to list: the
  # compositor setups of KWin compositing in software, on the M3 Pro identity
  # where vkcube crashed on one.
  if with_platform_wayland
    test(
      'hk-g15s-wsi-wayland-formats',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_wsi_wayland_formats,
      ],
      env : [
        'ASAHI_SHIM_CHIP=g15s',
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endif

  # HAL200 bind-tail elision / incremental 28B FS PPP update vs non-FS PPP
  # state changes (scissor, viewport, cull mode, depth op, color blend).
  test(
    'hk-g17p-bind-tail-state-change',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim,
      g17p_vulkan_bind_tail_state_change,
    ],
    env : [
      'ASAHI_SHIM_CHIP=g17p',
      'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
      'ASAHI_SHIM_G17P_EXPECT_VALID_STREAM=1',
      'ASAHI_SHIM_G17P_EXPECT_BIND_TAIL_COUNTS=4,5,5,4,2',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  # Vertex-only push-constant changes with a root-using FS that does not read
  # push constants must reuse the prior fragment root and elide both the full
  # bind tail and the incremental 28B FS PPP update.
  test(
    'hk-g17p-bind-tail-vs-only-push',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim,
      g17p_vulkan_bind_tail_state_change,
      '--vs-only-push',
    ],
    env : [
      'ASAHI_SHIM_CHIP=g17p',
      'ASAHI_MESA_DEBUG=verify',
      'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
      'ASAHI_SHIM_G17P_EXPECT_VALID_STREAM=1',
      'ASAHI_SHIM_G17P_EXPECT_BIND_TAIL_COUNTS=4,5,0,4,2',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  test(
    'hk-g16g-bind-tail-vs-only-push',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim,
      g17p_vulkan_bind_tail_state_change,
      '--vs-only-push',
    ],
    env : [
      'ASAHI_SHIM_CHIP=g16g',
      'ASAHI_MESA_DEBUG=verify',
      'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
      'ASAHI_SHIM_G17P_EXPECT_VALID_STREAM=1',
      'ASAHI_SHIM_G17P_EXPECT_BIND_TAIL_COUNTS=4,5,0,4,2',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  # AGX3 direct-draw fast path extensions (static depth_bias.enable,
  # non-ordered continued passes vs ordered continuations, dynamic UBO offset
  # patching, and combined push+dynbuf updates) validated end-to-end across
  # HAL200 (g17p/t6041) and M5 (g17s-kernel).
  foreach chip : ['g17p', 't6041', 'g17s-kernel']
    test(
      'hk-' + chip + '-fast-direct-draw-ext',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        agx3_vulkan_fast_direct_draw_ext,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_MESA_DEBUG=verify',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ] + (chip == 'g17s-kernel'
           ? ['ASAHI_SHIM_M5_EXPECT_VALID=1']
           : [
               'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
               'ASAHI_SHIM_G17P_EXPECT_VALID_STREAM=1',
             ]),
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Consecutive draws that differ in push constants, dynamic offsets, sets and
  # vertex buffers: what the programs in the stream load is what was last set,
  # and draws that only change push constants stay on the cached path.
  _hal200_stream_env = [
    'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
    'ASAHI_SHIM_G17P_EXPECT_VALID_STREAM=1',
  ]
  foreach chip, stream_env : {
    'g15s' : ['ASAHI_SHIM_G15S_EXPECT_VALID=1'],
    'g16g' : _hal200_stream_env,
    'g17p' : _hal200_stream_env,
    't6041' : _hal200_stream_env,
    'g17s-kernel' : ['ASAHI_SHIM_M5_EXPECT_VALID=1'],
  }
    test(
      'hk-' + chip + '-fast-draw-root',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_fast_draw_root,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ] + stream_env,
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
      timeout : 120,
    )
  endforeach

  # Descriptors used on both sides of a split shader (mesa#3700): a padded M5
  # mesh workgroup around a barrier, a task launch inside a loop, a discard in
  # an if.
  foreach chip : ['g17p', 'g16g-mesh', 'g17s-kernel']
    test(
      'hk-' + chip + '-descriptor-handles',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_descriptor_handles,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Ray tracing pipeline binaries: an exported binary creates the pipeline
  # again; one whose shader groups were edited and resealed is refused.
  # G17P with a kernel that admits render ray queries has ray tracing
  # pipelines and loads their binaries natively.
  test(
    'hk-g17p-rt-binary-groups',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim,
      hk_vulkan_rt_binary_groups,
    ],
    env : [
      'ASAHI_SHIM_CHIP=g17p',
      'ASAHI_SHIM_RENDER_RAY_QUERY=1',
      'MESA_SHADER_CACHE_DISABLE=true',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  # HAL200 2x/4x depth compression with zink's feedback-loop usage and
  # sample-location flag, through vkCreateImage and the host-copy query.
  foreach chip : ['g17p', 'g16g']
    test(
      'hk-' + chip + '-msaa-depth-compression',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hal200_vulkan_msaa_depth_compression,
        '--expect-1x-compressed',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # AGX3 multi-draw indirect recording fast path across HAL200, G15 and
  # HAL300/M5 (fixed loader reuse, dynamic DRAW_PARAMS/DRAW_ID relocs,
  # robust-index batching, empty draws, VDM chunk rollover and Ioto growth).
  foreach chip : ['g17p', 'g16g', 'g15s', 'g17s-kernel']
    test(
      'hk-' + chip + '-indirect-multi',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        g17p_vulkan_indirect_multi,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_MESA_DEBUG=verify',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Multi-draws with more records than the USC window has room for programs, as
  # GravityMark records them: nothing may be left for the CPU to expand.
  test(
    'hk-g16g-indirect-many',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim,
      g17p_vulkan_indirect_multi,
      '--shim',
      '--many',
    ],
    env : [
      'ASAHI_SHIM_CHIP=g16g-usc-inval',
      'ASAHI_MESA_DEBUG=verify',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  # Direct multi-draws write their Index Lists on the CPU, so the static stream
  # checks of HAL200 and M5 see every one of them.
  foreach chip : ['g17p', 't6041', 'g17s-kernel']
    test(
      'hk-' + chip + '-direct-multi-stream',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        g17p_vulkan_indirect_multi,
        '--shim',
        '--direct-only',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_MESA_DEBUG=verify',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ] + (chip == 'g17s-kernel'
           ? ['ASAHI_SHIM_M5_EXPECT_VALID=1']
           : [
               'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
               'ASAHI_SHIM_G17P_EXPECT_VALID_STREAM=1',
             ]),
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Static G17P VDM stream validation on the CPU-encoded non-indexed multi-draw
  # indirect cases (bind-tail elision, dynamic relocs, and VDM chunk rollover).
  # Indexed robust-batch slots are written by libagx_draw_robust_index_batch on
  # the GPU and remain zeroed under drm-shim, so they are verified on hardware
  # and via ASAHI_MESA_DEBUG=verify above.
  test(
    'hk-g17p-indirect-multi-stream',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim,
      g17p_vulkan_indirect_multi,
      '--shim',
      '--non-indexed-only',
    ],
    env : [
      'ASAHI_SHIM_CHIP=g17p',
      'ASAHI_MESA_DEBUG=verify',
      'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
      'ASAHI_SHIM_G17P_EXPECT_VALID_STREAM=1',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  # Graphics-path copies from one layer of a block-compressed image into a
  # compressed G17P image; encoded and stream-validated, not executed.
  test(
    'hk-g17p-compressed-layer-copy',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim,
      g17p_vulkan_compressed_layer_copy,
      '--shim',
      '--expect-compressed',
    ],
    env : [
      'ASAHI_SHIM_CHIP=g17p',
      'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
      'ASAHI_MESA_DEBUG=perf',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  # Compressed M4 Pro depth arrays through every transfer, clear and
  # attachment path; recorded and submitted, not executed.
  test(
    'hk-g16s-layered-depth',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim,
      g17p_vulkan_layered_depth,
      '--shim',
      '--expect-compressed',
    ],
    env : [
      'ASAHI_SHIM_CHIP=g16s',
      'ASAHI_MESA_DEBUG=perf',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  # Mip chains on compressed images take compute dispatches, no render pass.
  test(
    'hk-g17p-compressed-mip-blit',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim,
      g17p_vulkan_compressed_mip_blit,
      '--shim',
      '--expect-compute',
    ],
    env : [
      'ASAHI_SHIM_CHIP=g17p',
      'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
      'ASAHI_MESA_DEBUG=perf',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  # Standalone compute mipmap blits record source and destination attachments
  # in DRM_ASAHI_SET_COMPUTE_ATTACHMENTS across block-mip, compressed raw-write
  # and uncompressed GPU-tiled paths.
  test(
    'brl-g17p-mip-blit-attachments',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim,
      hk_vulkan_mip_blit_attachments,
    ],
    env : [
      'ASAHI_SHIM_CHIP=g17p',
      'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  # Multi-dispatch compute meta upload and copy loops record compute attachments
  # on every emitted compute stream when G18G's per-stream launch cap rotates
  # mid-loop.
  test(
    'brl-g18g-meta-loop-attachments',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim,
      hk_vulkan_mip_blit_attachments,
      '--g18g-loop-split',
    ],
    env : [
      'ASAHI_SHIM_CHIP=g18g',
      'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  # Aliased compressed attachments over host-filled memory; recorded and
  # submitted, not executed (the hardware run needs the GPU).
  test(
    'hk-g17p-garbage-metadata',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim,
      g17p_vulkan_garbage_metadata,
      '--shim',
      '--expect-compressed',
    ],
    env : [
      'ASAHI_SHIM_CHIP=g17p',
      'ASAHI_MESA_DEBUG=perf',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  # Aliased compressed attachments over host-filled memory; recorded and
  # submitted, not executed (the hardware run needs the GPU).
  test(
    'hk-g16s-garbage-metadata',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim,
      g17p_vulkan_garbage_metadata,
      '--shim',
      '--expect-compressed',
    ],
    env : [
      'ASAHI_SHIM_CHIP=g16s',
      'ASAHI_MESA_DEBUG=perf',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  # Batched software tessellation (hk_tess_batch.h): its compute streams put
  # the direct launches of a stage back to back, which the validator admits;
  # encoded and stream-validated, not executed.
  test(
    'hk-g17p-tess-batch-stream',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim, vulkan_tess_batch_order, '--shim',
    ],
    env : [
      'ASAHI_SHIM_CHIP=g17p',
      'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
      'ASAHI_SHIM_G17P_EXPECT_VALID_STREAM=1',
      'ASAHI_SHIM_G17P_EXPECT_COMPUTE=1',
      'ASAHI_SHIM_G17P_EXPECT_BACK_TO_BACK=1',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  # An indirect tessellated draw is not batched: its tessellation launches
  # are indirect precompiled dispatches that ask for AGX_BARRIER_ALL, so each
  # must end in the strong cache flush its consumer relies on.
  test(
    'hk-g17p-tess-indirect-stream',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim, vulkan_tess_batch_order, '--shim', '--indirect',
    ],
    env : [
      'ASAHI_SHIM_CHIP=g17p',
      'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
      'ASAHI_SHIM_G17P_EXPECT_VALID_STREAM=1',
      'ASAHI_SHIM_G17P_EXPECT_COMPUTE=1',
      'ASAHI_SHIM_G17P_EXPECT_STRONG_INDIRECT_COMPUTE_BARRIER=1',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  # Global queue priorities: HIGH is advertised on every chip and passed to
  # the kernel, whose refusal (no CAP_SYS_NICE: EACCES; a GPU backend without
  # HIGH: EINVAL) is VK_ERROR_NOT_PERMITTED; REALTIME is always refused.
  foreach chip : ['g13g', 'g17p']
    foreach policy : ['allow', 'deny', 'unsupported']
      test(
        'hk-' + chip + '-global-priority-' + policy,
        prog_python,
        args : [
          files('../gallium/drivers/aurora/tests/run-shim.py'),
          libasahi_noop_drm_shim,
          hk_vulkan_global_priority,
        ],
        env : [
          'ASAHI_SHIM_CHIP=' + chip,
          'VK_DRIVER_FILES=' + _dev_icd.full_path(),
        ] + (policy == 'allow' ? [] : ['ASAHI_SHIM_HIGH_PRIORITY=' + policy]),
        depends : [_dev_icd, libvulkan_aurora],
        suite : ['asahi'],
      )
    endforeach
  endforeach

  # The M5 Ultra (G17D) profile: two dies, eight clusters. Admission, device
  # creation and a queue at each priority, on the shim.
  test(
    'hk-g17d-global-priority-allow',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim,
      hk_vulkan_global_priority,
    ],
    env : [
      'ASAHI_SHIM_CHIP=g17d',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  # Exercise the first sparse image bind on each exposed queue family, plus
  # multi-family devices (both independent and shared queues) on drm/asahi and
  # drm/aurora (with and without COMPUTE_MULTI_CHANNEL).
  foreach independent : [false, true]
    test(
      'hk-g17p-' + (independent ? 'queues-' : '') + 'sparse-bind-first-submit',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_sparse_bind_first_submit,
      ],
      env : [
        'ASAHI_SHIM_CHIP=g17p',
        'ASAHI_SHIM_INDEPENDENT_QUEUES=' + (independent ? '1' : '0'),
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  foreach aurora_cfg : [['', '0x3'], ['multichan-', '0x1003']]
    test(
      'hk-aurora-' + aurora_cfg[0] + 'sparse-bind-first-submit',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_sparse_bind_first_submit,
      ],
      env : [
        'ASAHI_SHIM_AURORA=1',
        'ASAHI_SHIM_AURORA_FEAT=' + aurora_cfg[1],
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Sparse buffers bind in single 16 KiB pages.
  foreach chip : ['g13g', 'g15s', 'g16g', 'g17p', 'g17s']
    test(
      'hk-' + chip + '-sparse-buffer-pages',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_vulkan_sparse_buffer_pages, 'bind-only',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  foreach chip : ['g15g', 'g15s', 'g15c', 'g16g', 'g17p', 'g17s']
    # Descriptor buffer sizes and strides as vkd3d-proton lays out its heaps.
    test(
      'hk-' + chip + '-descriptor-buffer-sizes',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_descriptor_buffer_sizes,
        'embedded',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Records the program that checks on a Mac that shaders read and write through
  # vkd3d-proton's interleaved heap. The shim's G18G takes no submissions.
  foreach chip : ['g15g', 'g15s', 'g16g', 'g16s', 'g17p', 'g17s']
    test(
      'hk-' + chip + '-descriptor-interleave',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, aurora_descriptor_interleave, '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
      timeout : 120,
    )
  endforeach

  foreach chip : ['g17p', 'g17s']
    # Texel and storage buffer descriptors from vkGetDescriptorEXT: their
    # software metadata.
    test(
      'hk-' + chip + '-descriptor-buffer-texel',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_descriptor_buffer_texel,
        'strict',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # A render on one queue read by compute on another, ordered by timeline
  # semaphores, including waits made by submissions without command buffers;
  # recorded and submitted, not executed (the ordering check needs the GPU).
  # t6041 advertises independent queues and runs the submission path; g17p
  # exposes one queue and verifies the exit-77 skip path.
  foreach chip : ['t6041', 'g17p']
    test(
      'hk-' + chip + '-cross-queue',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        g17p_vulkan_cross_queue,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
      timeout : 120,
    )
  endforeach

  # Synchronization regression cases: recorded, submitted and waited for,
  # without checking contents (the pixel oracles need the GPU). The t6041
  # profile has independent queues, so Borealis exposes the two queues the
  # cases need.
  foreach sync_case : ['layer-disjoint-queues', 'layer-shared-secondary',
                       'feedback-loop-outside-area',
                       'same-image-ordered-halves', 'same-image-disjoint-tiles']
    test(
      'borealis-sync-' + sync_case,
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        borealis_sync,
        '--shim',
        sync_case,
      ],
      env : [
        'ASAHI_SHIM_CHIP=t6041',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
      timeout : 120,
    )
  endforeach

  # Background/end-of-tile shader cache shared by command buffers recording
  # on several threads.
  test(
    'hk-g17p-bg-eot-threads',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim,
      hk_vulkan_bg_eot_threads,
      '16', '20',
    ],
    env : [
      'ASAHI_SHIM_CHIP=g17p',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
    timeout : 120,
  )

  # Buffer device address capture/replay through capture/replay memory alone.
  foreach chip : ['g13g', 'g17p']
    test(
      'brl-' + chip + '-capture-replay',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_capture_replay,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # A wait for a host-set event, also one without barriers, gives its
  # command buffer memory scope at its end, before memory first aliases.
  test(
    'brl-g17p-event-alias',
    prog_python,
    args : [
      files('../gallium/drivers/aurora/tests/run-shim.py'),
      libasahi_noop_drm_shim,
      hk_vulkan_event_alias,
    ],
    env : [
      'ASAHI_SHIM_CHIP=g17p',
      'VK_DRIVER_FILES=' + _dev_icd.full_path(),
    ],
    depends : [_dev_icd, libvulkan_aurora],
    suite : ['asahi'],
  )

  # Explicit DRM plane layouts: placement, requirements, subresource layouts
  # and validation, without executing on the GPU.
  foreach chip : ['g13g', 'g17p']
    test(
      'hk-' + chip + '-explicit-plane-layout',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_explicit_plane_layout,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # A zero-size dispatch must not change what is submitted. After a timestamp
  # it left a compute stream without a launch, which M3 (G15) and base M4
  # (G16G) never complete.
  foreach chip : ['g15g', 'g15s', 'g15c', 'g16g', 'g17p', 'g17s']
    test(
      'hk-' + chip + '-timestamp-zero-dispatch',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_timestamp_zero_dispatch,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # The conservative geometry shader clips by up to eight distances and has to
  # fit in the registers on M5 and M6: without support in the kernel, their
  # compute launches and vertex shaders cannot have scratch memory. The shim does
  # not take a submission for M6.
  foreach chip, mode : {
    'g13g' : '--shim',
    'g16g' : '--shim',
    'g17s' : '--shim',
    'g18g' : '--record',
  }
    test(
      'hk-' + chip + '-conservative-clip',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_conservative_clip,
        mode,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
      timeout : 120,
    )
  endforeach

  # Passes with a discarded draw beside one that is not, whose vertex and
  # fragment shaders store to buffers or capture transform feedback.
  foreach chip : ['g15s', 'g17p', 'g17s']
    test(
      'hk-' + chip + '-discard-side-effects',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_discard_side_effects,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # AGX2 (M1, M2): verify Cull 2 sets rasterizer_discard and re-emits when
  # dynamic rasterizerDiscardEnable toggles with unchanged varyings.
  foreach chip : ['g13g', 'g14g']
    test(
      'hk-' + chip + '-discard-cull2',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_discard_cull2_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Merged subpass changing duplicate depth/stencil input-attachment indices
  # without changing the last mapped index must still re-select fbl_fs.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'hk-' + chip + '-merged-subpass-zs-ia',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_merged_subpass_zs_ia_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Multisample depth/stencil with loadOp=NONE, storeOp=NONE and a resolve mode
  # must load its tile before storing so untouched memory contents survive.
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'hk-' + chip + '-zls-none-resolve',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_zls_none_resolve_device_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Remapped superset->subset and subset->superset intra-CB pass merge plus
  # cross-CB depth/stencil STORE->NONE packing.
  foreach chip : ['g13g', 'g16g', 'g17p', 'g17s', 'g18g']
    test(
      'hk-' + chip + '-pass-merge-subset-remap',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim, hk_pass_merge_subset_remap_device_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_SHIM_G18_GRAPHICS_SCRATCH=1',
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  # The same with the stream check, for A18 Pro and M4 Max. It refuses a draw
  # whose Cull and Cull 2 words disagree on whether it is discarded, but cannot
  # tell which draws should be. Left out:
  # - mesh shaders, whose commands it does not know
  # - draws with an indirect count, whose commands come from the GPU and stay
  #   zero under drm-shim
  # - the base M4 (g16g): the check reads its compute commands as those of an
  #   A18 Pro and stops, most likely at a barrier that an A18 Pro does not have
  foreach chip : ['g17p', 't6041']
    test(
      'hk-' + chip + '-discard-side-effects-stream',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        hk_vulkan_discard_side_effects,
        '--shim',
        '--stream',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
        'ASAHI_SHIM_G17P_EXPECT_VALID_STREAM=1',
        'MESA_SHADER_CACHE_DISABLE=true',
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Indexed vec4 UBO element-bounds lowering: compile and submit across
  # null, non-64-byte-aligned, nonzero-offset and 64 KiB UBO bindings.
  foreach chip : ['g14g', 'g17s']
    test(
      'brl-' + chip + '-ubo-element-bounds',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        brl_vulkan_ubo_element_bounds,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Strided SSBO word-field lowering: compile and submit across null,
  # mid-word, mid-record, last-word, >= 2^30 wraparound and nonzero-offset
  # storage-buffer bindings.
  foreach chip : ['g13g', 'g14g']
    test(
      'brl-' + chip + '-ssbo-word-fields',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        brl_vulkan_ssbo_word_fields,
        '--shim',
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'VK_DRIVER_FILES=' + _dev_icd.full_path(),
      ],
      depends : [_dev_icd, libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach

  # Every device command of the core version and of each advertised extension
  # resolves to a function (an AGX2 and an AGX3 chip: their extensions differ).
  foreach chip : ['g13g', 'g17p']
    test(
      'hk-' + chip + '-device-entrypoints',
      prog_python,
      args : [
        files('../gallium/drivers/aurora/tests/run-shim.py'),
        libasahi_noop_drm_shim,
        prog_python.full_path(),
        files('vulkan/tests/check-device-entrypoints.py'),
        vk_api_xml,
        libvulkan_aurora,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      depends : [libvulkan_aurora],
      suite : ['asahi'],
    )
  endforeach
endif
