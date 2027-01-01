# Copyright 2017 Intel Corporation
# SPDX-License-Identifier: MIT

files_asahi = files(
  'driinfo_asahi.h',
  'agx_batch.c',
  'agx_blit.c',
  'agx_disk_cache.c',
  'agx_fence.c',
  'agx_pipe.c',
  'agx_nir_lower_sysvals.c',
  'agx_nir_lower_bindings.c',
  'agx_nir_lower_corners.c',
  'agx_nir_lower_point_size.c',
  'agx_native_descriptor.c',
  'agx_query.c',
  'agx_state.c',
  'agx_streamout.c',
  'agx_uniforms.c',
  'agx_xfb_cpu.c',
  'agx_swtnl.c',
)

if with_tests
  test(
    'asahi-native-descriptor',
    executable(
      'asahi-native-descriptor',
      files(
        'agx_native_descriptor.c',
        'tests/test-agx-native-descriptor.c',
      ),
      # The AGX3 descriptor/PBE encoders live in src/aurora/lib, shared by
      # Gallium and Borealis. Extract their objects rather than linking all
      # of libasahi_lib into a pure descriptor test.
      objects : [
        libasahi_lib.extract_objects(
          'agx_native_descriptor.c',
          'agx_pbe_agx3_core.c',
        ),
      ],
      include_directories : [inc_src, inc_asahi],
      dependencies : [idep_agx_pack, idep_mesautil],
    ),
    suite : ['asahi'],
  )

  # Offline reproduction of the G17P blit path under the no-op DRM shim. It
  # links the whole driver, so it lives after libasahi below.
endif

libasahi = static_library(
  'asahi',
  [files_asahi],
  include_directories : [inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi, inc_virtio_gpu, inc_virtio_vdrm],
  c_args : [c_msvc_compat_args, '-Wno-c2x-extensions'],
  gnu_symbol_visibility : 'hidden',
  dependencies : [idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx, idep_libagx_shaders_h],
)

driver_aurora = declare_dependency(
  compile_args : '-DGALLIUM_AURORA',
  link_with : [libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib, libasahi_layout, libasahi_decode]
)

if with_tests
  asahi_zero_lod_bias_test = executable(
    'asahi-zero-lod-bias',
    files('tests/test-agx-zero-lod-bias.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  test(
    'asahi-zero-lod-bias-nir',
    asahi_zero_lod_bias_test,
    args : ['--nir-only'],
    suite : ['asahi'],
  )

  asahi_reload_elision_test = executable(
    'asahi-reload-elision',
    files('tests/test-agx-reload-elision.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  test(
    'asahi-reload-elision-nir',
    asahi_reload_elision_test,
    args : ['--nir-only'],
    suite : ['asahi'],
  )

  asahi_image_copy_buffer_test = executable(
    'asahi-image-copy-buffer',
    files('tests/test-agx-image-copy-buffer.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  test(
    'asahi-image-copy-buffer-unit',
    asahi_image_copy_buffer_test,
    args : ['--unit-only'],
    suite : ['asahi'],
  )

  # Hardware test, run by hand: needs the GPU and /dev/udmabuf.
  dep_aurora_egl = cc.find_library('EGL', required : false)
  dep_aurora_gles = cc.find_library('GLESv2', required : false)
  if dep_aurora_egl.found() and dep_aurora_gles.found()
    executable(
      'aurora-dmabuf-image',
      files('tests/aurora_dmabuf_image.c'),
      include_directories : [inc_include],
      dependencies : [dep_aurora_egl, dep_aurora_gles],
      c_args : [c_msvc_compat_args],
      gnu_symbol_visibility : 'hidden',
    )
    # Hardware test, run by hand: needs the GPU.
    executable(
      'aurora-gl-multisample-primitives',
      files('tests/aurora_gl_multisample_primitives.c'),
      include_directories : [inc_include],
      dependencies : [dep_aurora_egl, dep_m],
      c_args : [c_msvc_compat_args],
      gnu_symbol_visibility : 'hidden',
    )
    # Hardware test, run by hand: needs the GPU.
    executable(
      'aurora-gl-polygon-mode',
      files('tests/aurora_gl_polygon_mode.c'),
      include_directories : [inc_include],
      dependencies : [dep_aurora_egl],
      c_args : [c_msvc_compat_args],
      gnu_symbol_visibility : 'hidden',
    )
    # Hardware test, run by hand: needs the GPU.
    executable(
      'aurora-gl-viewport-edge',
      files('tests/aurora_gl_viewport_edge.c'),
      include_directories : [inc_include],
      dependencies : [dep_aurora_egl, dep_aurora_gles, dep_m],
      c_args : [c_msvc_compat_args],
      gnu_symbol_visibility : 'hidden',
    )
    # Hardware test, run by hand: needs the GPU.
    executable(
      'aurora-gl-multisample-off',
      files('tests/aurora_gl_multisample_off.c'),
      include_directories : [inc_include],
      dependencies : [dep_aurora_egl],
      c_args : [c_msvc_compat_args],
      gnu_symbol_visibility : 'hidden',
    )
    # Hardware test, run by hand: needs the GPU.
    executable(
      'aurora-gl-viewport-range',
      files('tests/aurora_gl_viewport_range.c'),
      include_directories : [inc_include, inc_src],
      dependencies : [dep_aurora_egl, dep_aurora_gles, dep_m],
      c_args : [c_msvc_compat_args],
      gnu_symbol_visibility : 'hidden',
    )
  endif
endif

if with_tests and with_tools.contains('drm-shim')
  asahi_context_mem_test = executable(
    'asahi-context-mem',
    files('tests/test-agx-context-mem.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g17p', 'g18g']
    test(
      'asahi-' + chip + '-context-mem',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_context_mem_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_GL_NOOP_SHIM=1',
             'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_g17g_raster_state_test = executable(
    'asahi-g17g-raster-state',
    files('tests/test-agx-g17g-raster-state.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  test(
    'asahi-g17g-raster-state',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_g17g_raster_state_test],
    env : ['ASAHI_SHIM_CHIP=g18g', 'ASAHI_GL_NOOP_SHIM=1',
           'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
           'MESA_SHADER_CACHE_DISABLE=true'],
    suite : ['asahi'],
  )

  asahi_m5_mrt_resident_test = executable(
    'asahi-m5-mrt-resident',
    files('tests/test-agx-m5-mrt-resident.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  # g17s-kernel passes every submission through the M5 kernel's checks and
  # fails the run on a refused one.
  foreach chip : ['g17s', 'g17s-kernel', 'g17d-kernel']
    test(
      'asahi-' + chip + '-m5-mrt-resident',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_mrt_resident_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_zs_merge_test = executable(
    'asahi-zs-merge',
    files('tests/test-agx-zs-merge.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g17p', 'g17s']
    test(
      'asahi-' + chip + '-zs-merge',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_zs_merge_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_msaa_mrt_reload_test = executable(
    'asahi-msaa-mrt-reload',
    files('tests/test-agx-msaa-mrt-reload.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g16g', 'g17p']
    test(
      'asahi-' + chip + '-msaa-mrt-reload',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_msaa_mrt_reload_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Copies of depth and stencil images as glCopyImageSubData() makes them.
  asahi_stencil_copy_test = executable(
    'asahi-stencil-copy',
    files('tests/test-agx-stencil-copy.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g16g', 'g17p', 'g17s', 'g17s-kernel', 'g17d-kernel', 'g18g']
    test(
      'asahi-' + chip + '-stencil-copy',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_stencil_copy_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'] +
            (chip == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1',
                               'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  asahi_m5_image_copy_test = executable(
    'asahi-m5-image-copy',
    files('tests/test-agx-m5-image-copy.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g17p', 'g17s', 'g17s-kernel', 'g17d-kernel']
    test(
      'asahi-' + chip + '-m5-image-copy',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_m5_image_copy_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_blit_reload_test = executable(
    'asahi-blit-reload',
    files('tests/test-agx-blit-reload.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g17p', 'g17s-kernel', 'g17d-kernel', 'g18g']
    test(
      'asahi-' + chip + '-blit-reload',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_blit_reload_test],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
        'ASAHI_SHIM_M5_EXPECT_VALID=1',
      ] + (chip == 'g18g' ? [
        'ASAHI_GL_NOOP_SHIM=1',
        'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
      ] : []),
      suite : ['asahi'],
    )
  endforeach

  # Render targets whose view the compressed texture does not take.
  asahi_render_view_test = executable(
    'asahi-render-view',
    files('tests/test-agx-render-view.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g16g', 'g17p', 'g17s', 'g17s-kernel', 'g17d-kernel', 'g18g']
    test(
      'asahi-' + chip + '-render-view',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_render_view_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'] +
            (chip == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1',
                               'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  # Copies and decompression of multisampled images keep every sample.
  asahi_msaa_copy_test = executable(
    'asahi-msaa-copy',
    files('tests/test-agx-msaa-copy.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g16g', 'g17p', 'g17s', 'g17s-kernel', 'g17d-kernel', 'g18g']
    test(
      'asahi-' + chip + '-msaa-copy',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_msaa_copy_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'] +
            (chip == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1',
                               'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  asahi_m5_layer_transfer_test = executable(
    'asahi-m5-layer-transfer',
    files('tests/test-agx-m5-layer-transfer.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g17p', 'g17s']
    test(
      'asahi-' + chip + '-m5-layer-transfer',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_layer_transfer_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_m5_pbo_draw_test = executable(
    'asahi-m5-pbo-draw',
    files('tests/test-agx-m5-pbo-draw.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  # g17s-kernel passes every submission through the M5 kernel's checks and
  # fails the run on a refused one.
  foreach chip : ['g17s', 'g17s-kernel', 'g17d-kernel']
    test(
      'asahi-' + chip + '-m5-pbo-draw',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_pbo_draw_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_discard_cull2_test = executable(
    'asahi-discard-cull2',
    files('tests/test-agx-discard-cull2.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g14g']
    test(
      'asahi-' + chip + '-discard-cull2',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_discard_cull2_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_m5_discard_store_test = executable(
    'asahi-m5-discard-store',
    files('tests/test-agx-m5-discard-store.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g17s', 'g17s-kernel', 'g17d-kernel']
    test(
      'asahi-' + chip + '-m5-discard-store',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_discard_store_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_m5_xfb_cpu_test = executable(
    'asahi-m5-xfb-cpu',
    files('tests/test-agx-xfb-cpu.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g17s', 'g17s-kernel', 'g17d-kernel']
    test(
      'asahi-' + chip + '-m5-xfb-cpu',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_xfb_cpu_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_m5_swtnl_xfb_test = executable(
    'asahi-m5-swtnl-xfb',
    files('tests/test-agx-m5-swtnl-xfb.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g17s', 'g17s-kernel', 'g17d-kernel']
    test(
      'asahi-' + chip + '-m5-swtnl-xfb',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_swtnl_xfb_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_m5_swtnl_tgsi_test = executable(
    'asahi-m5-swtnl-tgsi',
    files('tests/test-agx-m5-swtnl-tgsi.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g17s', 'g17s-kernel', 'g17d-kernel']
    test(
      'asahi-' + chip + '-m5-swtnl-tgsi',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_swtnl_tgsi_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # What agx_swtnl_lower_for_draw() hands the TGSI interpreter.
  if with_any_opengl
    asahi_swtnl_lower_test = executable(
      'asahi-swtnl-lower',
      files('tests/test-agx-swtnl-lower.c', 'tests/swtnl-glsl.cpp',
            'tests/swtnl-glsl.h'),
      include_directories : [
        inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
        inc_virtio_gpu, inc_virtio_vdrm, inc_mesa, inc_glsl,
      ],
      dependencies : [
        idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
        idep_libagx_shaders_h, idep_xmlconfig,
      ],
      link_with : [
        libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
        libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
        libglsl, libglsl_standalone, libglsl_util,
      ],
      build_by_default : false,
    )
    test(
      'asahi-g17s-swtnl-lower',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_swtnl_lower_test,
      ],
      env : ['ASAHI_SHIM_CHIP=g17s', 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      priority : 10,
      timeout : 300,
      suite : ['asahi'],
    )
  endif

  asahi_m5_statistics_test = executable(
    'asahi-m5-statistics',
    files('tests/test-agx-m5-statistics.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  # The draw module has two ways to run the stages: with LLVM and without.
  foreach llvm : ['true', 'false']
    test(
      'asahi-g17s-kernel-m5-statistics' + (llvm == 'true' ? '' : '-no-llvm'),
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_statistics_test,
      ],
      env : ['ASAHI_SHIM_CHIP=g17s-kernel', 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true', 'DRAW_USE_LLVM=' + llvm],
      suite : ['asahi'],
      timeout : 120,
    )
  endforeach

  asahi_m5_compute_scratch_test = executable(
    'asahi-m5-compute-scratch',
    files('tests/test-agx-m5-compute-scratch.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g17s', 'g17s-kernel', 'g17d-kernel']
    test(
      'asahi-' + chip + '-m5-compute-scratch',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_compute_scratch_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_m5_compute_commands_test = executable(
    'asahi-m5-compute-commands',
    files('tests/test-agx-m5-compute-commands.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g17s-kernel', 'g17d-kernel']
    test(
      'asahi-' + chip + '-m5-compute-commands',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_compute_commands_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # What a part of more than one die selects in Gallium's compute launches, and
  # the depth of image stores that M5 parts without a layer operand describe as
  # 3D. g17s is the single-die part with that operand.
  asahi_m5_multi_die_test = executable(
    'asahi-m5-multi-die',
    files('tests/test-agx-m5-multi-die.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g17s', 'g17s-kernel', 'g17d', 'g17d-kernel']
    test(
      'asahi-' + chip + '-m5-multi-die',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_multi_die_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_m5_compression_test = executable(
    'asahi-m5-compression',
    files('tests/test-agx-m5-compression.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  # Every submission passes the M5 kernel's checks, with and without the
  # compressed multisample ZLS feature bits, and a refused one fails the run.
  foreach msaa_zls : ['on', 'off']
    test(
      'asahi-g17s-kernel-m5-compression-msaa-zls-' + msaa_zls,
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_compression_test,
      ],
      env : ['ASAHI_SHIM_CHIP=g17s-kernel', 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'] +
            (msaa_zls == 'off' ? ['ASAHI_SHIM_NO_M5_MSAA_ZLS_COMPRESSION=1'] : []),
      suite : ['asahi'],
    )
  endforeach
  test(
    'asahi-g18g-depth-compression',
    prog_python,
    args : [
      files('tests/run-shim.py'), libasahi_noop_drm_shim,
      asahi_m5_compression_test,
    ],
    env : ['ASAHI_SHIM_CHIP=g18g', 'ASAHI_GL_NOOP_SHIM=1',
           'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
           'MESA_SHADER_CACHE_DISABLE=true'],
    suite : ['asahi'],
  )

  asahi_g18g_color_compression_test = executable(
    'asahi-g18g-color-compression',
    files('tests/test-agx-g18g-color-compression.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  test(
    'asahi-g18g-color-compression',
    prog_python,
    args : [
      files('tests/run-shim.py'), libasahi_noop_drm_shim,
      asahi_g18g_color_compression_test,
    ],
    env : ['ASAHI_SHIM_CHIP=g18g', 'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
           'MESA_SHADER_CACHE_DISABLE=true'],
    suite : ['asahi'],
  )

  asahi_g18g_fp16_test = executable(
    'asahi-g18g-fp16',
    files('tests/test-agx-g18g-fp16.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  test(
    'asahi-g18g-fp16',
    prog_python,
    args : [
      files('tests/run-shim.py'), libasahi_noop_drm_shim,
      asahi_g18g_fp16_test,
    ],
    env : ['ASAHI_SHIM_CHIP=g18g', 'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
           'DRIRC_CONFIGDIR=' + meson.current_source_dir(),
           'MESA_SHADER_CACHE_DISABLE=true'],
    suite : ['asahi'],
  )

  asahi_m5_primitive_budget_test = executable(
    'asahi-m5-primitive-budget',
    files('tests/test-agx-m5-primitive-budget.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  # M5 tessellates in the draw module if that has LLVM, otherwise on the GPU.
  foreach llvm : ['true', 'false']
    test(
      'asahi-g17s-kernel-m5-primitive-budget' + (llvm == 'true' ? '' : '-no-llvm'),
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_primitive_budget_test,
      ],
      env : ['ASAHI_SHIM_CHIP=g17s-kernel', 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true', 'DRAW_USE_LLVM=' + llvm],
      suite : ['asahi'],
    )
  endforeach

  test(
    'asahi-g17p-texture-crawl',
    executable(
      'asahi-g17p-texture-crawl',
      files('tests/test-agx-g17p-texture-crawl.c'),
      include_directories : [
        inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
        inc_virtio_gpu, inc_virtio_vdrm,
      ],
      dependencies : [
        idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
        idep_libagx_shaders_h, idep_xmlconfig,
      ],
      link_with : [
        libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
        libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
      ],
    ),
    suite : ['asahi'],
  )
  test(
    'asahi-g17p-shadow-border',
    executable(
      'asahi-g17p-shadow-border',
      files('tests/test-agx-g17p-shadow-border.c'),
      include_directories : [
        inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
        inc_virtio_gpu, inc_virtio_vdrm,
      ],
      dependencies : [
        idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
        idep_libagx_shaders_h, idep_xmlconfig,
      ],
      link_with : [
        libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
        libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
      ],
    ),
    suite : ['asahi'],
  )

  asahi_vs_query_test = executable(
    'asahi-vs-query',
    files('tests/test-agx-vs-query.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )

  foreach chip : ['g13g', 'g15c', 'g15s', 'g17p', 't6041']
    foreach mode : ['vs', 'query']
      test(
        'asahi-' + chip + '-gallium-' + mode,
        prog_python,
        args : [
          files('tests/run-shim.py'),
          libasahi_noop_drm_shim,
          asahi_vs_query_test,
          mode,
        ],
        env : [
          'ASAHI_SHIM_CHIP=' + chip,
          'ASAHI_MESA_DEBUG=perf',
          'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
        ],
        suite : ['asahi'],
      )
    endforeach
  endforeach

  # The "query" mode runs this one on the older chips
  test(
    'asahi-g17s-gallium-query-paused-fs-invocations',
    prog_python,
    args : [
      files('tests/run-shim.py'),
      libasahi_noop_drm_shim,
      asahi_vs_query_test,
      'query-paused-fs-invocations',
    ],
    env : ['ASAHI_SHIM_CHIP=g17s'],
    suite : ['asahi'],
  )

  asahi_g17p_blit_test = executable(
    'asahi-g17p-blit',
    files('tests/test-agx-g17p-blit.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libagx3b_disasm, libgallium,
      libgalliumvl_stub,
    ],
  )

  asahi_priority_test = executable(
    'asahi-priority',
    files('tests/test-agx-priority.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach policy : ['allow', 'deny', 'once']
    test(
      'asahi-priority-' + policy,
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_priority_test],
      env : ['ASAHI_SHIM_CHIP=g13g'] + (policy == 'allow' ? [] : ['ASAHI_SHIM_HIGH_PRIORITY=' + policy]),
      suite : ['asahi'],
    )
  endforeach

  asahi_lazy_queue_test = executable(
    'asahi-lazy-queue',
    files('tests/test-agx-lazy-queue.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g17p']
    test(
      'asahi-lazy-queue-' + chip,
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_lazy_queue_test],
      env : ['ASAHI_SHIM_CHIP=' + chip],
      suite : ['asahi'],
    )
  endforeach

  test(
    'asahi-priority-shared',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_priority_test],
    env : ['ASAHI_SHIM_CHIP=g13g', 'ASAHI_MESA_DEBUG=1queue'],
    suite : ['asahi'],
  )

  if with_egl and with_glvnd
    asahi_egl_priority_test = executable(
      'asahi-egl-priority',
      files('tests/test-agx-egl-priority.c'),
      include_directories : [inc_include],
      dependencies : [dep_dl],
    )
    foreach policy : ['allow', 'deny', 'once']
      test(
        'asahi-egl-priority-' + policy,
        prog_python,
        args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_egl_priority_test],
        env : [
          'ASAHI_SHIM_CHIP=g13g',
          '__EGL_VENDOR_LIBRARY_FILENAMES=' + join_paths(meson.project_build_root(), 'src/egl/devenv_glvnd_egl.json'),
        ] + (policy == 'allow' ? [] : ['ASAHI_SHIM_HIGH_PRIORITY=' + policy]),
        suite : ['asahi'],
      )
    endforeach

    asahi_noop_gl_test = executable(
      'asahi-noop-gl',
      files('tests/test-agx-noop-gl.c'),
      include_directories : [inc_include],
      dependencies : [dep_dl],
    )
    test(
      'asahi-noop-gl',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_noop_gl_test],
      env : [
        'ASAHI_SHIM_CHIP=g13g',
        'GALLIUM_NOOP=1',
        '__EGL_VENDOR_LIBRARY_FILENAMES=' + join_paths(meson.project_build_root(), 'src/egl/devenv_glvnd_egl.json'),
      ],
      suite : ['asahi'],
    )

    # The state tracker does this for a driver without clip planes, and that
    # is the same on every chip.
    asahi_clip_distance_enable_test = executable(
      'asahi-clip-distance-enable',
      files('tests/test-agx-clip-distance-enable.c'),
      include_directories : [inc_include],
      dependencies : [dep_dl],
    )
    test(
      'asahi-clip-distance-enable',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_clip_distance_enable_test],
      env : [
        'ASAHI_SHIM_CHIP=g13g',
        'GALLIUM_NOOP=1',
        'MESA_SHADER_CACHE_DISABLE=true',
        '__EGL_VENDOR_LIBRARY_FILENAMES=' + join_paths(meson.project_build_root(), 'src/egl/devenv_glvnd_egl.json'),
      ],
      suite : ['asahi'],
    )

    asahi_clear_layers_test = executable(
      'asahi-clear-layers',
      files('tests/test-agx-clear-layers.c'),
      include_directories : [inc_include],
      dependencies : [dep_dl, dep_libdrm],
      export_dynamic : true,
    )
    foreach chip : ['g13g', 'g15g', 'g16s', 'g17p', 'g17s', 'g18g']
      test(
        'asahi-' + chip + '-clear-layers',
        prog_python,
        args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_clear_layers_test]
               + (chip == 'g17s' ? ['one-layer-renders'] : []),
        env : [
          'ASAHI_SHIM_CHIP=' + chip,
          'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
          'MESA_SHADER_CACHE_DISABLE=true',
          '__EGL_VENDOR_LIBRARY_FILENAMES=' + join_paths(meson.project_build_root(), 'src/egl/devenv_glvnd_egl.json'),
        ],
        suite : ['asahi'],
      )
    endforeach
  endif

  asahi_submit_test = executable(
    'asahi-submit',
    files('tests/test-agx-submit.c'),
    link_args : ['-Wl,--wrap=drmSyncobjWait', '-Wl,--wrap=drmSyncobjSignal',
                 '-Wl,--wrap=drmIoctl', '-Wl,--wrap=poll'],
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  asahi_submit_retirement_test = executable(
    'asahi-submit-retirement',
    files('tests/test-agx-submit-retirement.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach scenario : [
    ['split-pending', '0'],
    ['split-completed', '1'],
    ['mixed-pending', '2'],
    ['mixed-completed', '3'],
    ['first-ioctl-failure', '4'],
    ['prepublication-no-fence', '5'],
    ['stale-output-generation', '6'],
    ['completed-error-fence', '7'],
    ['first-ioctl-partial', '8'],
    ['split-wait-error', '9'],
    ['mixed-wait-error', '10'],
    ['publication-probe-error', '11'],
    ['interrupted-wait', '12'],
  ]
    test(
      'asahi-g17p-submit-retirement-' + scenario[0],
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim,
              asahi_submit_retirement_test, scenario[1]],
      env : ['ASAHI_SHIM_CHIP=g17p'],
      suite : ['asahi'],
    )
  endforeach

  asahi_async_fence_test = executable(
    'asahi-async-fence',
    files('tests/test-agx-async-fence.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig, dep_dl,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  test(
    'asahi-g17p-async-fence',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_async_fence_test],
    env : ['ASAHI_SHIM_CHIP=g17p'],
    suite : ['asahi'],
  )

  asahi_idle_mem_test = executable(
    'asahi-idle-mem',
    files('tests/test-agx-idle-mem.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig, dep_dl,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach run : [
    ['g13g', []],
    ['g17p', []],
    ['g18g', ['ASAHI_GL_NOOP_SHIM=1', 'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1']],
  ]
    test(
      'asahi-' + run[0] + '-idle-mem',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_idle_mem_test],
      env : ['ASAHI_SHIM_CHIP=' + run[0], 'MESA_SHADER_CACHE_DISABLE=true'] + run[1],
      suite : ['asahi'],
    )
  endforeach

  foreach chip : ['g13g', 'g15s', 'g16g', 'g17p', 't6041']
    test(
      'asahi-' + chip + '-gallium-submit',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_submit_test],
      env : ['ASAHI_SHIM_CHIP=' + chip],
      suite : ['asahi'],
    )
  endforeach
  test(
    'asahi-g17s-gallium-stage-prefixes',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_submit_test,
            'stage-prefixes'],
    env : ['ASAHI_SHIM_CHIP=g17s-kernel'],
    suite : ['asahi'],
  )
  foreach run : [
    ['g13g', []],
    ['g15s', []],
    ['g16g', []],
    ['g17p', []],
    ['g17s-kernel', []],
    ['g18g', ['ASAHI_GL_NOOP_SHIM=1', 'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1']],
  ]
    test(
      'asahi-' + run[0] + '-gallium-explicit-barriers',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim,
              asahi_submit_test, 'explicit-barriers'],
      env : ['ASAHI_SHIM_CHIP=' + run[0], 'MESA_SHADER_CACHE_DISABLE=true'] + run[1],
      suite : ['asahi'],
    )
  endforeach
  foreach profile, sync_env : {
    'g17s-kernel' : ['ASAHI_SHIM_CHIP=g17s-kernel'],
    't6041' : ['ASAHI_SHIM_CHIP=t6041'],
    'aurora-g17s' : ['ASAHI_SHIM_AURORA=1', 'ASAHI_SHIM_AURORA_FEAT=0x3'],
  }
    test(
      'asahi-' + profile + '-gallium-server-wait',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_submit_test,
              'server-wait'],
      env : sync_env,
      suite : ['asahi'],
    )
    foreach prior : ['read', 'write']
      test(
        'asahi-' + profile + '-gallium-memory-barrier-after-' + prior,
        prog_python,
        args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_submit_test,
                'memory-barrier', prior],
        env : sync_env,
        suite : ['asahi'],
      )
    endforeach
  endforeach

  test(
    'asahi-g18g-single-compute-acquire',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim,
            asahi_submit_test, 'single-compute-acquire'],
    env : ['ASAHI_SHIM_CHIP=g18g'],
    suite : ['asahi'],
  )
  test(
    'asahi-g18g-compute-resources',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim,
            asahi_submit_test, 'g18-compute-resources'],
    env : ['ASAHI_SHIM_CHIP=g18g'],
    suite : ['asahi'],
  )
  test(
    'asahi-g18g-indirect-sync',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim,
            asahi_submit_test, 'g18-indirect-sync'],
    env : ['ASAHI_SHIM_CHIP=g18g'],
    suite : ['asahi'],
  )
  foreach name, zls_env : {
    'agx3b-zls-depth-only' : ['ASAHI_SHIM_CHIP=g16g'],
    'agx3b-g15g-zls-depth-only' : ['ASAHI_SHIM_CHIP=g15g'],
    'agx3b-g17p-zls-depth-only' : ['ASAHI_SHIM_CHIP=g17p'],
    'agx3c-zls-depth-only' : ['ASAHI_SHIM_CHIP=g17s-kernel', 'ASAHI_SHIM_M5_EXPECT_VALID=1'],
    'agx3d-zls-depth-only' : ['ASAHI_SHIM_CHIP=g18g'],
  }
    test(
      'asahi-' + name,
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim,
              asahi_submit_test, 'zls-depth-only'],
      env : zls_env,
      suite : ['asahi'],
    )
  endforeach

  asahi_threaded_context_test = executable(
    'asahi-threaded-context',
    files('tests/test-agx-threaded-context.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g16g', 'g17p']
    test(
      'asahi-' + chip + '-threaded-context',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_threaded_context_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # The shim has to be preloaded before libc's open(), so the test runs the
  # binary through a wrapper that sets LD_PRELOAD and the chip selector.
  foreach chip : ['g13g', 'g17p', 't6041']
    test(
      'asahi-' + chip + '-gallium-xfb-program',
      prog_python,
      args : [
        files('tests/run-shim.py'),
        libasahi_noop_drm_shim,
        asahi_g17p_blit_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'AGX_TEST_XFB_COPY_PROGRAM=1',
      ],
      suite : ['asahi'],
    )

    # Linked-program vertex output shapes: clip distances and multiple user
    # varyings must reach the AGX3 vertex writeout with inlined UVS indices.
    test(
      'asahi-' + chip + '-gallium-vertex-output-shapes',
      prog_python,
      args : [
        files('tests/run-shim.py'),
        libasahi_noop_drm_shim,
        asahi_g17p_blit_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'AGX_TEST_VERTEX_OUTPUT_SHAPES=1',
      ],
      suite : ['asahi'],
    )
  endforeach

  foreach chip : ['g13g', 'g15g', 'g15s', 'g16g', 'g17p', 't6041', 'g17s', 'g18g']
    test(
      'asahi-' + chip + '-gallium-interchange-shared-bo',
      prog_python,
      args : [
        files('tests/run-shim.py'),
        libasahi_noop_drm_shim,
        asahi_g17p_blit_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'AGX_TEST_INTERCHANGE_SHARED_BO=1',
        'ASAHI_SHIM_G18_COMPUTE_RESOURCES=1', 'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
      ],
      suite : ['asahi'],
    )
  endforeach

  # Only the M5 build of libagx has the AX12 and AX03 decode programs.
  foreach chip : ['g13g', 'g17p', 'g17s']
    test(
      'asahi-' + chip + '-gallium-video-interchange-export',
      prog_python,
      args : [
        files('tests/run-shim.py'),
        libasahi_noop_drm_shim,
        asahi_g17p_blit_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'AGX_TEST_VIDEO_INTERCHANGE_EXPORT=1',
      ] + (chip == 'g17s' ? ['AGX_TEST_VIDEO_INTERCHANGE_IMPORTS=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  foreach chip : ['g15s', 'g16g', 'g17p', 'g17s', 'g18g']
    test(
      'asahi-' + chip + '-gallium-filtered-mipmap',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_g17p_blit_test],
      env : [
        'ASAHI_SHIM_CHIP=' + chip, 'AGX_TEST_FILTERED_MIPMAP=1',
        'ASAHI_SHIM_G18_COMPUTE_RESOURCES=1', 'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  test(
    'asahi-g17s-gallium-mipmap',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_g17p_blit_test],
    env : ['ASAHI_SHIM_CHIP=g17s', 'AGX_TEST_MIPMAP_HW=1'],
    suite : ['asahi'],
  )

  foreach chip : ['g17p', 't6041']
    test(
      'asahi-' + chip + '-gallium-blit',
      prog_python,
      args : [
        files('tests/run-shim.py'),
        libasahi_noop_drm_shim,
        asahi_g17p_blit_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
        'ASAHI_SHIM_G17P_EXPECT_COMPUTE=1',
        'ASAHI_SHIM_G17P_EXPECT_STRONG_COMPUTE_BARRIER=1',
      ],
      suite : ['asahi'],
    )
  endforeach

  foreach chip : ['g13g', 'g17p']
    test(
      'asahi-' + chip + '-gallium-fast-clear',
      prog_python,
      args : [
        files('tests/run-shim.py'),
        libasahi_noop_drm_shim,
        asahi_g17p_blit_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'AGX_TEST_FAST_CLEAR_HW=1',
      ],
      suite : ['asahi'],
    )
  endforeach

  test(
    'asahi-g17p-gallium-blit-encode',
    prog_python,
    args : [
      files('tests/run-shim.py'),
      libasahi_noop_drm_shim,
      asahi_g17p_blit_test,
    ],
    env : [
      'ASAHI_SHIM_CHIP=g17p',
      'AGX_G17P_BLIT_REQUIRE_ENCODE=1',
    ],
    suite : ['asahi'],
  )

  asahi_desc_cache_test = executable(
    'asahi-desc-cache',
    files('tests/test-agx-desc-cache.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g15g', 'g16g', 'g17p', 'g17s', 'g18g']
    test(
      'asahi-' + chip + '-desc-cache',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_desc_cache_test],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_MESA_DEBUG=verify',
        'MESA_SHADER_CACHE_DISABLE=true',
      ] + (chip == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  foreach chip : ['g14g', 'g17p']
    test(
      'asahi-' + chip + '-zero-lod-bias',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_zero_lod_bias_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  foreach chip : ['g13g', 'g17p', 'g17s']
    test(
      'asahi-' + chip + '-reload-elision',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_reload_elision_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # Triangles of which only the edges or the corners are drawn.
  asahi_polygon_mode_test = executable(
    'asahi-polygon-mode',
    files('tests/test-agx-polygon-mode.c'),
    link_args : ['-Wl,--wrap=agx_hal200_draw_state_pack_bind_group',
                 '-Wl,--wrap=agx_ppp_hal300_graphics_core_pack'],
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g16s', 'g17p',
                  'g17s', 'g17s-kernel', 'g17d-kernel', 'g18g']
    test(
      'asahi-' + chip + '-polygon-mode',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_polygon_mode_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'] +
            (chip == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1',
                               'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  # The corners of triangles if the shader sets their size.
  asahi_corner_point_size_test = executable(
    'asahi-corner-point-size',
    files('tests/test-agx-corner-point-size.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  # On M5, the draw module has two ways to run the shaders: with LLVM and
  # without.
  foreach run : [['g13g', 'true'], ['g14g', 'true'], ['g15g', 'true'],
                 ['g15s', 'true'], ['g16g', 'true'], ['g16s', 'true'],
                 ['g17p', 'true'], ['g17s', 'true'], ['g17s-kernel', 'true'],
                 ['g17s-kernel', 'false'], ['g17d-kernel', 'true'],
                 ['g18g', 'true']]
    test(
      'asahi-' + run[0] + '-corner-point-size' +
        (run[1] == 'true' ? '' : '-no-llvm'),
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_corner_point_size_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + run[0], 'MESA_SHADER_CACHE_DISABLE=true',
             'DRAW_USE_LLVM=' + run[1]] +
            (run[0] in ['g17s-kernel', 'g17d-kernel']
                ? ['ASAHI_SHIM_M5_EXPECT_VALID=1'] : []) +
            (run[0] == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1',
                                 'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1'] : []),
      suite : ['asahi'],
      timeout : 120,
    )
  endforeach

  # A clear keeps all its parts if one of them submits the batch.
  asahi_clear_submit_test = executable(
    'asahi-clear-submit',
    files('tests/test-agx-clear-submit.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g15g', 'g15s', 'g16g', 'g16s', 'g17p', 'g17s',
                  'g17s-kernel', 'g17d-kernel', 'g18g']
    test(
      'asahi-' + chip + '-clear-submit',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_clear_submit_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'] +
            (chip == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1',
                               'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  asahi_zs_layers_test = executable(
    'asahi-zs-layers',
    files('tests/test-agx-zs-layers.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g15g', 'g15s', 'g16g', 'g16s', 'g17p', 'g17s',
                  'g17s-kernel', 'g17d-kernel', 'g18g']
    test(
      'asahi-' + chip + '-zs-layers',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_zs_layers_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'] +
            (chip == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1',
                               'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  asahi_clear_texture_test = executable(
    'asahi-clear-texture',
    files('tests/test-agx-clear-texture.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g15g', 'g15s', 'g16g', 'g16s', 'g17p', 'g17s',
                  'g17s-kernel', 'g17d-kernel', 'g18g']
    test(
      'asahi-' + chip + '-clear-texture',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_clear_texture_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'] +
            (chip == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1',
                               'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  asahi_multidraw_ioto_test = executable(
    'asahi-multidraw-ioto',
    files('tests/test-agx-multidraw-ioto.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s', 'g18g']
    test(
      'asahi-' + chip + '-multidraw-ioto',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_multidraw_ioto_test],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_MESA_DEBUG=perf',
        'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
        'MESA_SHADER_CACHE_DISABLE=true',
      ] + (chip == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  asahi_viewport_edge_test = executable(
    'asahi-viewport-edge',
    files('tests/test-agx-viewport-edge.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'asahi-' + chip + '-viewport-edge',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_viewport_edge_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'] +
            (chip == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  # Draws in viewports that the hardware cannot take.
  asahi_viewport_range_test = executable(
    'asahi-viewport-range',
    files('tests/test-agx-viewport-range.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  # M5 tessellates in the draw module if that has LLVM, otherwise on the GPU.
  foreach config : [
    ['g13g', []], ['g14g', []], ['g15s', []], ['g16g', []], ['g17p', []],
    ['g18g', ['ASAHI_GL_NOOP_SHIM=1']], ['g17s-kernel', []],
    ['g17s-kernel', ['DRAW_USE_LLVM=false']],
  ]
    test(
      'asahi-' + config[0] +
        (config[1].contains('DRAW_USE_LLVM=false') ? '-gpu' : '') +
        '-viewport-range',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_viewport_range_test],
      env : ['ASAHI_SHIM_CHIP=' + config[0], 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'] + config[1],
      timeout : 120,
      suite : ['asahi'],
    )
  endforeach

  # The units of glPolygonOffset() with each depth format.
  asahi_depth_bias_test = executable(
    'asahi-depth-bias',
    files('tests/test-agx-depth-bias.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g14g', 'g15g', 'g15s', 'g16g', 'g17p', 'g17s',
                  'g18g']
    test(
      'asahi-' + chip + '-depth-bias',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_depth_bias_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'] +
            (chip == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1',
                               'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  # What a pass clears survives if the hardware splits the pass.
  asahi_split_clear_test = executable(
    'asahi-split-clear',
    files('tests/test-agx-split-clear.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g15g', 'g15s', 'g16g', 'g16s', 'g17p', 'g17s',
                  'g18g']
    test(
      'asahi-' + chip + '-split-clear',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_split_clear_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'] +
            (chip == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1',
                               'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  asahi_multisample_off_test = executable(
    'asahi-multisample-off',
    files('tests/test-agx-multisample-off.c'),
    link_args : ['-Wl,--wrap=agx_hal200_draw_state_pack_bind_group',
                 '-Wl,--wrap=agx_ppp_hal300_graphics_core_pack'],
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g15g', 'g15s', 'g16g', 'g16s', 'g17p', 'g17s',
                  'g18g']
    test(
      'asahi-' + chip + '-multisample-off',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_multisample_off_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'] +
            (chip == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1',
                               'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  asahi_repeat_draw_test = executable(
    'asahi-repeat-draw',
    files('tests/test-agx-repeat-draw.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g15g', 'g16g', 'g17p']
    test(
      'asahi-' + chip + '-repeat-draw',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_repeat_draw_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_msaa_primitives_test = executable(
    'asahi-msaa-primitives',
    files('tests/test-agx-msaa-primitives.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g17p', 'g17s', 'g18g']
    test(
      'asahi-' + chip + '-msaa-primitives',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_msaa_primitives_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'] +
            (chip == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1',
                               'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  foreach chip : ['g13g', 'g15s', 'g16g', 'g17p', 'g17s', 'g17s-kernel', 'g17d-kernel']
    test(
      'asahi-' + chip + '-image-copy-buffer',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_image_copy_buffer_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_g15_compute_preamble_test = executable(
    'asahi-g15-compute-preamble',
    files('tests/test-agx-g15-compute-preamble.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  test(
    'asahi-g15g-compute-preamble-legacy',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_g15_compute_preamble_test],
    env : ['ASAHI_SHIM_CHIP=g15g', 'MESA_SHADER_CACHE_DISABLE=true'],
    suite : ['asahi'],
  )
  test(
    'asahi-g15g-compute-preamble-spill',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_g15_compute_preamble_test],
    env : ['ASAHI_SHIM_CHIP=g15g', 'ASAHI_SHIM_G15G_TI_SPILL_LAUNCH=1', 'MESA_SHADER_CACHE_DISABLE=true'],
    suite : ['asahi'],
  )

  asahi_shared_image_bind_test = executable(
    'asahi-shared-image-bind',
    files('tests/test-agx-shared-image-bind.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g14g', 'g15g']
    foreach bind : ['image-load', 'image-load-r32ui', 'image-store',
                    'texture-r32ui', 'render-r32ui', 'blit-r32ui']
      test(
        'asahi-' + chip + '-shared-' + bind,
        prog_python,
        args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_shared_image_bind_test, bind],
        env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
        suite : ['asahi'],
      )
    endforeach
  endforeach

  asahi_renderer_name_test = executable(
    'asahi-renderer-name',
    files('tests/test-agx-renderer-name.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g14g', 'g15g', 'g16g', 'g16s', 'g17p', 'g17s', 'g18g']
    test(
      'asahi-' + chip + '-renderer-name',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_renderer_name_test],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'DRIRC_CONFIGDIR=' + meson.current_source_dir(),
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  asahi_staging_composite_test = executable(
    'asahi-staging-composite',
    files('tests/test-agx-staging-composite.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g14g', 'g15g', 'g16g', 'g16s', 'g17p', 'g17s']
    test(
      'asahi-' + chip + '-staging-composite',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_staging_composite_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_vbo_disk_cache_test = executable(
    'asahi-vbo-disk-cache',
    files('tests/test-agx-vbo-disk-cache.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g17p', 'g17s']
    test(
      'asahi-' + chip + '-vbo-disk-cache',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_vbo_disk_cache_test],
      env : ['ASAHI_SHIM_CHIP=' + chip],
      suite : ['asahi'],
    )
  endforeach

  asahi_shade_model_uvs_test = executable(
    'asahi-shade-model-uvs',
    files('tests/test-agx-shade-model-uvs.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g17p', 'g17s', 'g18g']
    test(
      'asahi-' + chip + '-shade-model-uvs',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_shade_model_uvs_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_tess_primitive_id_test = executable(
    'asahi-tess-primitive-id',
    files('tests/test-agx-tess-primitive-id.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  # M5 tessellates in the draw module if that has LLVM, otherwise on the GPU.
  foreach config : [
    ['g13g', []], ['g14g', []], ['g15s', []], ['g16g', []], ['g17p', []],
    ['g18g', []], ['g17s-kernel', []],
    ['g17s-kernel', ['DRAW_USE_LLVM=false']],
  ]
    test(
      'asahi-' + config[0] + (config[1].length() > 0 ? '-gpu' : '') + '-tess-primitive-id',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_tess_primitive_id_test],
      env : ['ASAHI_SHIM_CHIP=' + config[0], 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'] + config[1],
      timeout : 120,
      suite : ['asahi'],
    )
  endforeach

  asahi_draw_oom_test = executable(
    'asahi-draw-oom',
    files('tests/test-agx-draw-oom.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g14g', 'g15s', 'g16g', 'g17p']
    foreach draw : ['tess', 'tess-indirect', 'tess-gs', 'gs', 'gs-indirect',
                    'gs-restart']
      test(
        'asahi-' + chip + '-draw-oom-' + draw,
        prog_python,
        args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_draw_oom_test, draw],
        env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
        suite : ['asahi'],
      )
    endforeach
  endforeach
  # The shim cannot run indirect draws on M5 and M6.
  foreach chip : ['g17s-kernel', 'g18g']
    foreach draw : ['tess', 'tess-gs', 'gs', 'gs-restart']
      test(
        'asahi-' + chip + '-draw-oom-' + draw,
        prog_python,
        args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_draw_oom_test, draw],
        env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
               'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1', 'MESA_SHADER_CACHE_DISABLE=true'],
        suite : ['asahi'],
      )
    endforeach
  endforeach

  asahi_point_coord_test = executable(
    'asahi-point-coord',
    files('tests/test-agx-point-coord.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g17p', 'g17s', 'g17s-kernel', 'g17d-kernel', 'g18g']
    test(
      'asahi-' + chip + '-point-coord',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_point_coord_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'] +
            (chip == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1',
                               'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  asahi_g17g_unused_varyings_test = executable(
    'asahi-g17g-unused-varyings',
    files('tests/test-agx-g17g-unused-varyings.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g17s', 'g17s-kernel', 'g17d-kernel', 'g18g']
    test(
      'asahi-' + chip + '-g17g-unused-varyings',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_g17g_unused_varyings_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_hal300_depth_mode_test = executable(
    'asahi-hal300-depth-mode',
    files('tests/test-agx-hal300-depth-mode.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g17s', 'g17s-kernel', 'g17d-kernel', 'g18g']
    test(
      'asahi-' + chip + '-hal300-depth-mode',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_hal300_depth_mode_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_hal300_point_origin_test = executable(
    'asahi-hal300-point-origin',
    files('tests/test-agx-hal300-point-origin.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g17s', 'g17s-kernel', 'g17d-kernel', 'g18g']
    test(
      'asahi-' + chip + '-hal300-point-origin',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_hal300_point_origin_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_gen9_compressed_meta_init_test = executable(
    'asahi-gen9-compressed-meta-init',
    files('tests/test-agx-gen9-compressed-meta-init.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g15g', 'g16g', 'g17p', 't6041', 'g17s', 'g18g']
    test(
      'asahi-' + chip + '-gen9-compressed-meta-init',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_gen9_compressed_meta_init_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
      ] + (chip == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  asahi_server_wait_upload_test = executable(
    'asahi-server-wait-upload',
    files('tests/test-agx-server-wait-upload.c'),
    link_args : ['-Wl,--wrap=poll'],
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g16g', 'g17p', 'g17s-kernel', 'g17d-kernel', 'g18g']
    test(
      'asahi-' + chip + '-server-wait-upload',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_server_wait_upload_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'MESA_SHADER_CACHE_DISABLE=true',
      ] + (chip == 'g18g' ? [
        'ASAHI_GL_NOOP_SHIM=1',
        'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
      ] : []),
      suite : ['asahi'],
    )
  endforeach

  asahi_opencl_compute_test = executable(
    'asahi-opencl-compute',
    files('tests/test-agx-opencl-compute.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g15g', 'g16g', 'g17p', 'g17s', 'g17s-kernel', 'g18g']
    test(
      'asahi-' + chip + '-opencl-compute',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_opencl_compute_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_SHIM_M5_EXPECT_VALID=1',
        'MESA_SHADER_CACHE_DISABLE=true',
      ] + (chip == 'g18g' ? [
        'ASAHI_GL_NOOP_SHIM=1',
        'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1',
      ] : []),
      suite : ['asahi'],
    )
  endforeach

  asahi_shareable_shaders_test = executable(
    'asahi-shareable-shaders',
    files('tests/test-agx-shareable-shaders.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, dep_thread,
      idep_libagx, idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach run : [
    ['g13g', []],
    ['g15g', []],
    ['g16g', []],
    ['g17p', []],
    ['g17s', []],
    ['g17s', ['DRAW_USE_LLVM=false']],
    ['g17s-kernel', []],
    ['g18g', ['ASAHI_GL_NOOP_SHIM=1', 'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1']],
  ]
    test(
      'asahi-' + run[0] +
        (run[1].contains('DRAW_USE_LLVM=false') ? '-no-llvm' : '') +
        '-shareable-shaders',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_shareable_shaders_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + run[0],
        'ASAHI_SHIM_M5_EXPECT_VALID=1',
        'MESA_SHADER_CACHE_DISABLE=true',
      ] + run[1],
      suite : ['asahi'],
      timeout : 120,
    )
  endforeach

  asahi_gl_correctness_test = executable(
    'asahi-gl-correctness',
    files('tests/test-agx-gl-correctness.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach run : [
    ['g16g', []],
    ['g17p', []],
    ['g17s', []],
    ['g17s', ['DRAW_USE_LLVM=false']],
    ['g17s-kernel', []],
    ['g17s-kernel', ['DRAW_USE_LLVM=false']],
    ['g18g', ['ASAHI_GL_NOOP_SHIM=1', 'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1']],
  ]
    test(
      'asahi-' + run[0] +
        (run[1].contains('DRAW_USE_LLVM=false') ? '-no-llvm' : '') +
        '-gl-correctness',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_gl_correctness_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + run[0],
        'ASAHI_SHIM_M5_EXPECT_VALID=1',
        'MESA_SHADER_CACHE_DISABLE=true',
      ] + run[1],
      suite : ['asahi'],
    )
  endforeach

  asahi_sync_hardening_test = executable(
    'asahi-sync-hardening',
    files('tests/test-agx-sync-hardening.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, dep_thread, dep_dl,
      idep_libagx, idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach run : [
    ['g16g', []],
    ['g17p', []],
    ['g17s', []],
    ['g17s-kernel', []],
    ['g18g', ['ASAHI_GL_NOOP_SHIM=1', 'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1']],
  ]
    test(
      'asahi-' + run[0] + '-sync-hardening',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_sync_hardening_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + run[0],
        'MESA_SHADER_CACHE_DISABLE=true',
      ] + run[1],
      suite : ['asahi'],
    )
  endforeach

  asahi_gallium_medium_fixes_test = executable(
    'asahi-gallium-medium-fixes',
    files('tests/test-agx-gallium-medium-fixes.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, dep_dl, dep_thread,
      idep_libagx, idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  test(
    'asahi-g13g-gallium-medium-fixes',
    prog_python,
    args : [
      files('tests/run-shim.py'), libasahi_noop_drm_shim,
      asahi_gallium_medium_fixes_test,
    ],
    env : [
      'ASAHI_SHIM_CHIP=g13g',
      'MESA_SHADER_CACHE_DISABLE=true',
    ],
    suite : ['asahi'],
    timeout : 120,
  )

  asahi_mrt_fbfetch_test = executable(
    'asahi-mrt-fbfetch',
    files('tests/test-agx-mrt-fbfetch.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach run : [
    ['g16g', []],
    ['g17p', []],
    ['g17s', ['ASAHI_SHIM_M5_EXPECT_VALID=1']],
    ['g18g', ['ASAHI_GL_NOOP_SHIM=1', 'ASAHI_SHIM_G18G_ACCEPT_SUBMIT=1']],
  ]
    test(
      'asahi-' + run[0] + '-mrt-fbfetch',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_mrt_fbfetch_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + run[0],
        'MESA_SHADER_CACHE_DISABLE=true',
      ] + run[1],
      suite : ['asahi'],
    )
  endforeach
endif
