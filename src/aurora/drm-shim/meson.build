# Copyright 2019 Broadcom
# SPDX-License-Identifier: MIT

libasahi_noop_drm_shim = shared_library(
  'asahi_noop_drm_shim',
  ['asahi_noop.c', 'aurora_noop.c', 'asahi_g15s_stream_gate.c',
   'asahi_agx3b_stream_validator.c', 'asahi_agx3c_submit_gate.c'],
  objects : libasahi_decode.extract_objects(
    'agx3_cdm_decode_core.c',
    'agx_ioto_core.c',
    'agx_ppp_hal200_graphics_core.c',
    'agx_ppp_viewport_payload_core.c',
    'agx_ppp_w_clamp_cull2_core.c',
    'agx_vdm_barrier_core.c',
    'agx_vdm_decode_core.c',
    'agx_vdm_hal200_bind_tail_core.c',
    'agx_vdm_index_list_core.c',
    'agx_vdm_mesh_core.c',
    'agx_vdm_ppp_state_core.c',
    'agx_vdm_state_core.c',
    'agx_vdm_state_update_core.c',
    'agx_vdm_stream_link_core.c',
    'agx_vdm_stream_terminate_core.c',
    'agx_vdm_tessellate_core.c',
  ),
  include_directories: [inc_include, inc_src, inc_asahi],
  dependencies: [dep_drm_shim, dep_valgrind, idep_agx_pack],
  link_with : [libagx3b_disasm],
  gnu_symbol_visibility : 'hidden',
  install : true,
)

if with_tests
  aurora_kick_test = executable(
    'asahi-aurora-kick', 'test-aurora-kick.c',
    include_directories : [inc_include],
    dependencies : [dep_libdrm],
  )
  foreach features : ['0x3', '0x747', '0x10003', '0x10747']
    test(
      'asahi-aurora-kick-' + features, prog_python,
      args : [files('../../gallium/drivers/aurora/tests/run-shim.py'),
              libasahi_noop_drm_shim, aurora_kick_test],
      env : ['ASAHI_SHIM_AURORA=1', 'ASAHI_SHIM_AURORA_FEAT=' + features],
      suite : ['asahi'],
    )
  endforeach

  asahi_vm_limits_test = executable(
    'asahi-vm-limits', 'test-vm-limits.c',
    include_directories : [inc_include],
    dependencies : [dep_libdrm],
  )
  foreach hal : ['legacy', 'hal200']
    test(
      'asahi-vm-limits-' + hal, prog_python,
      args : [files('../../gallium/drivers/aurora/tests/run-shim.py'),
              libasahi_noop_drm_shim, asahi_vm_limits_test],
      env : ['ASAHI_SHIM_CHIP=g15g',
             'ASAHI_SHIM_G15G_HAL200=' + (hal == 'hal200' ? '1' : '0')],
      suite : ['asahi'],
    )
  endforeach

  asahi_g15_zls_gate_test = executable(
    'asahi-g15-zls-gate', 'test-g15-zls-gate.c',
    include_directories : [inc_include],
    dependencies : [dep_libdrm],
  )
  foreach chip : ['g15g', 'g15s', 'g15c']
    foreach mode : ['legacy', '27_2']
      test(
        'asahi-' + chip + '-zls-gate-' + mode, prog_python,
        args : [files('../../gallium/drivers/aurora/tests/run-shim.py'),
                libasahi_noop_drm_shim, asahi_g15_zls_gate_test],
        env : ['ASAHI_SHIM_CHIP=' + chip,
               (chip == 'g15g' ? 'ASAHI_SHIM_G15G_TI_SPILL_LAUNCH='
                               : 'ASAHI_SHIM_G15_TI_SPILL_LAUNCH=') +
               (mode == '27_2' ? '1' : '0'),
               'ASAHI_TEST_EXPECT_FULL_ZLS=' + (mode == '27_2' ? '1' : '0')],
        suite : ['asahi'],
      )
    endforeach
  endforeach
endif
