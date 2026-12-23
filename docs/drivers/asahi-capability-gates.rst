Capability gates across GPU generations
=======================================

Every chip-specific gate in the Asahi drivers (Borealis Vulkan, the Gallium
driver, the compiler and ``src/poly``) should answer one question: does the
hardware or the firmware running on it lack the feature? If the answer is
"it was only measured on one chip", the gate is a to-do, not a limit.

Rules:

* Gate on a measured capability, not on the chip id. Use firmware or kernel
  facts where they exist: ``drm_asahi_params_global.gpu_hal_generation``, the
  ``DRM_ASAHI_FEATURE_*`` bits, or the chip table and the predicates in
  ``agx_chip.h``.
* Write the reason next to the gate: the hardware unit, the firmware
  interface, or the measurement that showed the failure.
* A gate with no recorded reason, or one that says "until measured", is open
  work. Enable it, prove it with CTS and gpubench on one Mac per generation,
  and keep it only where it fails.

Generations: G13 (M1), G14 (M2), G15 (M3), G16G (M4), G17P (A18 Pro, M4 Pro,
M4 Max), G17G/S/C (M5), G18G (M6).

Shared-code gates that were not hardware limits
-----------------------------------------------

These gates were removed because the "chip-specific" behaviour was a bug in
shared code:

.. list-table::
   :header-rows: 1

   * - Gate
     - What it was
     - Change
   * - ``compact_levels`` in ``poly_nir_lower_tcs_with_options()``
     - Enabled for G17P only. On every other chip, a TCS writing
       ``gl_TessLevelOuter[gl_InvocationID]`` added the index to the varying
       slot instead of the component. The patch was culled and the TES never
       ran.
     - Compact addressing on every chip: Vulkan in mesa#1324, Gallium in
       mesa#1329.

Features opened to more generations
-----------------------------------

.. list-table::
   :header-rows: 1

   * - Feature
     - Gate basis
     - Status
   * - Ray queries on G13/G14 (M1, M2)
     - No ray-tracing unit, so traversal runs in software. Exposure is
       selected by ISA (``AGX_ISA_ENCODING_AGX2``).
     - mesa#1317
   * - Hardware ray tracing on G16G (M4)
     - The kernel advertises ``EXACT_PRIOR_BARRIERS | RENDER_RAY_QUERY``
       (acceleration structures only with ``BOUNDED_AS_BUILD``). Same GEN1
       runtime as G17P.
     - mesa#1327 (the ray-tracing commit from #577)
   * - CDM overlap split and coherent compute stores on G16G (M4)
     - None any more: every native AGX3 chip does both, as G17P does. G16G
       is AGX3B, so every ``stdev`` form has the coherent bit. Measured on a
       MacBook Air M4 (J713): no CTS transitions, compute gpubench 0.1-1.4%
       faster.
     - mesa#1369

G15 on 27.2 firmware
--------------------

Several G15 (M3) gates cite the older G15 command-stream generation (RTKit
2419): no CDM thread-invariant spill field in the compute launch, so no
native preamble, and none of the HAL200 compression contract. That reasoning
holds for the legacy firmware. On macOS 27.2 firmware the kernel runs G15G
on its g16 runtime (the HAL200 interface G16G uses), but still reports
``gpu_hal_generation == DRM_ASAHI_GPU_HAL_LEGACY``, so the HAL generation does
not tell the two firmwares apart. With a default kernel command line the
legacy M3 runtime does not start (it needs ``aurora.t8122_start=1``), so a
G15G with a GPU is a G15G on 27.2 firmware.

.. list-table::
   :header-rows: 1

   * - Feature on G15G
     - Gate basis
     - Status
   * - Native compute preambles and constant programs, HAL200 compute launch
       layout
     - ``DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH``, which the kernel reports
       when the firmware takes the launch that carries thread-invariant spill
       (``agx_dev_g15_spill_launch()``, ``agx_dev_native_compute_preamble()``).
       Compute only: fragment preambles and render constant programs stay on
       ``agx_chip_native_preamble()``.
     - Kernel linux#3603, Vulkan mesa#1335, Gallium mesa#1378 (compute)
       and mesa#1929 (fragment preambles, CProg inputs).
   * - Colour compression in GL (private single-sample, single-level,
       single-layer 2D colour, 8 bytes per pixel or less)
     - Chip (``agx_chip_gen9_color_compression()``); see the note on firmware
       above. Depth and stencil stay off: they carry their own ZLS metadata.
     - mesa#1341
   * - Triangle merging across fragment side effects
     - Chip (``AGX_QUIRK_TRI_MERGE_ACROSS_SIDE_EFFECTS``); same note.
     - mesa#1347 (both drivers)
   * - Colour compression in Vulkan (private 1x 2D colour)
     - Chip (``agx_chip_gen9_color_compression()``). The shared DRM modifier
       has a predicate of its own, ``agx_chip_gen9_interchange()``.
     - mesa#1352

Measured on a MacBook Air M3 (J615) on 27.2, with no regressions on G16G
(J713) or G17P rows. G15S and G15C (M3 Pro, M3 Max) are not measured yet and
keep today's paths. If the legacy M3 runtime ever starts by default, the two
chip-keyed rows need a firmware fact as well.

Capabilities opened in December
-------------------------------

G15G, G15S and G16G have the same set as G17P, each enabled after a hardware
row on that chip. Since mesa#2817 the predicates in ``agx_chip.h`` answer for
all native AGX3 chips at once:

.. list-table::
   :header-rows: 1

   * - Capability
     - G15G (M3)
     - G15S (M3 Pro)
     - G16G (M4)
   * - ``agx_chip_has_sparse_binding()``,
       ``agx_chip_has_sparse_residency_3d()``
     - mesa#1991
     - mesa#1897
     - mesa#1928
   * - ``agx_chip_gen9_color_compression()``,
       ``agx_chip_gen9_depth_compression()``
     - mesa#1995
     - mesa#1885
     - mesa#1882
   * - ``agx_chip_gen9_interchange()`` (compressed scanout)
     - mesa#1994
     - mesa#1872
     - mesa#1592
   * - 128 varying components (``agx_chip_max_vgt_output_components()``)
     - mesa#1989
     - mesa#1886
     - mesa#1890
   * - ``agx_chip_pbe_queued_buffer_copy()``
     - mesa#1985
     - mesa#1981
     - mesa#1977

Also opened: hardware ray queries on G15 (kernel linux#3756 admits them and
turns on render SCS for T8122; Mesa's GEN1 runtime is selected by
``agx_chip_gen1_rt()`` plus the kernel feature bits, and mesa#1439 fixed the
G15 triangle leaf layout), and GEN1 mesh shaders on G15 (mesa#1877, gated on
the kernel's ``RENDER_MESH_OUTPUT``).

G15C (M3 Max) has the same set and the same mesh workgroup limits as G15S
since mesa#2562, without a hardware row for each capability. The J516c rows
there cover sparse buffers, the varying interface width and mesh shaders;
compression, compressed scanout and queued PBE copies have none.

Vulkan features on AGX2 (M1, M2)
--------------------------------

AGX2 parts share one ISA and one command stream, so these features are on for
all of them. They were tested on G13G (M1) first. What has run on the others:

* G13X (M1 Pro) and G14G (M2), mesa#2813, no failure: memory budget,
  conditional rendering, dynamic attachment feedback loops, packed 4:2:2
  YCbCr, YCbCr image arrays, separate depth/stencil access, patch list
  restart, availability and visibility chains, 16-bit float atomics, shared
  64-bit float atomics, local read of depth/stencil, line stipple, and the
  denormal and rounding modes.
* G14X (M2 Pro, M2 Max, M2 Ultra): enabled by mesa#2831 with host tests only.
  No CTS row for any feature in this section.

These have a CTS row on G13G only. G13X, G14G and G14X still need one:

.. list-table::
   :header-rows: 1

   * - Feature
     - G13G row
     - CTS cases
   * - ``ycbcr2plane444Formats``
     - mesa#2335
     - ``dEQP-VK.ycbcr.*2plane_444*``
   * - ``borderColorSwizzleFromImage``
     - mesa#2324
     - ``dEQP-VK.*border_swizzle*``, ``dEQP-VK.*border_color_swizzle*``
   * - ``shaderStorageImageMultisample``
     - mesa#2336
     - ``dEQP-VK.image.*multisample*``,
       ``dEQP-VK.image.extend_operands_spirv1p4.*``,
       ``dEQP-VK.image.qualifiers.*``
   * - ``variableMultisampleRate``
     - mesa#2265
     - ``dEQP-VK.pipeline.*.multisample.variable_rate.*``
   * - ``variableSampleLocations``
     - mesa#2312
     - ``dEQP-VK.pipeline.*sample_locations*``
   * - ``sparseImageFloat32Atomics``
     - mesa#2313
     - ``dEQP-VK.image.atomic_operations.*``
   * - ``cooperativeMatrixRobustBufferAccess``
     - mesa#2327
     - ``dEQP-VK.api.*cooperative_matrix*``,
       ``dEQP-VK.compute.pipeline.cooperative_matrix.khr_r.*``
   * - ``unifiedImageLayouts``
     - mesa#2307
     - ``dEQP-VK.*unified_image_layouts*``, ``dEQP-VK.*general_layout*``
   * - ``shaderSharedInt64Atomics``
     - mesa#2321
     - ``dEQP-VK.glsl.atomic_operations.*64bit_compute_shared``

Gates kept, with evidence
-------------------------

.. list-table::
   :header-rows: 1

   * - Gate
     - Chips
     - Evidence
   * - ``sparseResidencyNonResidentStrict`` on G15 and G16G
     - Off by default on drm/asahi, on with drm/aurora
     - Strict residency leaves the writable alias of unbound sparse pages
       unmapped and relies on soft faults (``agx_sparse_unmapped_alias()``).
       The hardware can do it: ``dEQP-VK.sparse_resources`` passes on G15S
       and G16G with drm/aurora. The drm/asahi runtime of these chips refuses
       every submission that touches the unmapped alias (its span coverage
       check returns ``ENOENT``, seen on J713), so there they back unbound
       pages with writable fill pages, and a write can be read back.
   * - Queued PBE buffer copies on a G17P with fewer than 8 GPU cores
     - Off on the 5-core A18 Pro
     - On the A18 Pro (J700) queued PBE copies serialize: -2.3% at depth 4,
       -7.1% at depth 8 (mesa#1240). The 20-core M4 Pro gains +6.5% to
       +8.5% at depth 8 and about +8% at depth 16, so the gate is the active
       core count, not the chip (mesa#2169).
   * - ``few_primitives``, ``fragment_busy`` on M4 Pro firmware V25G83
     - Off on M4 Pro
     - Firmware hangs or loses memory with them set (see the kernel's g17
       variant table).
   * - ``EXT_sampler_filter_minmax``
     - Gen5 sampler only (M5, G18G)
     - Earlier samplers have no reduction mode.
   * - Colour compression of multisampled 16-byte formats on AGX3B
     - Off
     - A tile that no geometry covered loses the upper bytes of samples this
       wide (``AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE``).

Still to measure
----------------

* 8x MSAA on AGX3B (G15, G16G, G17P) and G18G. Mesa offers it on M5 only.
  drm/asahi admits 8 samples on M5 and on the A18 Pro with 27.2 firmware,
  drm/aurora on M5 and G18G. Whether the hardware of the other chips can do
  it is unknown.
* ``VK_NV_cooperative_matrix2`` on AGX3B: the lowering exists only for AGX3C
  (M5).
* Strict sparse residency on G15G and G15C with drm/aurora: enabled with the
  G15S and G16G results, without a row of their own.
* The G15C (M3 Max) capabilities without a row, see above.
