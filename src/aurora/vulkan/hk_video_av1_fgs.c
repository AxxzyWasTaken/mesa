/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * AV1 Film Grain Synthesis (FGS) post-processor implementing AV1 Bitstream &
 * Decoding Process Specification Section 7.18.3 for 4:2:0 8-bit NV12 and
 * 10-bit P010 output surfaces.
 */

#include "hk_video_av1_fgs.h"

#include <stdlib.h>
#include <string.h>

#define AV1_FGS_LUMA_W   82
#define AV1_FGS_LUMA_H   73
#define AV1_FGS_CHROMA_W 44
#define AV1_FGS_CHROMA_H 38
#define AV1_FGS_PAD      3

/* Normative AV1 Spec Section 7.18.3.2 Gaussian_Sequence[2048]. */
static const int16_t av1_gaussian_seq[2048] = {
      56,   568,  -180,   172,   124,   -84,   172,   -64,
    -900,    24,   820,   224,  1248,   996,   272,    -8,
    -916,  -388,  -732,  -104,  -188,   800,   112,  -652,
    -320,  -376,   140,  -252,   492,  -168,    44,  -788,
     588,  -584,   500,  -228,    12,   680,   272,  -476,
     972,  -100,   652,   368,   432,  -196,  -720,  -192,
    1000,  -332,   652,  -136,  -552,  -604,    -4,   192,
    -220,  -136,  1000,   -52,   372,   -96,  -624,   124,
     -24,   396,   540,   -12,  -104,   640,   464,   244,
    -208,   -84,   368,  -528,  -740,   248,  -968,  -848,
     608,   376,   -60,  -292,   -40,  -156,   252,  -292,
     248,   224,  -280,   400,  -244,   244,   -60,    76,
     -80,   212,   532,   340,   128,   -36,   824,  -352,
     -60,  -264,   -96,  -612,   416,  -704,   220,  -204,
     640,  -160,  1220,  -408,   900,   336,    20,  -336,
     -96,  -792,   304,    48,   -28, -1232, -1172,  -448,
     104,  -292,  -520,   244,    60,  -948,     0,  -708,
     268,   108,   356,  -548,   488,  -344,  -136,   488,
    -196,  -224,   656,  -236, -1128,    60,     4,   140,
     276,  -676,  -376,   168,  -108,   464,     8,   564,
      64,   240,   308,  -300,  -400,  -456,  -136,    56,
     120,  -408,  -116,   436,   504,  -232,   328,   844,
    -164,   -84,   784,  -168,   232,  -224,   348,  -376,
     128,   568,    96, -1244,  -288,   276,   848,   832,
    -360,   656,   464,  -384,  -332,  -356,   728,  -388,
     160,  -192,   468,   296,   224,   140,  -776,  -100,
     280,     4,   196,    44,   -36,  -648,   932,    16,
    1428,    28,   528,   808,   772,    20,   268,    88,
    -332,  -284,   124,  -384,  -448,   208,  -228, -1044,
    -328,   660,   380,  -148,  -300,   588,   240,   540,
      28,   136,   -88,  -436,   256,   296, -1000,  1400,
       0,   -48,  1056,  -136,   264,  -528, -1108,   632,
    -484,  -592,  -344,   796,   124,  -668,  -768,   388,
    1296,  -232,  -188,  -200,  -288,    -4,   308,   100,
    -168,   256,  -500,   204,  -508,   648,  -136,   372,
    -272,  -120, -1004,  -552,  -548,  -384,   548,  -296,
     428,  -108,    -8,  -912,  -324,  -224,   -88,  -112,
    -220,  -100,   996,  -796,   548,   360,  -216,   180,
     428,  -200,  -212,   148,    96,   148,   284,   216,
    -412,  -320,   120,  -300,  -384,  -604,  -572,  -332,
      -8,  -180,  -176,   696,   116,   -88,   628,    76,
      44,  -516,   240,  -208,   -40,   100,  -592,   344,
    -308,  -452,  -228,    20,   916, -1752,  -136,  -340,
    -804,   140,    40,   512,   340,   248,   184,  -492,
     896,  -156,   932,  -628,   328,  -688,  -448,  -616,
    -752,  -100,   560, -1020,   180,  -800,   -64,    76,
     576,  1068,   396,   660,   552,  -108,   -28,   320,
    -628,   312,   -92,   -92,  -472,   268,    16,   560,
     516,  -672,   -52,   492,  -100,   260,   384,   284,
     292,   304,  -148,    88,  -152,  1012,  1064,  -228,
     164,  -376,  -684,   592,  -392,   156,   196,  -524,
     -64,  -884,   160,  -176,   636,   648,   404,  -396,
    -436,   864,   424,  -728,   988,  -604,   904,  -592,
     296,  -224,   536,  -176,  -920,   436,   -48,  1176,
    -884,   416,  -776,  -824,  -884,   524,  -548,  -564,
     -68,  -164,   -96,   692,   364,  -692, -1012,   -68,
     260,  -480,   876, -1116,   452,  -332,  -352,   892,
   -1088,  1220,  -676,    12,  -292,   244,   496,   372,
     -32,   280,   200,   112,  -440,   -96,    24,  -644,
    -184,    56,  -432,   224,  -980,   272,  -260,   144,
    -436,   420,   356,   364,  -528,    76,   172,  -744,
    -368,   404,  -752,  -416,   684,  -688,    72,   540,
     416,    92,   444,   480,   -72, -1416,   164, -1172,
     -68,    24,   424,   264,  1040,   128,  -912,  -524,
    -356,    64,   876,   -12,     4,   -88,   532,   272,
    -524,   320,   276,  -508,   940,    24,  -400,  -120,
     756,    60,   236,  -412,   100,   376,  -484,   400,
    -100,  -740,  -108,  -260,   328,  -268,   224,  -200,
    -416,   184,  -604,  -564,   -20,   296,    60,   892,
    -888,    60,   164,    68,  -760,   216,  -296,   904,
    -336,   -28,   404,  -356,  -568,  -208, -1480,  -512,
     296,   328,  -360,  -164, -1560,  -776,  1156,  -428,
     164,  -504,  -112,   120,  -216,  -148,  -264,   308,
      32,    64,   -72,    72,   116,   176,   -64,  -272,
     460,  -536,  -784,  -280,   348,   108,  -752,  -132,
     524,  -540,  -776,   116,  -296, -1196,  -288,  -560,
    1040,  -472,   116,  -848, -1116,   116,   636,   696,
     284,  -176,  1016,   204,  -864,  -648,  -248,   356,
     972,  -584,  -204,   264,   880,   528,   -24,  -184,
     116,   448,  -144,   828,   524,   212,  -212,    52,
      12,   200,   268,  -488,  -404,  -880,   824,  -672,
     -40,   908,  -248,   500,   716,  -576,   492,  -576,
      16,   720,  -108,   384,   124,   344,   280,   576,
    -500,   252,   104,  -308,   196,  -188,    -8,  1268,
     296,  1032, -1196,   436,   316,   372,  -432,  -200,
    -660,   704,  -224,   596,  -132,   268,    32,  -452,
     884,   104, -1008,   424, -1348,  -280,     4, -1168,
     368,   476,   696,   300,    -8,    24,   180,  -592,
    -196,   388,   304,   500,   724,  -160,   244,   -84,
     272,  -256,  -420,   320,   208,  -144,  -156,   156,
     364,   452,    28,   540,   316,   220,  -644,  -248,
     464,    72,   360,    32,  -388,   496,  -680,   -48,
     208,  -116,  -408,    60,  -604,  -392,   548,  -840,
     784,  -460,   656,  -544,  -388,  -264,   908,  -800,
    -628,  -612,  -568,   572,  -220,   164,   288,   -16,
    -308,   308,  -112,  -636,  -760,   280,  -668,   432,
     364,   240,  -196,   604,   340,   384,   196,   592,
     -44,  -500,   432,  -580,  -132,   636,   -76,   392,
       4,  -412,   540,   508,   328,  -356,   -36,    16,
    -220,   -64,  -248,   -60,    24,  -192,   368,  1040,
      92,   -24, -1044,   -32,    40,   104,   148,   192,
    -136,  -520,    56,  -816,  -224,   732,   392,   356,
     212,   -80,  -424, -1008,  -324,   588, -1496,   576,
     460,  -816,  -848,    56,  -580,   -92, -1372,  -112,
    -496,   200,   364,    52,  -140,    48,   -48,   -60,
      84,    72,    40,   132,  -356,  -268,  -104,  -284,
    -404,   732,  -520,   164,  -304,  -540,   120,   328,
     -76,  -460,   756,   388,   588,   236,  -436,   -72,
    -176,  -404,  -316,  -148,   716,  -604,   404,   -72,
     -88,  -888,   -68,   944,    88,  -220,  -344,   960,
     472,   460,  -232,   704,   120,   832,  -228,   692,
    -508,   132,  -476,   844,  -748,  -364,   -44,  1116,
   -1104, -1056,    76,   428,   552,  -692,    60,   356,
      96,  -384,  -188,  -612,  -576,   736,   508,   892,
     352, -1132,   504,   -24,  -352,   324,   332,  -600,
    -312,   292,   508,  -144,    -8,   484,    48,   284,
    -260,  -240,   256,  -100,  -292,  -204,   -44,   472,
    -204,   908,  -188, -1000,  -256,    92,  1164,  -392,
     564,   356,   652,   -28,  -884,   256,   484,  -192,
     760,  -176,   376,  -524,  -452,  -436,   860,  -736,
     212,   124,   504,  -476,   468,    76,  -472,   552,
    -692,  -944,  -620,   740,  -240,   400,   132,    20,
     192,  -196,   264,  -668, -1012,   -60,   296,  -316,
    -828,    76,  -156,   284,  -768,  -448,  -832,   148,
     248,   652,   616,  1236,   288,  -328,  -400,  -124,
     588,   220,   520,  -696,  1032,   768,  -740,   -92,
    -272,   296,   448,  -464,   412,  -200,   392,   440,
    -200,   264,  -152,  -260,   320,  1032,   216,   320,
      -8,   -64,   156, -1016,  1084,  1172,   536,   484,
    -432,   132,   372,   -52,  -256,    84,   116,  -352,
      48,   116,   304,  -384,   412,   924,  -300,   528,
     628,   180,   648,    44,  -980,  -220,  1320,    48,
     332,   748,   524,  -268,  -720,   540,  -276,   564,
    -344,  -208,  -196,   436,   896,    88,  -392,   132,
      80,  -964,  -288,   568,    56,   -48,  -456,   888,
       8,   552,  -156,  -292,   948,   288,   128,  -716,
    -292,  1192,  -152,   876,   352,  -600,  -260,  -812,
    -468,   -28,  -120,   -32,   -44,  1284,   496,   192,
     464,   312,   -76,  -516,  -380,  -456, -1012,   -48,
     308,  -156,    36,   492,  -156,  -808,   188,  1652,
      68,  -120,  -116,   316,   160,  -140,   352,   808,
    -416,   592,   316,  -480,    56,   528,  -204,  -568,
     372,  -232,   752,  -344,   744,    -4,   324,  -416,
    -600,   768,   268,  -248,   -88,  -132,  -420,  -432,
      80,  -288,   404,  -316, -1216,  -588,   520,  -108,
      92,  -320,   368,  -480,  -216,   -92,  1688,  -300,
     180,  1020,  -176,   820,   -68,  -228,  -260,   436,
    -904,    20,    40,  -508,   440,  -736,   312,   332,
     204,   760,  -372,   728,    96,   -20,  -632,  -520,
    -560,   336,  1076,   -64,  -532,   776,   584,   192,
     396,  -728,  -520,   276,  -188,    80,   -52,  -612,
    -252,   -48,   648,   212,  -688,   228,   -52,  -260,
     428,  -412,  -272,  -404,   180,   816,  -796,    48,
     152,   484,   -88,  -216,   988,   696,   188,  -528,
     648,  -116,  -180,   316,   476,    12,  -564,    96,
     476,  -252,  -364,  -376,  -392,   556,  -256,  -576,
     260,  -352,   120,   -16,  -136,  -260,  -492,    72,
     556,   660,   580,   616,   772,   436,   424,   -32,
    -324, -1268,   416,  -324,   -80,   920,   160,   228,
     724,    32,  -516,    64,   384,    68,  -128,   136,
     240,   248,  -204,   -68,   252,  -932,  -120,  -480,
    -628,   -84,   192,   852,  -404,  -288,  -132,   204,
     100,   168,   -68,  -196,  -868,   460,  1080,   380,
     -80,   244,     0,   484,  -888,    64,   184,   352,
     600,   460,   164,   604,  -196,   320,   -64,   588,
    -184,   228,    12,   372,    48,  -848,  -344,   224,
     208,  -200,   484,   128,   -20,   272,  -468,  -840,
     384,   256,  -720,  -520,  -464,  -580,   112,  -120,
     644,  -356,  -208,  -608,  -528,   704,   560,  -424,
     392,   828,    40,    84,   200,  -152,     0,  -144,
     584,   280,  -120,    80,  -556,  -972,  -196,  -472,
     724,    80,   168,   -32,    88,   160,  -688,     0,
     160,   356,   372,  -776,   740,  -128,   676,  -248,
    -480,     4,  -364,    96,   544,   232, -1032,   956,
     236,   356,    20,   -40,   300,    24,  -676,  -596,
     132,  1120,  -104,   532, -1096,   568,   648,   444,
     508,   380,   188,  -376,  -604,  1488,   424,    24,
     756,  -220,  -192,   716,   120,   920,   688,   168,
      44,  -460,   568,   284,  1144,  1160,   600,   424,
     888,   656,  -356,  -320,   220,   316,  -176,  -724,
    -188,  -816,  -628,  -348,  -228,  -380,  1012,  -452,
    -660,   736,   928,   404,  -696,   -72,  -268,  -892,
     128,   184,  -344,  -780,   360,   336,   400,   344,
     428,   548,  -112,   136,  -228,  -216,  -820,  -516,
     340,    92,  -136,   116,  -300,   376,  -244,   100,
    -316,  -520,  -284,   -12,   824,   164,  -548,  -180,
    -128,   116,  -924,  -828,   268,  -368,  -580,   620,
     192,   160,     0, -1676,  1068,   424,   -56,  -360,
     468,  -156,   720,   288,  -528,   556,  -364,   548,
    -148,   504,   316,   152,  -648,  -620,  -684,   -24,
    -376,  -384,  -108,  -920, -1032,   768,   180,  -264,
    -508, -1268,  -260,   -60,   300,  -240,   988,   724,
    -376,  -576,  -212,  -736,   556,   192,  1092,  -620,
    -880,   376,   -56,    -4,  -216,   -32,   836,   268,
     396,  1332,   864,  -600,   100,    56,  -412,   -92,
     356,   180,   884,  -468,  -436,   292,  -388,  -804,
    -704,  -840,   368,  -348,   140,  -724,  1536,   940,
     372,   112,  -372,   436,  -480,  1136,   296,   -32,
    -228,   132,   -48,  -220,   868, -1016,   -60, -1044,
    -464,   328,   916,   244,    12,  -736,  -296,   360,
     468,  -376,  -108,   -92,   788,   368,   -56,   544,
     400,  -672,  -420,   728,    16,   320,    44,  -284,
    -380,  -796,   488,   132,   204,  -596,  -372,    88,
    -152,  -908,  -636,  -572,  -624,  -116,  -692,  -200,
     -56,   276,   -88,   484,  -324,   948,   864,  1000,
    -456,  -184,  -276,   292,  -296,   156,   676,   320,
     160,   908,   -84, -1236,  -288,  -116,   260,  -372,
    -644,   732,  -756,   -96,    84,   344,  -520,   348,
    -688,   240,   -84,   216, -1044,  -136,  -676,  -396,
   -1500,   960,   -40,   176,   168,  1516,   420,  -504,
    -344,  -364,  -360,  1216,  -940,  -380,  -212,   252,
    -660,  -708,   484,  -444,  -152,   928,  -120,  1112,
     476,  -260,   560,  -148,  -344,   108,  -196,   228,
    -288,   504,   560,  -328,   -88,   288, -1008,   460,
    -228,   468,  -836,  -196,    76,   388,   232,   412,
   -1168,  -716,  -644,   756,  -172,  -356,  -504,   116,
     432,   528,    48,   476,  -168,  -608,   448,   160,
    -532,  -272,    28,  -676,   -12,   828,   980,   456,
     520,   104,  -104,   256,  -344,    -4,   -28,  -368,
     -52,  -524,  -572,  -556,  -200,   768,  1124,  -208,
    -512,   176,   232,   248,  -148,  -888,   604,  -600,
    -304,   804,  -156,  -212,   488,  -192,  -804,  -256,
     368,  -360,  -916,  -328,   228,  -240,  -448,  -472,
     856,  -556,  -364,   572,   -12,  -156,  -368,  -340,
     432,   252,  -752,  -152,   288,   268,  -580,  -848,
    -592,   108,   -76,   244,   312,  -716,   592,   -80,
     436,   360,     4,  -248,   160,   516,   584,   732,
      44,  -468,  -280,  -292,  -156,  -588,    28,   308,
     912,    24,   124,   156,   180,  -252,   944,  -924,
    -772,  -520,  -428,  -624,   300,  -212, -1144,    32,
    -724,   800, -1128,  -212, -1288,  -848,   180,  -416,
     440,   192,  -576,  -792,   -76, -1080,    80,  -532,
    -352,  -132,   380,  -820,   148,  1112,   128,   164,
     456,   700,  -924,   144,  -668,  -384,   648,  -832,
     508,   552,   -52,  -100,  -656,   208,  -568,   748,
     -88,   680,   232,   300,   192,  -408, -1012,  -152,
    -252,  -268,   272,  -876,  -664,  -648,  -332,  -136,
      16,    12,  1152,   -28,   332,  -536,   320,  -672,
    -460,  -316,   532,  -260,   228,   -40,  1052,  -816,
     180,    88,  -496,  -556,  -672,  -368,   428,    92,
     356,   404,  -408,   252,   196,  -176,  -556,   792,
     268,    32,   372,    40,    96,  -332,   328,   120,
     372,  -900,   -40,   472,  -264,  -592,   952,   128,
     656,   112,   664,  -232,   420,     4,  -344,  -464,
     556,   244,  -416,   -32,   252,     0,  -412,   188,
    -696,   508,  -476,   324, -1096,   656,  -312,   560,
     264,  -136,   304,   160,   -64,  -580,   248,   336,
    -720,   560,  -348,  -288,  -276,  -196,  -500,   852,
    -544,  -236, -1128,  -992,  -776,   116,    56,    52,
     860,   884,   212,   -12,   168,  1020,   512,  -552,
     924,  -148,   716,   188,   164,  -340,  -520,  -184,
     880,  -152,  -680,  -208, -1156,  -300,  -528,  -472,
     364,   100,  -744, -1056,   -32,   540,   280,   144,
    -676,   -32,  -232,  -280,  -224,    96,   568,   -76,
     172,   148,   148,   104,    32,  -296,   -32,   788,
     -80,    32,   -16,   280,   288,   944,   428,  -484,
};

static inline int
av1_clip3(int lo, int hi, int v)
{
   if (v < lo)
      return lo;
   if (v > hi)
      return hi;
   return v;
}

static inline int
av1_round2(int x, int n)
{
   if (n <= 0)
      return x;
   if (n >= 31)
      return 0;
   return (x + (1 << (n - 1))) >> n;
}

static inline uint32_t
av1_fgs_rand(unsigned bits, uint32_t *seed)
{
   uint32_t r = *seed;
   uint32_t bit = ((r >> 0) ^ (r >> 1) ^ (r >> 3) ^ (r >> 12)) & 1u;
   r = (r >> 1) | (bit << 15);
   *seed = r;
   return r >> (16u - bits);
}

static inline int
av1_fgs_lookup_scale(const uint8_t lut[256], int idx, bool is_10bit)
{
   if (!is_10bit)
      return (int)lut[av1_clip3(0, 255, idx)];
   idx = av1_clip3(0, 1023, idx);
   int k = idx >> 2;
   int rem = idx & 3;
   if (!rem || k >= 255)
      return (int)lut[k];
   return ((4 - rem) * (int)lut[k] + rem * (int)lut[k + 1] + 2) >> 2;
}

static void
av1_fgs_build_scaling_lut(uint8_t num_points, const uint8_t *vals,
                          const uint8_t *scales, uint8_t lut[256])
{
   memset(lut, 0, 256);
   if (num_points == 0)
      return;

   int n = num_points;
   int x0 = vals[0];
   uint8_t y0 = scales[0];
   for (int x = 0; x < x0 && x < 256; x++)
      lut[x] = y0;

   for (int i = 0; i < n - 1; i++) {
      int ax = vals[i];
      int bx = vals[i + 1];
      int ay = scales[i];
      int by = scales[i + 1];
      int dx = bx - ax;
      if (dx <= 0 || ax >= 256)
         continue;
      int dy = by - ay;
      int delta = dy * ((65536 + (dx >> 1)) / dx);
      for (int x = 0; x < dx && ax + x < 256; x++) {
         int v = ay + ((x * delta + 32768) >> 16);
         lut[ax + x] = (uint8_t)av1_clip3(0, 255, v);
      }
   }

   int last_x = vals[n - 1];
   uint8_t last_y = scales[n - 1];
   for (int x = last_x; x < 256; x++)
      lut[x] = last_y;
}

static void
av1_fgs_generate_grain(const StdVideoAV1FilmGrain *fg, int bit_depth,
                       int16_t y_grain[AV1_FGS_LUMA_H][AV1_FGS_LUMA_W],
                       int16_t cb_grain[AV1_FGS_CHROMA_H][AV1_FGS_CHROMA_W],
                       int16_t cr_grain[AV1_FGS_CHROMA_H][AV1_FGS_CHROMA_W])
{
   const int shift = 12 - bit_depth + av1_clip3(0, 3, (int)fg->grain_scale_shift);
   const int grain_min = -(1 << (bit_depth - 1));
   const int grain_max = (1 << (bit_depth - 1)) - 1;
   const int ar_lag = (int)(fg->ar_coeff_lag & 3u);
   const int ar_shift = av1_clip3(0, 3, (int)fg->ar_coeff_shift_minus_6) + 6;
   const int num_y = av1_clip3(0, STD_VIDEO_AV1_MAX_NUM_Y_POINTS,
                               (int)fg->num_y_points);

   /* Luma grain template (AV1 Spec 7.18.3.2). */
   uint32_t seed = fg->grain_seed;
   for (int y = 0; y < AV1_FGS_LUMA_H; y++) {
      for (int x = 0; x < AV1_FGS_LUMA_W; x++) {
         int16_t s = av1_gaussian_seq[av1_fgs_rand(11, &seed)];
         y_grain[y][x] = (int16_t)av1_round2(s, shift);
      }
   }

   if (ar_lag > 0 && num_y > 0) {
      for (int y = AV1_FGS_PAD; y < AV1_FGS_LUMA_H; y++) {
         for (int x = AV1_FGS_PAD; x < AV1_FGS_LUMA_W - AV1_FGS_PAD; x++) {
            int s = 0;
            int pos = 0;
            for (int dy = -ar_lag; dy <= 0; dy++) {
               for (int dx = -ar_lag; dx <= ar_lag; dx++) {
                  if (dy == 0 && dx == 0)
                     break;
                  int c = (int)(uint8_t)fg->ar_coeffs_y_plus_128[pos++] - 128;
                  s += (int)y_grain[y + dy][x + dx] * c;
               }
            }
            y_grain[y][x] = (int16_t)av1_clip3(
               grain_min, grain_max,
               (int)y_grain[y][x] + av1_round2(s, ar_shift));
         }
      }
   }

   /* Chroma Cb & Cr grain templates (4:2:0). */
   uint32_t cb_seed = fg->grain_seed ^ 0xb524u;
   for (int y = 0; y < AV1_FGS_CHROMA_H; y++) {
      for (int x = 0; x < AV1_FGS_CHROMA_W; x++) {
         int16_t s = av1_gaussian_seq[av1_fgs_rand(11, &cb_seed)];
         cb_grain[y][x] = (int16_t)av1_round2(s, shift);
      }
   }

   uint32_t cr_seed = fg->grain_seed ^ 0x49d8u;
   for (int y = 0; y < AV1_FGS_CHROMA_H; y++) {
      for (int x = 0; x < AV1_FGS_CHROMA_W; x++) {
         int16_t s = av1_gaussian_seq[av1_fgs_rand(11, &cr_seed)];
         cr_grain[y][x] = (int16_t)av1_round2(s, shift);
      }
   }

   const bool do_cb = fg->num_cb_points > 0 || fg->flags.chroma_scaling_from_luma;
   const bool do_cr = fg->num_cr_points > 0 || fg->flags.chroma_scaling_from_luma;
   if (do_cb || do_cr) {
      for (int y = AV1_FGS_PAD; y < AV1_FGS_CHROMA_H; y++) {
         int ly = ((y - AV1_FGS_PAD) << 1) + AV1_FGS_PAD;
         for (int x = AV1_FGS_PAD; x < AV1_FGS_CHROMA_W - AV1_FGS_PAD; x++) {
            int lx = ((x - AV1_FGS_PAD) << 1) + AV1_FGS_PAD;
            int av_luma = (num_y > 0)
                             ? ((int)y_grain[ly][lx] +
                                (int)y_grain[ly][lx + 1] +
                                (int)y_grain[ly + 1][lx] +
                                (int)y_grain[ly + 1][lx + 1] + 2) >> 2
                             : 0;
            if (do_cb) {
               int s = 0;
               int pos = 0;
               for (int dy = -ar_lag; dy <= 0; dy++) {
                  for (int dx = -ar_lag; dx <= ar_lag; dx++) {
                     if (dy == 0 && dx == 0)
                        break;
                     int c = (int)(uint8_t)fg->ar_coeffs_cb_plus_128[pos++] - 128;
                     s += (int)cb_grain[y + dy][x + dx] * c;
                  }
               }
               if (num_y > 0) {
                  int c = (int)(uint8_t)fg->ar_coeffs_cb_plus_128[pos] - 128;
                  s += av_luma * c;
               }
               cb_grain[y][x] = (int16_t)av1_clip3(
                  grain_min, grain_max,
                  (int)cb_grain[y][x] + av1_round2(s, ar_shift));
            }
            if (do_cr) {
               int s = 0;
               int pos = 0;
               for (int dy = -ar_lag; dy <= 0; dy++) {
                  for (int dx = -ar_lag; dx <= ar_lag; dx++) {
                     if (dy == 0 && dx == 0)
                        break;
                     int c = (int)(uint8_t)fg->ar_coeffs_cr_plus_128[pos++] - 128;
                     s += (int)cr_grain[y + dy][x + dx] * c;
                  }
               }
               if (num_y > 0) {
                  int c = (int)(uint8_t)fg->ar_coeffs_cr_plus_128[pos] - 128;
                  s += av_luma * c;
               }
               cr_grain[y][x] = (int16_t)av1_clip3(
                  grain_min, grain_max,
                  (int)cr_grain[y][x] + av1_round2(s, ar_shift));
            }
         }
      }
   }
}

static inline int
av1_read_sample(const uint8_t *row, uint32_t x, bool is_10bit)
{
   if (is_10bit)
      return (int)(((const uint16_t *)row)[x] >> 6);
   return (int)row[x];
}

static inline void
av1_write_sample(uint8_t *row, uint32_t x, int val, bool is_10bit)
{
   if (is_10bit)
      ((uint16_t *)row)[x] = (uint16_t)(val << 6);
   else
      row[x] = (uint8_t)val;
}

void
hk_av1_apply_film_grain(const StdVideoAV1FilmGrain *fg,
                        uint32_t width, uint32_t height, bool is_10bit,
                        const uint8_t *src_y, uint32_t src_y_stride,
                        const uint8_t *src_uv, uint32_t src_uv_stride,
                        uint8_t *dst_y, uint32_t dst_y_stride,
                        uint8_t *dst_uv, uint32_t dst_uv_stride)
{
   if (!fg || !width || !height || !src_y || !src_uv || !dst_y || !dst_uv)
      return;

   const uint32_t sample_bytes = is_10bit ? 2u : 1u;
   const uint32_t uv_w = (width + 1u) >> 1;
   if (src_y_stride < (uint64_t)width * sample_bytes ||
       dst_y_stride < (uint64_t)width * sample_bytes ||
       src_uv_stride < (uint64_t)uv_w * 2u * sample_bytes ||
       dst_uv_stride < (uint64_t)uv_w * 2u * sample_bytes)
      return;

   const int bit_depth = is_10bit ? 10 : 8;
   const int bd_shift = bit_depth - 8;
   const int max_sample = (1 << bit_depth) - 1;
   const int scaling_shift = av1_clip3(0, 3, (int)fg->grain_scaling_minus_8) + 8;
   const int grain_min = -(1 << (bit_depth - 1));
   const int grain_max = (1 << (bit_depth - 1)) - 1;
   const bool overlap = fg->flags.overlap_flag != 0;
   const bool csl = fg->flags.chroma_scaling_from_luma != 0;
   const uint8_t num_y_points =
      (uint8_t)av1_clip3(0, STD_VIDEO_AV1_MAX_NUM_Y_POINTS, (int)fg->num_y_points);
   const uint8_t num_cb_points =
      (uint8_t)av1_clip3(0, STD_VIDEO_AV1_MAX_NUM_CB_POINTS, (int)fg->num_cb_points);
   const uint8_t num_cr_points =
      (uint8_t)av1_clip3(0, STD_VIDEO_AV1_MAX_NUM_CR_POINTS, (int)fg->num_cr_points);

   const int min_y = fg->flags.clip_to_restricted_range ? (16 << bd_shift) : 0;
   const int max_y = fg->flags.clip_to_restricted_range ? (235 << bd_shift) : max_sample;
   const int min_c = fg->flags.clip_to_restricted_range ? (16 << bd_shift) : 0;
   const int max_c = fg->flags.clip_to_restricted_range ? (240 << bd_shift) : max_sample;

   uint8_t lut_y[256], lut_cb[256], lut_cr[256];
   av1_fgs_build_scaling_lut(num_y_points, fg->point_y_value,
                             fg->point_y_scaling, lut_y);
   if (csl) {
      memcpy(lut_cb, lut_y, 256);
      memcpy(lut_cr, lut_y, 256);
   } else {
      av1_fgs_build_scaling_lut(num_cb_points, fg->point_cb_value,
                                fg->point_cb_scaling, lut_cb);
      av1_fgs_build_scaling_lut(num_cr_points, fg->point_cr_value,
                                fg->point_cr_scaling, lut_cr);
   }

   int16_t y_grain[AV1_FGS_LUMA_H][AV1_FGS_LUMA_W];
   int16_t cb_grain[AV1_FGS_CHROMA_H][AV1_FGS_CHROMA_W];
   int16_t cr_grain[AV1_FGS_CHROMA_H][AV1_FGS_CHROMA_W];
   av1_fgs_generate_grain(fg, bit_depth, y_grain, cb_grain, cr_grain);

   const bool has_y = num_y_points > 0;
   const bool has_cb = num_cb_points > 0 || (csl && has_y);
   const bool has_cr = num_cr_points > 0 || (csl && has_y);

   const uint32_t uv_h = (height + 1u) >> 1;
   const uint32_t nbx = (width + 31u) >> 5;
   const uint32_t nby = (height + 31u) >> 5;

   /* Per-column saved bottom overlap rows from the previous 32-row stripe. */
   int16_t (*prev_y_rows)[32] = overlap ? calloc(nbx * 2u, sizeof(*prev_y_rows)) : NULL;
   int16_t (*prev_cb_row)[16] = overlap ? calloc(nbx, sizeof(*prev_cb_row)) : NULL;
   int16_t (*prev_cr_row)[16] = overlap ? calloc(nbx, sizeof(*prev_cr_row)) : NULL;

   static const int luma_w0[2] = { 27, 17 };
   static const int luma_w1[2] = { 17, 27 };

   for (uint32_t by = 0; by < nby; by++) {
      uint32_t row_seed = fg->grain_seed;
      row_seed ^= ((uint32_t)(by * 37u + 178u) & 255u) << 8;
      row_seed ^= (uint32_t)(by * 173u + 105u) & 255u;

      const uint32_t y_base = by << 5;
      const uint32_t cy_base = by << 4;

      int16_t prev_y_cols[34][2];
      int16_t prev_cb_col[17];
      int16_t prev_cr_col[17];
      memset(prev_y_cols, 0, sizeof(prev_y_cols));
      memset(prev_cb_col, 0, sizeof(prev_cb_col));
      memset(prev_cr_col, 0, sizeof(prev_cr_col));

      for (uint32_t bx = 0; bx < nbx; bx++) {
         uint32_t r = av1_fgs_rand(8, &row_seed);
         int off_x = (int)(r >> 4);
         int off_y = (int)(r & 15u);
         int luma_ox = AV1_FGS_PAD + ((3 + off_x) << 1);
         int luma_oy = AV1_FGS_PAD + ((3 + off_y) << 1);
         int ch_ox = AV1_FGS_PAD + (3 + off_x);
         int ch_oy = AV1_FGS_PAD + (3 + off_y);

         /* Copy & optionally blend 34x32 (+2 overlap rows) luma grain block. */
         int16_t cur_y[34][32];
         int16_t next_y_cols[34][2];
         for (int ly = 0; ly < 34; ly++) {
            for (int lx = 0; lx < 32; lx++) {
               int g = y_grain[luma_oy + ly][luma_ox + lx];
               if (overlap && bx > 0 && lx < 2) {
                  g = av1_clip3(grain_min, grain_max,
                                (prev_y_cols[ly][lx] * luma_w0[lx] +
                                 g * luma_w1[lx] + 16) >> 5);
               }
               cur_y[ly][lx] = (int16_t)g;
            }
            next_y_cols[ly][0] = y_grain[luma_oy + ly][luma_ox + 32];
            next_y_cols[ly][1] = y_grain[luma_oy + ly][luma_ox + 33];
         }
         memcpy(prev_y_cols, next_y_cols, sizeof(prev_y_cols));

         if (overlap && by > 0 && prev_y_rows) {
            for (int ly = 0; ly < 2; ly++) {
               for (int lx = 0; lx < 32; lx++) {
                  int g = (prev_y_rows[bx * 2u + (uint32_t)ly][lx] * luma_w0[ly] +
                           cur_y[ly][lx] * luma_w1[ly] + 16) >> 5;
                  cur_y[ly][lx] = (int16_t)av1_clip3(grain_min, grain_max, g);
               }
            }
         }
         if (overlap && prev_y_rows) {
            memcpy(prev_y_rows[bx * 2u + 0], cur_y[32], sizeof(cur_y[32]));
            memcpy(prev_y_rows[bx * 2u + 1], cur_y[33], sizeof(cur_y[33]));
         }

         const uint32_t x_base = bx << 5;
         const uint32_t blk_w = (x_base + 32u <= width) ? 32u : (width - x_base);
         const uint32_t blk_h = (y_base + 32u <= height) ? 32u : (height - y_base);

         for (uint32_t ly = 0; ly < blk_h; ly++) {
            const uint8_t *sy = src_y + (size_t)(y_base + ly) * src_y_stride;
            uint8_t *dy = dst_y + (size_t)(y_base + ly) * dst_y_stride;
            for (uint32_t lx = 0; lx < blk_w; lx++) {
               int p = av1_read_sample(sy, x_base + lx, is_10bit);
               if (has_y) {
                  int scale = av1_fgs_lookup_scale(lut_y, p, is_10bit);
                  int noise = av1_round2((int)cur_y[ly][lx] * scale, scaling_shift);
                  p = av1_clip3(min_y, max_y, p + noise);
               }
               av1_write_sample(dy, x_base + lx, p, is_10bit);
            }
         }

         /* Chroma 16x16 (+1 overlap row) grain blocks. */
         int16_t cur_cb[17][16];
         int16_t cur_cr[17][16];
         int16_t next_cb_col[17];
         int16_t next_cr_col[17];
         for (int cy = 0; cy < 17; cy++) {
            for (int cx = 0; cx < 16; cx++) {
               int gb = cb_grain[ch_oy + cy][ch_ox + cx];
               int gr = cr_grain[ch_oy + cy][ch_ox + cx];
               if (overlap && bx > 0 && cx == 0) {
                  gb = av1_clip3(grain_min, grain_max,
                                 (prev_cb_col[cy] * 23 + gb * 22 + 16) >> 5);
                  gr = av1_clip3(grain_min, grain_max,
                                 (prev_cr_col[cy] * 23 + gr * 22 + 16) >> 5);
               }
               cur_cb[cy][cx] = (int16_t)gb;
               cur_cr[cy][cx] = (int16_t)gr;
            }
            next_cb_col[cy] = cb_grain[ch_oy + cy][ch_ox + 16];
            next_cr_col[cy] = cr_grain[ch_oy + cy][ch_ox + 16];
         }
         memcpy(prev_cb_col, next_cb_col, sizeof(prev_cb_col));
         memcpy(prev_cr_col, next_cr_col, sizeof(prev_cr_col));

         if (overlap && by > 0 && prev_cb_row && prev_cr_row) {
            for (int cx = 0; cx < 16; cx++) {
               int gb = (prev_cb_row[bx][cx] * 23 + cur_cb[0][cx] * 22 + 16) >> 5;
               int gr = (prev_cr_row[bx][cx] * 23 + cur_cr[0][cx] * 22 + 16) >> 5;
               cur_cb[0][cx] = (int16_t)av1_clip3(grain_min, grain_max, gb);
               cur_cr[0][cx] = (int16_t)av1_clip3(grain_min, grain_max, gr);
            }
         }
         if (overlap && prev_cb_row && prev_cr_row) {
            memcpy(prev_cb_row[bx], cur_cb[16], sizeof(cur_cb[16]));
            memcpy(prev_cr_row[bx], cur_cr[16], sizeof(cur_cr[16]));
         }

         const uint32_t cx_base = bx << 4;
         const uint32_t cblk_w = (cx_base + 16u <= uv_w) ? 16u : (uv_w - cx_base);
         const uint32_t cblk_h = (cy_base + 16u <= uv_h) ? 16u : (uv_h - cy_base);

         for (uint32_t cy = 0; cy < cblk_h; cy++) {
            const uint8_t *suv = src_uv + (size_t)(cy_base + cy) * src_uv_stride;
            uint8_t *duv = dst_uv + (size_t)(cy_base + cy) * dst_uv_stride;
            const uint32_t ly_pos = (cy_base + cy) << 1;
            const uint8_t *sy0 = src_y + (size_t)ly_pos * src_y_stride;
            for (uint32_t cx = 0; cx < cblk_w; cx++) {
               const uint32_t u_idx = (cx_base + cx) * 2u;
               const uint32_t v_idx = u_idx + 1u;
               int u = av1_read_sample(suv, u_idx, is_10bit);
               int v = av1_read_sample(suv, v_idx, is_10bit);
               if (has_cb || has_cr) {
                  uint32_t lx0 = (cx_base + cx) << 1;
                  uint32_t lx1 = (lx0 + 1u < width) ? (lx0 + 1u) : lx0;
                  int avg_luma = (av1_read_sample(sy0, lx0, is_10bit) +
                                  av1_read_sample(sy0, lx1, is_10bit) + 1) >> 1;
                  if (has_cb) {
                     int idx = csl
                                  ? avg_luma
                                  : av1_clip3(0, max_sample,
                                              ((((int)fg->cb_mult - 128) * u +
                                                ((int)fg->cb_luma_mult - 128) * avg_luma) >> 6) +
                                              (((int)fg->cb_offset - 256) * (1 << bd_shift)));
                     int scale = av1_fgs_lookup_scale(lut_cb, idx, is_10bit);
                     int noise = av1_round2((int)cur_cb[cy][cx] * scale, scaling_shift);
                     u = av1_clip3(min_c, max_c, u + noise);
                  }
                  if (has_cr) {
                     int idx = csl
                                  ? avg_luma
                                  : av1_clip3(0, max_sample,
                                              ((((int)fg->cr_mult - 128) * v +
                                                ((int)fg->cr_luma_mult - 128) * avg_luma) >> 6) +
                                              (((int)fg->cr_offset - 256) * (1 << bd_shift)));
                     int scale = av1_fgs_lookup_scale(lut_cr, idx, is_10bit);
                     int noise = av1_round2((int)cur_cr[cy][cx] * scale, scaling_shift);
                     v = av1_clip3(min_c, max_c, v + noise);
                  }
               }
               av1_write_sample(duv, u_idx, u, is_10bit);
               av1_write_sample(duv, v_idx, v, is_10bit);
            }
         }
      }
   }

   free(prev_y_rows);
   free(prev_cb_row);
   free(prev_cr_row);
}
