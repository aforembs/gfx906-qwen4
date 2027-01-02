// IQ2_XS: the IQ2 family's middle member, and the last 18% of the gate|up bytes.
//
// R29 closed the largest share (IQ3_S, 34%); the shipped gate|up mix still had IQ2_XS (18%) and
// IQ2_S (21%) without kernels, and R26's tier table stood in for both with IQ2_XXS's rate.  Both
// are the *same* decode as IQ2_XXS -- an 8-value grid entry, one sign byte per 8 values, a 4-bit
// scale per 16 values -- with a wider index:
//
//   block_iq2_xs { ggml_half d; uint16_t qs[32]; uint8_t scales[8]; }  74 bytes, 0.2891 B/value
//   per 32 values: 4 uint16, each = [8-bit-ish grid index in bits 0-8 | 7 sign bits in 9-15]
//
// so one 16-bit read per 8 values carries both the index and the signs, and the sign byte is
// recovered by the parity trick (the same 128-entry table IQ2_XXS uses) -- cheaper than IQ2_XXS's
// separate index byte and aux dword.  The grid is 512 entries (4 KB of LDS) rather than 256.
//
// Include *after* kernels/q8_gemv.hip: uses WAVE, wave_sum, half_wave_sum, negate4 and
// build_sign_pair_table.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include "gfx906-qwen4/q8.hpp"

namespace gfx906_qwen4 {

struct iq2xs_block {           // 74 bytes, 256 values -- ggml's block_iq2_xs
    __half   d;
    uint16_t qs[32];
    uint8_t  scales[8];
};
static_assert(sizeof(iq2xs_block) == 74, "iq2xs_block must be ggml's 74 bytes");

// R49 tests R30's open question -- why IQ2_XS decodes at 110-116 GB/s while IQ2_XXS does 166-182,
// doing *less* work per byte.  Hypothesis one is the index read: in ggml's layout `qs` sits at byte
// offset 2 of a 74-byte block, so the 16-bit index+sign words are 2-byte loads at 2-byte-aligned
// addresses, and the alignment is different for every other block (74 mod 4 == 2), so they cannot be
// widened.  Two padded engine layouts make wider loads legal everywhere:
//
//   76 B  puts qs at offset 4, stride a multiple of 4  -> two dword loads per sub-block
//   80 B  puts qs at offset 8, stride a multiple of 8  -> one qword load per sub-block
//
// The engine repacks weights for its arena anyway (R5), so a padded block is a layout this engine is
// allowed to choose; the check is that all three produce the same bytes and the same sums.
struct iq2xs_block4 {          // 76 bytes: same bytes, qs dword-aligned
    __half   d;
    uint16_t pad0;
    uint16_t qs[32];
    uint8_t  scales[8];
};
static_assert(sizeof(iq2xs_block4) == 76, "iq2xs_block4 must be 76 bytes");
// R50: the ablation ladder puts 45% of IQ2_XS's union time on one instruction -- `blk.scales[ib]`, a
// single byte 64 bytes away from the index words the lane already loaded, so every lane fetches a
// second 64-byte line to get 1 useful byte (a 74-byte block puts its 8 scale bytes at offset 66).
// Removing only that load costs the kernel 17.5 of its 39.2 us; removing the convert/multiply chain it
// feeds costs 0.3.  The fix is a layout the engine can choose at repack time: keep the index words per
// block, put the scale bytes in their own row-major array, and the same read becomes 32 consecutive
// bytes in one line for a 32-lane row group.
struct iq2xs_q72 {             // 72 bytes: d and the 32 index words, qs qword-aligned
    __half   d;
    uint16_t pad0[3];
    uint16_t qs[32];
};
static_assert(sizeof(iq2xs_q72) == 72, "iq2xs_q72 must be 72 bytes");
struct iq2xs_block8 {          // 80 bytes: same bytes, qs qword-aligned
    __half   d;
    uint16_t pad0[3];
    uint16_t qs[32];
    uint8_t  scales[8];
};
static_assert(sizeof(iq2xs_block8) == 80, "iq2xs_block8 must be 80 bytes");

constexpr int iq2xs_K = 256;
constexpr int iq2xs_SUB = 8;
constexpr int iq2xs_SUPER = iq2xs_K / QK8_0;
constexpr int iq2xs_GRID = 512;

static const uint64_t iq2xs_grid_h[iq2xs_GRID] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x080808080819192bULL,
    0x0808080808192b19ULL, 0x08080808082b0808ULL, 0x08080808082b082bULL, 0x08080808082b1919ULL,
    0x08080808082b2b08ULL, 0x0808080819080819ULL, 0x0808080819081908ULL, 0x080808081908192bULL,
    0x0808080819082b19ULL, 0x0808080819190808ULL, 0x080808081919082bULL, 0x0808080819191919ULL,
    0x0808080819192b08ULL, 0x08080808192b0819ULL, 0x08080808192b1908ULL, 0x080808082b080808ULL,
    0x080808082b08082bULL, 0x080808082b081919ULL, 0x080808082b082b08ULL, 0x080808082b190819ULL,
    0x080808082b191908ULL, 0x080808082b192b19ULL, 0x080808082b2b0808ULL, 0x0808081908080819ULL,
    0x0808081908081908ULL, 0x080808190808192bULL, 0x0808081908082b19ULL, 0x0808081908190808ULL,
    0x080808190819082bULL, 0x0808081908191919ULL, 0x0808081908192b08ULL, 0x0808081908192b2bULL,
    0x08080819082b0819ULL, 0x08080819082b1908ULL, 0x0808081919080808ULL, 0x080808191908082bULL,
    0x0808081919081919ULL, 0x0808081919082b08ULL, 0x0808081919190819ULL, 0x0808081919191908ULL,
    0x08080819192b0808ULL, 0x08080819192b2b08ULL, 0x080808192b080819ULL, 0x080808192b081908ULL,
    0x080808192b190808ULL, 0x0808082b08080808ULL, 0x0808082b0808082bULL, 0x0808082b08081919ULL,
    0x0808082b08082b08ULL, 0x0808082b08190819ULL, 0x0808082b08191908ULL, 0x0808082b082b0808ULL,
    0x0808082b19080819ULL, 0x0808082b19081908ULL, 0x0808082b19190808ULL, 0x0808082b19191919ULL,
    0x0808082b2b080808ULL, 0x0808082b2b082b2bULL, 0x0808190808080819ULL, 0x0808190808081908ULL,
    0x080819080808192bULL, 0x0808190808082b19ULL, 0x0808190808190808ULL, 0x080819080819082bULL,
    0x0808190808191919ULL, 0x0808190808192b08ULL, 0x08081908082b0819ULL, 0x08081908082b1908ULL,
    0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819081919ULL, 0x0808190819082b08ULL,
    0x0808190819190819ULL, 0x0808190819191908ULL, 0x080819081919192bULL, 0x08081908192b0808ULL,
    0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b190808ULL, 0x0808191908080808ULL,
    0x080819190808082bULL, 0x0808191908081919ULL, 0x0808191908082b08ULL, 0x0808191908190819ULL,
    0x0808191908191908ULL, 0x08081919082b0808ULL, 0x0808191919080819ULL, 0x0808191919081908ULL,
    0x0808191919190808ULL, 0x08081919192b0819ULL, 0x080819192b080808ULL, 0x0808192b08080819ULL,
    0x0808192b08081908ULL, 0x0808192b08190808ULL, 0x0808192b082b192bULL, 0x0808192b19080808ULL,
    0x0808192b1908082bULL, 0x0808192b2b081908ULL, 0x08082b0808080808ULL, 0x08082b080808082bULL,
    0x08082b0808081919ULL, 0x08082b0808082b08ULL, 0x08082b0808082b2bULL, 0x08082b0808190819ULL,
    0x08082b0808191908ULL, 0x08082b08082b0808ULL, 0x08082b08082b1919ULL, 0x08082b0819080819ULL,
    0x08082b0819081908ULL, 0x08082b0819190808ULL, 0x08082b0819192b08ULL, 0x08082b082b080808ULL,
    0x08082b082b2b0808ULL, 0x08082b082b2b2b2bULL, 0x08082b1908080819ULL, 0x08082b1908081908ULL,
    0x08082b1908190808ULL, 0x08082b1919080808ULL, 0x08082b192b080819ULL, 0x08082b192b082b19ULL,
    0x08082b2b08080808ULL, 0x08082b2b082b0808ULL, 0x08082b2b082b2b08ULL, 0x08082b2b2b19192bULL,
    0x08082b2b2b2b0808ULL, 0x0819080808080819ULL, 0x0819080808081908ULL, 0x081908080808192bULL,
    0x0819080808082b19ULL, 0x0819080808190808ULL, 0x081908080819082bULL, 0x0819080808191919ULL,
    0x0819080808192b08ULL, 0x08190808082b0819ULL, 0x08190808082b1908ULL, 0x0819080819080808ULL,
    0x081908081908082bULL, 0x0819080819081919ULL, 0x0819080819082b08ULL, 0x0819080819190819ULL,
    0x0819080819191908ULL, 0x08190808192b0808ULL, 0x08190808192b2b2bULL, 0x081908082b080819ULL,
    0x081908082b081908ULL, 0x081908082b190808ULL, 0x0819081908080808ULL, 0x081908190808082bULL,
    0x0819081908081919ULL, 0x0819081908082b08ULL, 0x0819081908190819ULL, 0x0819081908191908ULL,
    0x08190819082b0808ULL, 0x0819081919080819ULL, 0x0819081919081908ULL, 0x0819081919190808ULL,
    0x081908192b080808ULL, 0x081908192b191908ULL, 0x081908192b19192bULL, 0x0819082b08080819ULL,
    0x0819082b08081908ULL, 0x0819082b0808192bULL, 0x0819082b08190808ULL, 0x0819082b19080808ULL,
    0x0819082b192b0808ULL, 0x0819190808080808ULL, 0x081919080808082bULL, 0x0819190808081919ULL,
    0x0819190808082b08ULL, 0x0819190808190819ULL, 0x0819190808191908ULL, 0x08191908082b0808ULL,
    0x0819190819080819ULL, 0x0819190819081908ULL, 0x0819190819082b19ULL, 0x0819190819190808ULL,
    0x08191908192b1908ULL, 0x081919082b080808ULL, 0x0819191908080819ULL, 0x0819191908081908ULL,
    0x0819191908190808ULL, 0x0819191919080808ULL, 0x0819192b08080808ULL, 0x0819192b08191908ULL,
    0x0819192b19082b19ULL, 0x08192b0808080819ULL, 0x08192b0808081908ULL, 0x08192b0808190808ULL,
    0x08192b080819082bULL, 0x08192b0819080808ULL, 0x08192b0819191908ULL, 0x08192b082b08192bULL,
    0x08192b1908080808ULL, 0x08192b1908081919ULL, 0x08192b19192b192bULL, 0x08192b2b19190819ULL,
    0x08192b2b2b2b2b19ULL, 0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808081919ULL,
    0x082b080808082b08ULL, 0x082b080808082b2bULL, 0x082b080808190819ULL, 0x082b080808191908ULL,
    0x082b0808082b0808ULL, 0x082b080819080819ULL, 0x082b080819081908ULL, 0x082b080819190808ULL,
    0x082b08082b080808ULL, 0x082b08082b2b0808ULL, 0x082b081908080819ULL, 0x082b081908081908ULL,
    0x082b081908190808ULL, 0x082b081919080808ULL, 0x082b081919082b08ULL, 0x082b0819192b1919ULL,
    0x082b082b08080808ULL, 0x082b082b082b082bULL, 0x082b082b2b080808ULL, 0x082b082b2b2b2b08ULL,
    0x082b190808080819ULL, 0x082b190808081908ULL, 0x082b190808190808ULL, 0x082b1908082b2b19ULL,
    0x082b190819080808ULL, 0x082b191908080808ULL, 0x082b191919080819ULL, 0x082b19191919082bULL,
    0x082b19192b192b19ULL, 0x082b192b08080819ULL, 0x082b192b08192b2bULL, 0x082b192b2b2b192bULL,
    0x082b2b0808080808ULL, 0x082b2b0808082b08ULL, 0x082b2b0808082b2bULL, 0x082b2b08082b0808ULL,
    0x082b2b0819191919ULL, 0x082b2b082b082b08ULL, 0x082b2b082b2b082bULL, 0x082b2b19192b2b08ULL,
    0x082b2b192b190808ULL, 0x082b2b2b08082b08ULL, 0x082b2b2b082b0808ULL, 0x082b2b2b2b08082bULL,
    0x082b2b2b2b082b08ULL, 0x082b2b2b2b082b2bULL, 0x1908080808080819ULL, 0x1908080808081908ULL,
    0x190808080808192bULL, 0x1908080808082b19ULL, 0x1908080808190808ULL, 0x190808080819082bULL,
    0x1908080808191919ULL, 0x1908080808192b08ULL, 0x19080808082b0819ULL, 0x19080808082b1908ULL,
    0x1908080819080808ULL, 0x190808081908082bULL, 0x1908080819081919ULL, 0x1908080819082b08ULL,
    0x1908080819082b2bULL, 0x1908080819190819ULL, 0x1908080819191908ULL, 0x19080808192b0808ULL,
    0x19080808192b1919ULL, 0x190808082b080819ULL, 0x190808082b081908ULL, 0x190808082b190808ULL,
    0x1908081908080808ULL, 0x190808190808082bULL, 0x1908081908081919ULL, 0x1908081908082b08ULL,
    0x1908081908190819ULL, 0x1908081908191908ULL, 0x19080819082b0808ULL, 0x1908081919080819ULL,
    0x1908081919081908ULL, 0x1908081919190808ULL, 0x190808192b080808ULL, 0x190808192b081919ULL,
    0x190808192b2b082bULL, 0x1908082b08080819ULL, 0x1908082b08081908ULL, 0x1908082b08190808ULL,
    0x1908082b0819082bULL, 0x1908082b082b2b19ULL, 0x1908082b19080808ULL, 0x1908190808080808ULL,
    0x190819080808082bULL, 0x1908190808081919ULL, 0x1908190808082b08ULL, 0x1908190808190819ULL,
    0x1908190808191908ULL, 0x1908190808192b19ULL, 0x19081908082b0808ULL, 0x1908190819080819ULL,
    0x1908190819081908ULL, 0x1908190819190808ULL, 0x190819082b080808ULL, 0x190819082b191908ULL,
    0x1908191908080819ULL, 0x1908191908081908ULL, 0x1908191908190808ULL, 0x19081919082b1908ULL,
    0x1908191919080808ULL, 0x190819192b192b2bULL, 0x1908192b08080808ULL, 0x1908192b08082b2bULL,
    0x1908192b19081908ULL, 0x1908192b19190808ULL, 0x19082b0808080819ULL, 0x19082b0808081908ULL,
    0x19082b0808190808ULL, 0x19082b0819080808ULL, 0x19082b0819081919ULL, 0x19082b0819191908ULL,
    0x19082b08192b082bULL, 0x19082b1908080808ULL, 0x19082b1908190819ULL, 0x19082b1919081908ULL,
    0x19082b1919190808ULL, 0x19082b19192b2b19ULL, 0x19082b2b08081908ULL, 0x1919080808080808ULL,
    0x191908080808082bULL, 0x1919080808081919ULL, 0x1919080808082b08ULL, 0x1919080808190819ULL,
    0x1919080808191908ULL, 0x19190808082b0808ULL, 0x19190808082b2b08ULL, 0x1919080819080819ULL,
    0x1919080819081908ULL, 0x1919080819190808ULL, 0x191908082b080808ULL, 0x1919081908080819ULL,
    0x1919081908081908ULL, 0x1919081908190808ULL, 0x1919081908191919ULL, 0x1919081919080808ULL,
    0x191908191908082bULL, 0x1919082b08080808ULL, 0x1919082b19081908ULL, 0x1919082b2b2b2b2bULL,
    0x1919190808080819ULL, 0x1919190808081908ULL, 0x1919190808190808ULL, 0x19191908082b0819ULL,
    0x1919190819080808ULL, 0x19191908192b0808ULL, 0x191919082b080819ULL, 0x191919082b2b0819ULL,
    0x1919191908080808ULL, 0x1919191908082b08ULL, 0x191919192b080808ULL, 0x191919192b082b08ULL,
    0x1919192b082b0819ULL, 0x1919192b192b2b08ULL, 0x1919192b2b2b0819ULL, 0x19192b0808080808ULL,
    0x19192b0808191908ULL, 0x19192b0819080819ULL, 0x19192b0819190808ULL, 0x19192b082b192b19ULL,
    0x19192b1908192b2bULL, 0x19192b1919080808ULL, 0x19192b191908082bULL, 0x19192b2b2b081919ULL,
    0x192b080808080819ULL, 0x192b080808081908ULL, 0x192b080808190808ULL, 0x192b080819080808ULL,
    0x192b080819191908ULL, 0x192b0808192b082bULL, 0x192b08082b08192bULL, 0x192b08082b2b2b19ULL,
    0x192b081908080808ULL, 0x192b082b082b1908ULL, 0x192b082b19082b2bULL, 0x192b082b2b19082bULL,
    0x192b190808080808ULL, 0x192b19080819192bULL, 0x192b191908190808ULL, 0x192b191919080808ULL,
    0x192b191919081919ULL, 0x192b19192b2b1908ULL, 0x192b2b0808080819ULL, 0x192b2b08192b2b2bULL,
    0x192b2b19082b1919ULL, 0x192b2b2b0808192bULL, 0x192b2b2b19191908ULL, 0x192b2b2b192b082bULL,
    0x2b08080808080808ULL, 0x2b0808080808082bULL, 0x2b08080808081919ULL, 0x2b08080808082b08ULL,
    0x2b08080808190819ULL, 0x2b08080808191908ULL, 0x2b080808082b0808ULL, 0x2b080808082b2b2bULL,
    0x2b08080819080819ULL, 0x2b08080819081908ULL, 0x2b08080819190808ULL, 0x2b0808082b080808ULL,
    0x2b0808082b08082bULL, 0x2b0808082b2b2b08ULL, 0x2b0808082b2b2b2bULL, 0x2b08081908080819ULL,
    0x2b08081908081908ULL, 0x2b0808190808192bULL, 0x2b08081908190808ULL, 0x2b08081919080808ULL,
    0x2b08081919190819ULL, 0x2b08081919192b19ULL, 0x2b08082b08080808ULL, 0x2b08082b082b0808ULL,
    0x2b08082b2b080808ULL, 0x2b08082b2b08082bULL, 0x2b08082b2b2b0808ULL, 0x2b08082b2b2b2b08ULL,
    0x2b08190808080819ULL, 0x2b08190808081908ULL, 0x2b08190808190808ULL, 0x2b0819080819082bULL,
    0x2b08190808191919ULL, 0x2b08190819080808ULL, 0x2b081908192b0808ULL, 0x2b0819082b082b19ULL,
    0x2b08191908080808ULL, 0x2b08191919081908ULL, 0x2b0819192b2b1919ULL, 0x2b08192b08192b08ULL,
    0x2b08192b192b2b2bULL, 0x2b082b0808080808ULL, 0x2b082b0808082b08ULL, 0x2b082b08082b1919ULL,
    0x2b082b0819192b2bULL, 0x2b082b082b080808ULL, 0x2b082b082b08082bULL, 0x2b082b082b2b2b08ULL,
    0x2b082b190808192bULL, 0x2b082b2b082b082bULL, 0x2b082b2b2b080808ULL, 0x2b082b2b2b082b08ULL,
    0x2b082b2b2b19192bULL, 0x2b082b2b2b2b2b08ULL, 0x2b19080808080819ULL, 0x2b19080808081908ULL,
    0x2b19080808190808ULL, 0x2b19080819080808ULL, 0x2b1908081919192bULL, 0x2b1908082b081908ULL,
    0x2b19081908080808ULL, 0x2b190819082b082bULL, 0x2b190819192b1908ULL, 0x2b19082b1919192bULL,
    0x2b19082b2b082b19ULL, 0x2b19190808080808ULL, 0x2b19190808081919ULL, 0x2b19190819081908ULL,
    0x2b19190819190808ULL, 0x2b19190819192b08ULL, 0x2b191919082b2b19ULL, 0x2b1919192b190808ULL,
    0x2b1919192b19082bULL, 0x2b19192b19080819ULL, 0x2b192b0819190819ULL, 0x2b192b082b2b192bULL,
    0x2b192b1919082b19ULL, 0x2b192b2b08191919ULL, 0x2b192b2b192b0808ULL, 0x2b2b080808080808ULL,
    0x2b2b08080808082bULL, 0x2b2b080808082b08ULL, 0x2b2b080808082b2bULL, 0x2b2b0808082b0808ULL,
    0x2b2b0808082b2b2bULL, 0x2b2b08082b2b0808ULL, 0x2b2b081919190819ULL, 0x2b2b081919192b19ULL,
    0x2b2b08192b2b192bULL, 0x2b2b082b08080808ULL, 0x2b2b082b0808082bULL, 0x2b2b082b08082b08ULL,
    0x2b2b082b082b2b2bULL, 0x2b2b082b2b080808ULL, 0x2b2b082b2b2b0808ULL, 0x2b2b190819080808ULL,
    0x2b2b19082b191919ULL, 0x2b2b192b192b1919ULL, 0x2b2b192b2b192b08ULL, 0x2b2b2b0808082b2bULL,
    0x2b2b2b08082b0808ULL, 0x2b2b2b08082b082bULL, 0x2b2b2b08082b2b08ULL, 0x2b2b2b082b2b0808ULL,
    0x2b2b2b082b2b2b08ULL, 0x2b2b2b1908081908ULL, 0x2b2b2b192b081908ULL, 0x2b2b2b192b08192bULL,
    0x2b2b2b2b082b2b08ULL, 0x2b2b2b2b082b2b2bULL, 0x2b2b2b2b2b190819ULL, 0x2b2b2b2b2b2b2b2bULL,
};

template <typename BLK = iq2xs_block>
inline void dequantize_row_iq2xs(const BLK * x, float * y, int k) {
    const int nb = k / iq2xs_K;
    for (int i = 0; i < nb; ++i) {
        const float d = __half2float(x[i].d);
        for (int ib = 0; ib < iq2xs_SUB; ++ib) {
            const float db0 = d * (0.5f + (float)(x[i].scales[ib] & 0xF)) * 0.25f;
            const float db1 = d * (0.5f + (float)(x[i].scales[ib] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint16_t w = x[i].qs[4 * ib + l];
                const uint64_t g = iq2xs_grid_h[w & 511];
                const int v7 = w >> 9;
                const uint8_t sb = (uint8_t)(v7 ^ ((__builtin_popcount(v7) & 1) << 7));
                const float dl = (l < 2) ? db0 : db1;
                for (int j = 0; j < 8; ++j) {
                    const int gb = (int)((g >> (8 * j)) & 0xFF);
                    y[j] = dl * (float)gb * ((sb >> j) & 1 ? -1.f : 1.f);
                }
                y += 8;
            }
        }
    }
}

template <typename BLK = iq2xs_block>
inline float dot_iq2xs_q8_ref(const BLK * w, const int8_t * aq, const __half * ad, int nblk) {
    float acc = 0.f;
    for (int b = 0; b < nblk; ++b) {
        const BLK & blk = w[b / iq2xs_SUPER];
        const int ib = b % iq2xs_SUPER;
        const float db0 = __half2float(blk.d) * (0.5f + (float)(blk.scales[ib] & 0xF)) * 0.25f;
        const float db1 = __half2float(blk.d) * (0.5f + (float)(blk.scales[ib] >> 4)) * 0.25f;
        int isum0 = 0, isum1 = 0;
        for (int l = 0; l < 4; ++l) {
            const uint16_t wv = blk.qs[4 * ib + l];
            const uint64_t g = iq2xs_grid_h[wv & 511];
            const int v7 = wv >> 9;
            const uint8_t sb = (uint8_t)(v7 ^ ((__builtin_popcount(v7) & 1) << 7));
            for (int j = 0; j < 8; ++j) {
                const int gb = (int)((g >> (8 * j)) & 0xFF) * ((sb >> j) & 1 ? -1 : 1);
                if (l < 2) isum0 += gb * (int)aq[b * QK8_0 + l * 8 + j];
                else       isum1 += gb * (int)aq[b * QK8_0 + l * 8 + j];
            }
        }
        acc += __half2float(ad[b]) * (db0 * (float)isum0 + db1 * (float)isum1);
    }
    return acc;
}

// Packer for the bench: scale 0 in both nibbles (db = d/4), d so grid magnitude 43 covers the
// block maximum, signs from each value, nearest of the 512 grid entries per 8 values.
template <typename BLK = iq2xs_block>
inline void pack_iq2xs_row(const float * x, BLK * out, int K) {
    const int nb = K / iq2xs_K;
    for (int i = 0; i < nb; ++i) {
        BLK & blk = out[i];
        float amax = 0.f;
        for (int q = 0; q < iq2xs_K; ++q) amax = std::max(amax, fabsf(x[i * iq2xs_K + q]));
        const float db = amax > 0.f ? amax / 43.f : 1.f;
        blk.d = __float2half(db * 4.f);
        std::fill(blk.scales, blk.scales + 8, 0);
        for (int ib = 0; ib < iq2xs_SUB; ++ib) {
            for (int l = 0; l < 4; ++l) {
                int signs = 0, t[8];
                for (int j = 0; j < 8; ++j) {
                    const float v = x[i * iq2xs_K + ib * 32 + l * 8 + j] / db;
                    const int q = (int)lrintf(v);
                    if (q < 0) signs |= 1 << j;
                    t[j] = std::abs(q);
                }
                int best = 0; float bd = 1e30f;
                for (int g = 0; g < iq2xs_GRID; ++g) {
                    const uint64_t gw = iq2xs_grid_h[g];
                    float d2 = 0.f;
                    for (int j = 0; j < 8; ++j) {
                        const float df = (float)((gw >> (8 * j)) & 0xFF) - (float)t[j];
                        d2 += df * df;
                    }
                    if (d2 < bd) { bd = d2; best = g; }
                }
                signs &= 127;
                if (__builtin_popcount(signs) & 1) signs ^= 128;
                blk.qs[4 * ib + l] = (uint16_t)((best & 511) | ((signs & 127) << 9));
            }
        }
    }
}

// ---------------------------------------------------------------- device side

// One lane per 32-value sub-block: four (index+signs, 16-bit read) groups of 8 values.
//
// The scale is per *16* values (db = d*(0.5+nibble)*0.25, low nibble for the first two groups and
// the high nibble for the last two), so this keeps two accumulators and returns the sub-block's
// value already scaled by its own pair of nibbles -- the caller multiplies by d and the
// activation's scale.
// ABL is R50's ladder, not a correctness option (each arm computes something wrong on purpose):
//   1  fixed scale nibbles    2  no sign table read    4  no V_DOT4, the dot replaced by adds
template <typename BLK, int GS = 2, int ABL = 0, bool SOA = false, bool SPLIT = false>
__device__ inline float dot32_iq2xs(const BLK & blk, int ib, const int * a,
                                    const uint32_t * grid2, const uint2 * sgn,
                                    uint8_t sbyte = 0, const uint32_t * sgx = nullptr,
                                    const uint32_t * sgy = nullptr) {
    int isum[2] = {0, 0};
    // R49: the index load's width depends on the layout (see iq2xs_block4/8); GS == 3 pads the grid's
    // LDS entries so a 512-entry random gather does not average four dwords per bank.
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint16_t wv;
        if constexpr (sizeof(BLK) == 74) {             // ggml's layout: 2-byte loads, 2-byte aligned
            wv = blk.qs[4 * ib + l];
        } else if constexpr (sizeof(BLK) == 76) {      // dword-aligned: two 32-bit loads, four entries
            const uint32_t w2 = reinterpret_cast<const uint32_t *>(blk.qs)[2 * ib + (l >> 1)];
            wv = (uint16_t)(w2 >> (16 * (l & 1)));
        } else {                                       // qword-aligned: one 64-bit load, four entries
            const uint64_t w4 = reinterpret_cast<const uint64_t *>(blk.qs)[ib];
            wv = (uint16_t)(w4 >> (16 * l));
        }
        const int idx = wv & 511;
        const int sidx = wv >> 9;
        // R51 splits what R50's level 2 lumped together.  32 deletes the negate ALU and keeps both
        // gathers; 64 and 128 keep every instruction but move the sign and grid reads to lane-addressed
        // slots, which is the cheapest bank pattern each width can have (two phases for a 64-bit LDS
        // read, one for a 32-bit gather).  Each arm sinks the value it stops using, because R50's level
        // 4 showed that an unused load silently disappears.
        uint2 inc;
        if (ABL & 2) inc = make_uint2(0u, 0u);
        else if (ABL & 64) inc = sgn[threadIdx.x & 31];        // R51's lower bound for the packed form
        else if (SPLIT) { inc.x = sgx[sidx]; inc.y = sgy[sidx]; }  // R51's fix: two conflict-free reads
        else inc = sgn[sidx];
        int &acc = isum[l / 2];
        const int ge = (ABL & 128) ? (int)(threadIdx.x & 31) : GS * idx;
        if (ABL & 32) {                   // no negate ALU: the grid dword goes into the dot raw
            acc = __builtin_amdgcn_sdot4((int)grid2[ge + 0], a[2 * l + 0], acc, false);
            acc = __builtin_amdgcn_sdot4((int)grid2[ge + 1], a[2 * l + 1], acc, false);
            acc -= (int)((inc.x ^ inc.y) >> 31) + (int)(sidx >> 5);
        } else if (ABL & 64) {            // conflict-free sign address, negation still applied
            acc = __builtin_amdgcn_sdot4(negate4(grid2[ge + 0], inc.x), a[2 * l + 0], acc, false);
            acc = __builtin_amdgcn_sdot4(negate4(grid2[ge + 1], inc.y), a[2 * l + 1], acc, false);
            acc -= (int)(sidx >> 5);
        } else if (ABL & 256) {           // R51: the same entry as ONE 64-bit LDS read (bit-identical)
            const uint64_t gq = *reinterpret_cast<const uint64_t *>(&grid2[ge]);
            acc = __builtin_amdgcn_sdot4(negate4((uint32_t)gq, inc.x), a[2 * l + 0], acc, false);
            acc = __builtin_amdgcn_sdot4(negate4((uint32_t)(gq >> 32), inc.y), a[2 * l + 1], acc,
                                         false);
        } else if (ABL & 128) {           // conflict-free grid address
            acc = __builtin_amdgcn_sdot4(negate4(grid2[ge + 0], inc.x), a[2 * l + 0], acc, false);
            acc = __builtin_amdgcn_sdot4(negate4(grid2[ge + 1], inc.y), a[2 * l + 1], acc, false);
            acc -= (int)((idx >> 5) & 1);
        } else if (ABL & 4) {             // no dots: the same loads, the same adds, no V_DOT4
            const uint32_t g0 = grid2[ge + 0], g1 = grid2[ge + 1];
            acc += (int)(g0 ^ (g0 >> 8) ^ (g0 >> 16) ^ (g0 >> 24))
                 + (int)(g1 ^ (g1 >> 8) ^ (g1 >> 16) ^ (g1 >> 24))
                 + a[2 * l + 0] + a[2 * l + 1];
        } else {
            acc = __builtin_amdgcn_sdot4(negate4(grid2[ge + 0], inc.x), a[2 * l + 0], acc, false);
            acc = __builtin_amdgcn_sdot4(negate4(grid2[ge + 1], inc.y), a[2 * l + 1], acc, false);
        }
    }
    // 8 and 16 split the epilogue's two remaining suspects (R50): the byte load that carries the two
    // 4-bit scale nibbles, and the convert/multiply chain that applies them.  Neither is correct.
    unsigned sc;
    if constexpr (SOA) sc = sbyte;
    else sc = blk.scales[ib];                    // dead under ABL 8, so that arm really drops the load
    if (ABL & 8) {
        const float s0 = 4.5f, s1 = 4.5f;                       // same epilogue, no scale byte load
        return 0.25f * (s0 * (float)isum[0] + s1 * (float)isum[1]);
    }
    if (ABL & 16) return 0.125f * (float)(isum[0] + isum[1] + (int)sc);   // load, no chain
    if (ABL & 1) return 0.125f * (float)(isum[0] + isum[1]);   // one accumulator's worth of scale math
    const float s0 = 0.5f + (float)(sc & 0xF);
    const float s1 = 0.5f + (float)(sc >> 4);
    return 0.25f * (s0 * (float)isum[0] + s1 * (float)isum[1]);
}

// The grid is stored in LDS as two dword halves and read as two b32 gathers, not one b64: on
// gfx906 a 64-bit LDS read costs two phases, and a random 8-byte gather out of a 4-8 KB table
// measured 1.5x slower than the same work out of a 1 KB one (R30).  Same bytes, different width.
template <int GS = 2, bool SPLIT = false>
__device__ inline void iq2xs_build_grid(uint32_t * grid2, uint2 * signs, int tid, int nthreads,
                                       uint32_t * sgx = nullptr, uint32_t * sgy = nullptr) {
    for (int g = tid; g < iq2xs_GRID; g += nthreads) {
        grid2[GS * g + 0] = (uint32_t)iq2xs_grid_h[g];
        grid2[GS * g + 1] = (uint32_t)(iq2xs_grid_h[g] >> 32);
    }
    if constexpr (SPLIT) build_sign_pair_table_split(sgx, sgy, tid, nthreads);
    else build_sign_pair_table(signs, tid, nthreads);
}

template <int SLOTS, int LPR = WAVE, typename BLK = iq2xs_block, int GS = 2, int ABL = 0,
          bool SOA = false, bool SPLIT = false>
__global__ __launch_bounds__(256, 2)
void k_gemv_iq2xs(const BLK * __restrict__ W, const int8_t * __restrict__ Aq,
                  const __half * __restrict__ Ad, float * __restrict__ out, int M, int nblk,
                  const uint8_t * __restrict__ scl = nullptr) {
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;

    __shared__ __align__(8) uint32_t grid[GS * iq2xs_GRID];   // ABL 256 reads an entry as one qword
    __shared__ uint2 sgn[128];
    __shared__ uint32_t sgx[128], sgy[128];
    iq2xs_build_grid<GS, SPLIT>(grid, sgn, threadIdx.x, blockDim.x, sgx, sgy);

    int aq[SLOTS][8];
    float asc[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int b = ll + s * LPR;
        const bool ok = b < nblk;
        int4 a0 = make_int4(0, 0, 0, 0), a1 = a0;
        if (ok) {
            const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)b * QK8_0);
            a0 = ap[0];
            a1 = ap[1];
        }
        aq[s][0] = a0.x; aq[s][1] = a0.y; aq[s][2] = a0.z; aq[s][3] = a0.w;
        aq[s][4] = a1.x; aq[s][5] = a1.y; aq[s][6] = a1.z; aq[s][7] = a1.w;
        asc[s] = ok ? __half2float(Ad[b]) : 0.f;
    }

    const int super_row = nblk / iq2xs_SUPER;
    for (int r = (blockIdx.x * NGRP + grp); r < M; r += stride) {
        const BLK * wr = W + (size_t)r * super_row;
        // R50: one coalesced read per row, issued before the dots, rather than a byte read parked in
        // front of the multiply that needs it
        uint8_t sb[SLOTS] = {0};
        if constexpr (SOA) {
            const uint8_t * sp = scl + (size_t)r * nblk;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int b = ll + s * LPR;
                sb[s] = b < nblk ? sp[b] : (uint8_t)0;
            }
        }
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const int b = ll + s * LPR;
            if (b >= nblk) continue;              // predicated, not a wave exit
            const BLK & blk = wr[b / iq2xs_SUPER];
            const int j = b % iq2xs_SUPER;
            acc += __half2float(blk.d) * asc[s]
                 * dot32_iq2xs<BLK, GS, ABL, SOA, SPLIT>(blk, j, aq[s], grid, sgn, sb[s], sgx, sgy);
        }
        const float v = (LPR == WAVE) ? wave_sum(acc, ll)
                         : (LPR == WAVE / 2) ? half_wave_sum(acc) : lpr_sum<LPR>(acc);
        if (ll == 0) out[r] = v;
    }
}

template <int SLOTS, int LPR = WAVE, typename BLK = iq2xs_block, int GS = 2, int ABL = 0,
          bool SOA = false, bool SPLIT = false, int ROWS = 4>
__global__ __launch_bounds__(256, 2)
void k_gemv_moe_union_iq2xs(const BLK * __restrict__ W, const int8_t * __restrict__ Aq,
                            const __half * __restrict__ Ad, float * __restrict__ out,
                            const int2 * __restrict__ assign, int rows, int nblk,
                            const uint8_t * __restrict__ scl = nullptr) {
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;
    const int a = blockIdx.y;

    __shared__ __align__(8) uint32_t grid[GS * iq2xs_GRID];   // ABL 256 reads an entry as one qword
    __shared__ uint2 sgn[128];
    __shared__ uint32_t sgx[128], sgy[128];
    iq2xs_build_grid<GS, SPLIT>(grid, sgn, threadIdx.x, blockDim.x, sgx, sgy);

    const int2 sel = assign[a];
    const int super_row = nblk / iq2xs_SUPER;
    const BLK * wbase = W + (size_t)sel.x * rows * super_row;
    float * obase = out + (size_t)a * rows;

    int aq[SLOTS][8];
    float asc[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int b = ll + s * LPR;
        const bool ok = b < nblk;
        int4 a0 = make_int4(0, 0, 0, 0), a1 = a0;
        if (ok) {
            const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)sel.y * nblk * QK8_0) + 2 * b;
            a0 = ap[0];
            a1 = ap[1];
        }
        aq[s][0] = a0.x; aq[s][1] = a0.y; aq[s][2] = a0.z; aq[s][3] = a0.w;
        aq[s][4] = a1.x; aq[s][5] = a1.y; aq[s][6] = a1.z; aq[s][7] = a1.w;
        asc[s] = ok ? __half2float(Ad[(size_t)sel.y * nblk + b]) : 0.f;
    }

    for (int r0 = (blockIdx.x * NGRP + grp) * ROWS; r0 < rows; r0 += stride * ROWS) {
#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= rows) break;                       // group-uniform, never a wave break
            const BLK * wr = wbase + (size_t)row * super_row;
            uint8_t sb[SLOTS] = {0};
            if constexpr (SOA) {
                const uint8_t * sp = scl + ((size_t)sel.x * rows + row) * nblk;
#pragma unroll
                for (int s = 0; s < SLOTS; ++s) {
                    const int b = ll + s * LPR;
                    sb[s] = b < nblk ? sp[b] : (uint8_t)0;
                }
            }
            float acc = 0.f;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int b = ll + s * LPR;
                if (b >= nblk) continue;                  // predicated, not a wave exit
                const BLK & blk = wr[b / iq2xs_SUPER];
                const int j = b % iq2xs_SUPER;
            acc += __half2float(blk.d) * asc[s]
                 * dot32_iq2xs<BLK, GS, ABL, SOA, SPLIT>(blk, j, aq[s], grid, sgn, sb[s], sgx, sgy);
            }
            const float v = (LPR == WAVE) ? wave_sum(acc, ll)
                         : (LPR == WAVE / 2) ? half_wave_sum(acc) : lpr_sum<LPR>(acc);
            if (ll == 0) obase[row] = v;
        }
    }
}

constexpr int iq2xs_lpr_for(int nblk) { return nblk <= 16 ? WAVE / 4 : (nblk <= 96 ? WAVE / 2 : WAVE); }
constexpr int iq2xs_lpr_group_for(int nblk) { return nblk <= 16 ? WAVE / 4 : iq2xs_lpr_for(nblk); }

template <int LPR, int SLOTS, typename BLK = iq2xs_block, int GS = 2, int ABL = 0, bool SOA = false,
          bool SPLIT = false>
inline void launch_gemv_iq2xs_arm(const void * W, const void * Aq, const void * Ad, float * out,
                                  int M, int nblk, hipStream_t s, const uint8_t * scl = nullptr) {
    const int bx = std::min(512, (M + (256 / LPR) - 1) / (256 / LPR));
    k_gemv_iq2xs<SLOTS, LPR, BLK, GS, ABL, SOA, SPLIT><<<bx, 256, 0, s>>>((const BLK *)W,
                                                (const int8_t *)Aq, (const __half *)Ad, out, M, nblk,
                                                scl);
}

// BLK picks the layout (74 B ggml / 76 B dword / 80 B qword) and GS the grid's LDS entry stride;
// both default to what the engine used before R49.
template <typename BLK = iq2xs_block, int GS = 2, int ABL = 0, bool SOA = false, bool SPLIT = false>
inline void launch_gemv_iq2xs(const void * W, const void * Aq, const void * Ad, float * out, int M,
                              int nblk, hipStream_t s, const uint8_t * scl = nullptr) {
    if (nblk % iq2xs_SUPER) { fprintf(stderr, "gemv_iq2xs: nblk %d is not a multiple of %d\n",
                                      nblk, iq2xs_SUPER); abort(); }
    const int lpr = iq2xs_lpr_for(nblk), slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "gemv_iq2xs: nblk %d needs more than 3 slots\n", nblk); abort(); }
#define LLG(LPR, S) launch_gemv_iq2xs_arm<LPR, S, BLK, GS, ABL, SOA, SPLIT>(W, Aq, Ad, out, M, nblk, s, scl)
    if (lpr == WAVE / 4) {
        if (slots == 1)      LLG(WAVE / 4, 1);
    } else if (lpr == WAVE / 2) {
        if (slots == 1)      LLG(WAVE / 2, 1);
        else if (slots == 2) LLG(WAVE / 2, 2);
        else                 LLG(WAVE / 2, 3);
    } else {
        if (slots == 1)      LLG(WAVE, 1);
        else if (slots == 2) LLG(WAVE, 2);
        else                 LLG(WAVE, 3);
    }
#undef LLG
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  iq2xs launch failed: %s (nblk %d)\n", hipGetErrorString(e), nblk);
}

template <int LPR, int SLOTS, typename BLK = iq2xs_block, int GS = 2, int ABL = 0, bool SOA = false,
          bool SPLIT = false>
inline void launch_gemv_moe_union_iq2xs_arm(const void * W, const void * Aq, const void * Ad,
                                            float * out, const int2 * assign, int rows, int nblk,
                                            int nassign, hipStream_t s,
                                            const uint8_t * scl = nullptr) {
    if (nassign < 32) {   // R162: see iq3s.hpp
        const dim3 grid(moe_union_bx(rows, nassign, 3, 256 / LPR), nassign);
        k_gemv_moe_union_iq2xs<SLOTS, LPR, BLK, GS, ABL, SOA, SPLIT, 3><<<grid, 256, 0, s>>>(
            (const BLK *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, rows, nblk, scl);
        return;
    }
    const dim3 grid(moe_union_bx(rows, nassign, 4, 256 / LPR), nassign);   // R120/R159: see q8.hpp
    k_gemv_moe_union_iq2xs<SLOTS, LPR, BLK, GS, ABL, SOA, SPLIT><<<grid, 256, 0, s>>>(
        (const BLK *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, rows, nblk, scl);
}

template <typename BLK = iq2xs_block, int GS = 2, int ABL = 0, bool SOA = false, bool SPLIT = false>
inline void launch_gemv_moe_union_iq2xs(const void * W, const void * Aq, const void * Ad,
                                        float * out, const int2 * assign, int rows, int nblk,
                                        int nassign, hipStream_t s,
                                        const uint8_t * scl = nullptr) {
    if (nblk % iq2xs_SUPER) { fprintf(stderr, "moe_union_iq2xs: nblk %d\n", nblk); abort(); }
    const int lpr = iq2xs_lpr_for(nblk), slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "moe_union_iq2xs: nblk %d\n", nblk); abort(); }
#define LLU(LPR, S) launch_gemv_moe_union_iq2xs_arm<LPR, S, BLK, GS, ABL, SOA, SPLIT>(W, Aq, Ad, out, \
                                                                     assign, rows, nblk, nassign, s, scl)
    if (lpr == WAVE / 4) {
        if (slots == 1)      LLU(WAVE / 4, 1);
    } else if (lpr == WAVE / 2) {
        if (slots == 1)      LLU(WAVE / 2, 1);
        else if (slots == 2) LLU(WAVE / 2, 2);
        else                 LLU(WAVE / 2, 3);
    } else {
        if (slots == 1)      LLU(WAVE, 1);
        else if (slots == 2) LLU(WAVE, 2);
        else                 LLU(WAVE, 3);
    }
#undef LLU
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  iq2xs union failed: %s (nblk %d)\n", hipGetErrorString(e), nblk);
}


// R131: grouped IQ2_XS union -- decode the grid words once per weight sub-block and dot them against
// up to G tokens in one expert slot.
template <int SLOTS, int LPR, int G, typename BLK = iq2xs_block, int ROWS = 4>
__global__ __launch_bounds__(256, 2)
void k_gemv_moe_group_iq2xs(const BLK * __restrict__ W, const int8_t * __restrict__ Aq,
                            const __half * __restrict__ Ad, float * __restrict__ out,
                            const int2 * __restrict__ assign, const int * __restrict__ order,
                            const int * __restrict__ off, const int2 * __restrict__ gdesc,
                            const int * __restrict__ ngroups, int rows, int nblk) {
    constexpr int GS = 2;
    const int gid = blockIdx.y;
    if (gid >= ngroups[0]) return;
    const int2 gd = gdesc[gid];
    const int slot = gd.x, beg = gd.y;
    const int ng = min(G, off[slot + 1] - beg);
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;

    __shared__ __align__(8) uint32_t grid[GS * iq2xs_GRID];
    __shared__ uint2 sgn[128];
    iq2xs_build_grid<GS, false>(grid, sgn, threadIdx.x, blockDim.x);

    const int super_row = nblk / iq2xs_SUPER;
    const BLK * wbase = W + (size_t)slot * rows * super_row;

    int aq[G][SLOTS][8];
    float asc[G][SLOTS];
#pragma unroll
    for (int gj = 0; gj < G; ++gj) {
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const int b = ll + s * LPR;
            if (b < nblk) {
                const int2 sel = assign[order[beg + gj]];
                const int4 * ap = reinterpret_cast<const int4 *>(
                    Aq + (size_t)sel.y * nblk * QK8_0) + 2 * b;
                const int4 a0 = ap[0], a1 = ap[1];
                aq[gj][s][0] = a0.x; aq[gj][s][1] = a0.y; aq[gj][s][2] = a0.z; aq[gj][s][3] = a0.w;
                aq[gj][s][4] = a1.x; aq[gj][s][5] = a1.y; aq[gj][s][6] = a1.z; aq[gj][s][7] = a1.w;
                asc[gj][s] = __half2float(Ad[(size_t)sel.y * nblk + b]);
            } else {
                asc[gj][s] = 0.f;
#pragma unroll
                for (int m = 0; m < 8; ++m) aq[gj][s][m] = 0;
            }
        }
    }

    auto run_rows = [&](auto full_c) {
        constexpr bool FULL = decltype(full_c)::value;
    for (int r0 = (blockIdx.x * NGRP + grp) * ROWS; r0 < rows; r0 += stride * ROWS) {
#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= rows) break;
            const BLK * wr = wbase + (size_t)row * super_row;
            float acc[G];
#pragma unroll
            for (int gj = 0; gj < G; ++gj) acc[gj] = 0.f;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int b = ll + s * LPR;
                if (b >= nblk) continue;
                const BLK & blk = wr[b / iq2xs_SUPER];
                const int ib = b % iq2xs_SUPER;
                const uint32_t sc = (uint32_t)blk.scales[ib];
                const float hd = __half2float(blk.d);
                int i0[G], i1[G];
#pragma unroll
                for (int gj = 0; gj < G; ++gj) { i0[gj] = 0; i1[gj] = 0; }
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    uint16_t wv;
                    if constexpr (sizeof(BLK) == 74) wv = blk.qs[4 * ib + l];
                    else if constexpr (sizeof(BLK) == 76) {
                        const uint32_t w2 = reinterpret_cast<const uint32_t *>(blk.qs)[2 * ib + (l >> 1)];
                        wv = (uint16_t)(w2 >> (16 * (l & 1)));
                    } else {
                        const uint64_t w4 = reinterpret_cast<const uint64_t *>(blk.qs)[ib];
                        wv = (uint16_t)(w4 >> (16 * l));
                    }
                    const int idx = wv & 511;
                    const uint2 inc = sgn[wv >> 9];
                    const int ge = GS * idx;
                    const int w0 = negate4(grid[ge + 0], inc.x);
                    const int w1 = negate4(grid[ge + 1], inc.y);
#pragma unroll
                    for (int gj = 0; gj < G; ++gj) {
                        if (!FULL && gj >= ng) continue;
                        if (l < 2) {
                            i0[gj] = __builtin_amdgcn_sdot4(w0, aq[gj][s][2 * l + 0], i0[gj], false);
                            i0[gj] = __builtin_amdgcn_sdot4(w1, aq[gj][s][2 * l + 1], i0[gj], false);
                        } else {
                            i1[gj] = __builtin_amdgcn_sdot4(w0, aq[gj][s][2 * l + 0], i1[gj], false);
                            i1[gj] = __builtin_amdgcn_sdot4(w1, aq[gj][s][2 * l + 1], i1[gj], false);
                        }
                    }
                }
                const float s0 = 0.5f + (float)(sc & 0xF);
                const float s1 = 0.5f + (float)(sc >> 4);
#pragma unroll
                for (int gj = 0; gj < G; ++gj) {
                    if (!FULL && gj >= ng) continue;
                    const float dot = 0.25f * (s0 * (float)i0[gj] + s1 * (float)i1[gj]);
                    acc[gj] += hd * asc[gj][s] * dot;
                }
            }
#pragma unroll
            for (int gj = 0; gj < G; ++gj) {
                if (gj >= ng) continue;
                const float v = (LPR == WAVE) ? wave_sum(acc[gj], ll)
                           : (LPR == WAVE / 2) ? half_wave_sum(acc[gj]) : lpr_sum<LPR>(acc[gj]);
                if (ll == 0) out[(size_t)order[beg + gj] * (size_t)rows + row] = v;
            }
        }
    }
    };
    if (ng == G) run_rows(std::true_type{});
    else run_rows(std::false_type{});
}

// R138: staged-LDS grouped arm with the stride-12-int activation layout; G=4 keeps the staged data at
// 13 KB (vs 26 KB at G=8) with the same per-output reduction order.
template <int SLOTS, int LPR, int G, typename BLK = iq2xs_block, int ROWS = 4>
__global__ __launch_bounds__(256, 2)
void k_gemv_moe_group_iq2xs_lds(const BLK * __restrict__ W, const int8_t * __restrict__ Aq,
                                const __half * __restrict__ Ad, float * __restrict__ out,
                                const int2 * __restrict__ assign, const int * __restrict__ order,
                                const int * __restrict__ off, const int2 * __restrict__ gdesc,
                                const int * __restrict__ ngroups, int rows, int nblk) {
    constexpr int GS = 2;
    const int gid = blockIdx.y;
    if (gid >= ngroups[0]) return;
    const int2 gd = gdesc[gid];
    const int slot = gd.x, beg = gd.y;
    const int ng = min(G, off[slot + 1] - beg);
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;

    __shared__ __align__(8) uint32_t grid[GS * iq2xs_GRID];
    __shared__ uint2 sgn[128];
    iq2xs_build_grid<GS, false>(grid, sgn, threadIdx.x, blockDim.x);

    extern __shared__ int8_t smem[];
    int * s_a = reinterpret_cast<int *>(smem);
    float * s_d = reinterpret_cast<float *>(smem + (size_t)G * SLOTS * LPR * 12 * sizeof(int));
    const int nslot = ng * SLOTS * LPR;
    for (int i = threadIdx.x; i < nslot; i += 256) {
        const int ll_ = i % LPR;
        const int rest = i / LPR;
        const int s_ = rest % SLOTS;
        const int gj = rest / SLOTS;
        const int b = ll_ + s_ * LPR;
        int4 a0 = make_int4(0, 0, 0, 0), a1 = make_int4(0, 0, 0, 0);
        float d = 0.f;
        if (gj < ng && b < nblk) {
            const int2 sel = assign[order[beg + gj]];
            const int4 * ap = reinterpret_cast<const int4 *>(
                Aq + (size_t)sel.y * nblk * QK8_0) + 2 * b;
            a0 = ap[0]; a1 = ap[1];
            d = __half2float(Ad[(size_t)sel.y * nblk + b]);
        }
        int * dst = s_a + (size_t)i * 12;
        dst[0] = a0.x; dst[1] = a0.y; dst[2] = a0.z; dst[3] = a0.w;
        dst[4] = a1.x; dst[5] = a1.y; dst[6] = a1.z; dst[7] = a1.w;
        s_d[i] = d;
    }
    __syncthreads();

    const int super_row = nblk / iq2xs_SUPER;
    const BLK * wbase = W + (size_t)slot * rows * super_row;

    auto run_rows = [&](auto full_c) {
        constexpr bool FULL = decltype(full_c)::value;
        for (int r0 = (blockIdx.x * NGRP + grp) * ROWS; r0 < rows; r0 += stride * ROWS) {
#pragma unroll 1
            for (int r = 0; r < ROWS; ++r) {
                const int row = r0 + r;
                if (row >= rows) break;
                const BLK * wr = wbase + (size_t)row * super_row;
                float acc[G];
#pragma unroll
                for (int gj = 0; gj < G; ++gj) acc[gj] = 0.f;
#pragma unroll
                for (int s = 0; s < SLOTS; ++s) {
                    const int b = ll + s * LPR;
                    if (b >= nblk) continue;
                    const BLK & blk = wr[b / iq2xs_SUPER];
                    const int ib = b % iq2xs_SUPER;
                    const uint32_t sc = (uint32_t)blk.scales[ib];
                    const float hd = __half2float(blk.d);
                    int wv[8];
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        uint16_t w16;
                        if constexpr (sizeof(BLK) == 74) w16 = blk.qs[4 * ib + l];
                        else if constexpr (sizeof(BLK) == 76) {
                            const uint32_t w2 = reinterpret_cast<const uint32_t *>(blk.qs)[2 * ib + (l >> 1)];
                            w16 = (uint16_t)(w2 >> (16 * (l & 1)));
                        } else {
                            const uint64_t w4 = reinterpret_cast<const uint64_t *>(blk.qs)[ib];
                            w16 = (uint16_t)(w4 >> (16 * l));
                        }
                        const int idx = w16 & 511;
                        const uint2 inc = sgn[w16 >> 9];
                        const int ge = GS * idx;
                        wv[2 * l + 0] = negate4(grid[ge + 0], inc.x);
                        wv[2 * l + 1] = negate4(grid[ge + 1], inc.y);
                    }
                    const float s0 = 0.5f + (float)(sc & 0xF);
                    const float s1 = 0.5f + (float)(sc >> 4);
#pragma unroll
                    for (int gj = 0; gj < G; ++gj) {
                        if (!FULL && gj >= ng) continue;
                        const int idx = (gj * SLOTS + s) * LPR + ll;
                        const int4 * ap = reinterpret_cast<const int4 *>(s_a + (size_t)idx * 12);
                        const int4 a0 = ap[0], a1 = ap[1];
                        const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                        int i0 = 0, i1 = 0;
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            if (l < 2) {
                                i0 = __builtin_amdgcn_sdot4(wv[2 * l + 0], a[2 * l + 0], i0, false);
                                i0 = __builtin_amdgcn_sdot4(wv[2 * l + 1], a[2 * l + 1], i0, false);
                            } else {
                                i1 = __builtin_amdgcn_sdot4(wv[2 * l + 0], a[2 * l + 0], i1, false);
                                i1 = __builtin_amdgcn_sdot4(wv[2 * l + 1], a[2 * l + 1], i1, false);
                            }
                        }
                        const float dot = 0.25f * (s0 * (float)i0 + s1 * (float)i1);
                        acc[gj] += hd * s_d[idx] * dot;
                    }
                }
#pragma unroll
                for (int gj = 0; gj < G; ++gj) {
                    if (gj >= ng) continue;
                    const float v = (LPR == WAVE) ? wave_sum(acc[gj], ll)
                               : (LPR == WAVE / 2) ? half_wave_sum(acc[gj]) : lpr_sum<LPR>(acc[gj]);
                    if (ll == 0) out[(size_t)order[beg + gj] * (size_t)rows + row] = v;
                }
            }
        }
    };
    if (ng == G) run_rows(std::true_type{});
    else run_rows(std::false_type{});
}

template <int LPR, int SLOTS, int G>
inline void launch_gemv_moe_group_iq2xs_arm(const void * W, const void * Aq, const void * Ad,
                                            float * out, const int2 * assign, const int * order,
                                            const int * off, const int2 * gdesc, const int * ngroups,
                                            int rows, int nblk, int nassign, hipStream_t s) {
    const int ngm = (G == 8) ? moe_group_ng_max8 : moe_group_ng_max;
    const int gy = (ngm > 0 && ngm < nassign) ? ngm : nassign;
    const dim3 grid(moe_group_bx_pick(rows, nassign, 3), gy);
    {
        const size_t lds = (size_t)G * SLOTS * LPR * 52;
        k_gemv_moe_group_iq2xs_lds<SLOTS, LPR, G><<<grid, 256, lds, s>>>(
            (const iq2xs_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, order, off,
            gdesc, ngroups, rows, nblk);
    }
}

inline void launch_gemv_moe_group_iq2xs(const void * W, const void * Aq, const void * Ad, float * out,
                                        const int2 * assign, const int * order, const int * off,
                                        const int2 * gdesc, const int * ngroups, int rows, int nblk,
                                        int nassign, hipStream_t s) {
    if (nblk % iq2xs_SUPER) { fprintf(stderr, "moe_group_iq2xs: nblk %d\n", nblk); abort(); }
    const int lpr = iq2xs_lpr_group_for(nblk), slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "moe_group_iq2xs: nblk %d\n", nblk); abort(); }
    auto go = [&](auto lpr_c, auto slots_c) {
        if (moe_group_g_iq2xs == 8)
            launch_gemv_moe_group_iq2xs_arm<decltype(lpr_c)::value, decltype(slots_c)::value, 8>(
                W, Aq, Ad, out, assign, order, off, gdesc, ngroups, rows, nblk, nassign, s);
        else
            launch_gemv_moe_group_iq2xs_arm<decltype(lpr_c)::value, decltype(slots_c)::value, 4>(
                W, Aq, Ad, out, assign, order, off, gdesc, ngroups, rows, nblk, nassign, s);
    };
    if (lpr == WAVE / 4) {
        go(std::integral_constant<int, WAVE / 4>{}, std::integral_constant<int, 1>{});
    } else if (lpr == WAVE / 2) {
        if (slots == 1) go(std::integral_constant<int, WAVE / 2>{}, std::integral_constant<int, 1>{});
        else if (slots == 2) go(std::integral_constant<int, WAVE / 2>{}, std::integral_constant<int, 2>{});
        else go(std::integral_constant<int, WAVE / 2>{}, std::integral_constant<int, 3>{});
    } else {
        if (slots == 1) go(std::integral_constant<int, WAVE>{}, std::integral_constant<int, 1>{});
        else if (slots == 2) go(std::integral_constant<int, WAVE>{}, std::integral_constant<int, 2>{});
        else go(std::integral_constant<int, WAVE>{}, std::integral_constant<int, 3>{});
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  iq2xs group failed: %s (nblk %d)\n", hipGetErrorString(e), nblk);
}

} // namespace gfx906_qwen4
