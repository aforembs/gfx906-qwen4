// NemoChonk-Nano-95B-A7B geometry and layer layout (M1 groundwork).
//
// The values come from the GGUF metadata recorded in NEMOCHONK.md; this header is the
// host-side contract the loader/runner will validate against tensor shapes.  It deliberately
// has no dependency on the qwen4 runner constants (NEMBD=2048, NHC=4, NEXP=256 do not apply).
#pragma once
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace gfx906_qwen4 {
namespace nemochonk {

constexpr int kLayerCount = 40;
constexpr int kHCStreams = 3;
constexpr int kHouseholder = 3;

enum class MixerKind : uint8_t { Gdp, Attention };
enum class FfnKind : uint8_t { None, Dense, Moe };

struct LayerKind {
    MixerKind mixer = MixerKind::Gdp;
    FfnKind ffn = FfnKind::None;
};

struct Config {
    int64_t n_layer = 0, n_embd = 0, n_vocab = 0;
    int64_t n_head = 0, n_head_kv = 1, head_dim = 0;
    int64_t indexer_n_head = 0, indexer_head_dim = 0, indexer_top_k = 0;
    int64_t n_expert = 0, n_expert_used = 0, n_expert_shared = 0;
    int64_t expert_ff = 0, moe_latent = 0;
    float expert_weights_scale = 1.f;
    bool expert_weights_norm = false;
    bool router_bias_on_logits = false;      // metadata router_bias_space == "logit"
    int64_t ssm_groups = 0, ssm_state = 0, ssm_conv = 0, ssm_inner = 0;
    float norm_rms_eps = 1e-5f, norm_eps = 1e-6f;
    float relu_clamp = 16.f;
    std::vector<int64_t> attn_head_kv;       // [n_layer]: 0 = GDP, 1 = attention
    std::vector<int64_t> ffn_len;            // [n_layer]: >0 dense FFN width
    std::vector<int64_t> expert_ff_len;      // [n_layer]: >0 MoE expert width
    std::vector<LayerKind> layers;           // derived by finalize()

    // GGUF metadata fixes relu_clamp=16 and householder count=3 in llama.cpp's reference.
    bool finalize(std::string & err) {
        if (n_layer <= 0 || n_embd <= 0 || n_vocab <= 0) { err = "invalid dims"; return false; }
        if ((int64_t)attn_head_kv.size() != n_layer || (int64_t)ffn_len.size() != n_layer ||
            (int64_t)expert_ff_len.size() != n_layer) { err = "layer array length"; return false; }
        if (n_head_kv != 1 || n_head <= 0 || head_dim <= 0) { err = "attention geometry"; return false; }
        if (ssm_state != 128 || ssm_conv != 4 || ssm_groups <= 0 ||
            ssm_inner != 64 * ssm_groups) { err = "GDP geometry"; return false; }
        if (indexer_top_k <= 0 || indexer_n_head <= 0 || indexer_head_dim <= 0) {
            err = "indexer geometry"; return false;
        }
        if (expert_ff > 0 && (moe_latent <= 0 || n_expert <= 0 ||
                              n_expert_used <= 0 || n_expert_used > n_expert)) {
            err = "MoE geometry"; return false;
        }
        layers.resize((size_t)n_layer);
        int n_gdp = 0, n_attn = 0, n_moe = 0, n_dense = 0, n_none = 0;
        for (int64_t i = 0; i < n_layer; ++i) {
            LayerKind k;
            const int64_t hkv = attn_head_kv[(size_t)i];
            if (hkv == 0) k.mixer = MixerKind::Gdp;
            else if (hkv == n_head_kv) k.mixer = MixerKind::Attention;
            else { err = "invalid per-layer kv heads"; return false; }
            if (expert_ff_len[(size_t)i] > 0) k.ffn = FfnKind::Moe;
            else if (ffn_len[(size_t)i] > 0) k.ffn = FfnKind::Dense;
            else k.ffn = FfnKind::None;
            layers[(size_t)i] = k;
            if (k.mixer == MixerKind::Gdp) ++n_gdp; else ++n_attn;
            if (k.ffn == FfnKind::Moe) ++n_moe;
            else if (k.ffn == FfnKind::Dense) ++n_dense;
            else ++n_none;
        }
        (void)n_gdp; (void)n_attn; (void)n_moe; (void)n_dense; (void)n_none;
        return true;
    }

    int64_t gdp_q_width() const { return ssm_state * ssm_groups; }
    int64_t gdp_k_width() const { return gdp_q_width() * kHouseholder; }
    int64_t gdp_v_per_group() const { return ssm_inner / ssm_groups; }
    int64_t gdp_v_width() const { return ssm_inner * kHouseholder; }
    int64_t gdp_conv_channels() const {
        return ssm_groups * (ssm_state + kHouseholder * (ssm_state + gdp_v_per_group()));
    }
    int64_t gdp_attn_q_width() const { return ssm_state * ssm_groups; }
    int64_t attention_q_width() const { return n_head * head_dim; }
    int64_t indexer_q_width() const { return indexer_n_head * indexer_head_dim; }
    // FP32 recurrent state for one GDP block: groups * state * state.
    int64_t gdp_state_floats() const { return ssm_groups * ssm_state * ssm_state; }
    uint64_t gdp_state_bytes() const { return (uint64_t)gdp_state_floats() * 4u; }
    // MXFP4 routed-expert bytes per MoE block (up + down; up/down are latent x expert_ff).
    uint64_t moe_expert_bytes_per_block() const {
        const uint64_t n = (uint64_t)n_expert * (uint64_t)moe_latent * (uint64_t)expert_ff;
        return n * 2u / 32u * 17u; // 17 bytes per 32 MXFP4 values
    }
    uint64_t moe_expert_bytes_total() const {
        uint64_t b = 0;
        for (const auto & k : layers) if (k.ffn == FfnKind::Moe) b += moe_expert_bytes_per_block();
        return b;
    }
    uint64_t dense_shared_q8_bytes_per_block() const {
        // up_shexp [n_embd, expert_ff] + down_shexp [expert_ff, n_embd] + latent down/up
        const uint64_t shared = 2ull * (uint64_t)n_embd * (uint64_t)expert_ff;
        const uint64_t latent = 2ull * (uint64_t)n_embd * (uint64_t)moe_latent;
        return (shared + latent) / 32u * 34u; // Q8_0
    }
};

inline std::string layer_pattern(const Config & c) {
    std::string s;
    s.reserve(c.layers.size());
    for (size_t i = 0; i < c.layers.size(); ++i) {
        const auto & k = c.layers[i];
        s.push_back(k.mixer == MixerKind::Gdp ? 'G' : 'A');
        s.push_back(k.ffn == FfnKind::Moe ? 'E' : k.ffn == FfnKind::Dense ? 'D' : '-');
    }
    return s;
}

} // namespace nemochonk
} // namespace gfx906_qwen4
