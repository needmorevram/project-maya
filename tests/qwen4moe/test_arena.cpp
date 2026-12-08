// Project Maya - qwen4moe
//
// Tests for the step's scratch arena (q4_dev_forward_arena, src/qwen4moe/q4_dev_forward.cpp): the buffers of
// q4_dev_forward_bufs share one allocation, and buffers that are live at the same time must not share bytes. On the
// tiny models of bench/qwen4moe, for step capacities 1 to 2048, two context sizes, with and without the MTP block's
// buffers and with and without the compact MoE layout:
//   bounds     every buffer lies inside the arena
//   dedicated  the buffers that live across a layer's phases (the residual B_RES, B_CUR, B_BLK, B_INJ, the draft h
//              B_HD, the attention's split-KV partials B_PART and its gate B_GATE: attn_prep writes it, the attention
//              reads it after the projections of group 4; a FITQ or EXL3 model's B_GATE is only hc_mix's split up
//              product, in group 2 beside B_XN and B_LO) share bytes with no other buffer
//   groups     the buffers of one phase (PLE, HC + MTP, gated DeltaNet, attention, MoE) share bytes only where the
//              arena aliases them on purpose (B_PKEYN = B_PKEY, B_PGATED = B_PQ, compact MoE: B_DOWN = B_GU);
//              B_PNORM is not among them (ple_conv writes the conv rows into B_PKEY while it reads normalized rows)
// The buffer indices mirror the enum of q4_dev_forward.cpp; the sizes q4_dev_forward_bufs gives for a few of them
// check that the order is still the same. Usage: test_arena (from the repository root, as ctest runs it); without
// any tiny model it skips (77).

#include "q4_dev_forward.h"
#include "q4_model.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_fail = 0;

#define CHECKF(cond, ...)                                                        \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                                   \
            std::fprintf(stderr, "\n");                                          \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

// q4_dev_forward.cpp's scratch buffers, in q4_fwd::buf order
enum : int {
    B_RES, B_CUR, B_BLK, B_INJ, B_XN, B_LO, B_GATE,
    B_QF, B_Q, B_K, B_V, B_ATT, B_KRAW, B_QI, B_SCORE, B_PART,
    B_QKVZ, B_BA, B_X, B_BETA, B_G, B_O, B_Y,
    B_RL, B_XS, B_GU, B_ACT, B_DOWN, B_SHGU, B_SHACT, B_SH, B_SG,
    B_PKEY, B_PVAL, B_PKEYN, B_PQ, B_PGATE, B_PGATED, B_PNORM,
    B_HIN, B_CAT, B_HD,
    B_N
};

const char * const k_names[] = {
    "B_RES",  "B_CUR",  "B_BLK",  "B_INJ",  "B_XN",   "B_LO",    "B_GATE",  "B_QF",    "B_Q",     "B_K",    "B_V",
    "B_ATT",  "B_KRAW", "B_QI",   "B_SCORE", "B_PART", "B_QKVZ", "B_BA",    "B_X",     "B_BETA",  "B_G",    "B_O",
    "B_Y",    "B_RL",   "B_XS",   "B_GU",   "B_ACT",  "B_DOWN",  "B_SHGU",  "B_SHACT", "B_SH",    "B_SG",   "B_PKEY",
    "B_PVAL", "B_PKEYN", "B_PQ",  "B_PGATE", "B_PGATED", "B_PNORM", "B_HIN", "B_CAT",   "B_HD",
};
static_assert(sizeof(k_names) / sizeof(k_names[0]) == (size_t) B_N, "one name per buffer");

const std::vector<int> k_dedicated = {B_RES, B_CUR, B_BLK, B_INJ, B_HD, B_PART, B_GATE};
const std::vector<std::vector<int>> k_groups = {
    {B_PKEY, B_PKEYN, B_PNORM, B_PQ, B_PGATED, B_PVAL, B_PGATE},             // PLE
    {B_XN, B_LO, B_HIN, B_CAT},                                              // HC + MTP
    {B_QKVZ, B_BA, B_X, B_BETA, B_G, B_O, B_Y},                              // gated DeltaNet
    {B_QF, B_Q, B_K, B_V, B_ATT, B_KRAW, B_QI, B_SCORE},                     // attention, QSA
    {B_RL, B_SHGU, B_SHACT, B_SH, B_SG, B_XS, B_GU, B_ACT, B_DOWN},          // MoE
};

bool aliased(int a, int b, bool compact) {
    const auto is = [&](int x, int y) { return (a == x && b == y) || (a == y && b == x); };
    return is(B_PKEY, B_PKEYN) || is(B_PQ, B_PGATED) || (compact && is(B_DOWN, B_GU));
}

struct range {
    uint64_t lo, hi;  // [lo, hi) in floats
};

bool overlap(const range & a, const range & b) { return a.lo < b.hi && b.lo < a.hi; }

// one layout of the arena, against the rules above
void check_layout(const std::string & name, const q4::model & m, int32_t T, int64_t n_ctx, bool mtp, bool compact) {
    const q4::hparams &         hp  = m.hp();
    const std::vector<uint64_t> sz  = q4_dev_forward_bufs(m, T, n_ctx, mtp);
    const q4_fwd_arena_layout   lay = q4_dev_forward_arena(m, T, n_ctx, mtp, compact);
    char                        what[160];
    std::snprintf(what, sizeof what, "%s T_cap %d n_ctx %lld%s%s", name.c_str(), (int) T, (long long) n_ctx,
                  mtp ? " mtp" : "", compact ? " compact" : "");
    const int fail0 = g_fail;

    // the buffer order (a changed enum in q4_dev_forward.cpp must be mirrored above)
    const uint64_t D = (uint64_t) hp.hc_dim(), Tu = (uint64_t) T;
    CHECKF(sz.size() == (size_t) B_N && lay.offsets.size() == (size_t) B_N, "%s: %zu buffers, %zu offsets, want %d",
           what, sz.size(), lay.offsets.size(), (int) B_N);
    if (sz.size() != (size_t) B_N || lay.offsets.size() != (size_t) B_N) {
        return;
    }
    CHECKF(sz[B_RES] == Tu * D && sz[B_CUR] == Tu * hp.n_embd && sz[B_INJ] == Tu * hp.hc_mult &&
               sz[B_SG] == 2 * Tu && sz[B_HD] == (mtp ? 2 * D : 1) && sz[B_HIN] == (mtp ? Tu * D : 1) &&
               sz[B_CAT] == (mtp ? 2 * Tu * D : 1),
           "%s: q4_dev_forward_bufs' sizes do not match the buffer order this test mirrors", what);

    // the extent of each buffer in the arena (the compact MoE layout keeps B_ACT and B_XS for at most 16 inputs)
    std::vector<range> r((size_t) B_N);
    for (int i = 0; i < B_N; ++i) {
        uint64_t n = sz[(size_t) i];
        if (compact && (i == B_ACT || i == B_XS)) {
            uint32_t nff_max = 0;
            for (uint32_t x : hp.n_ff_exp) {
                nff_max = std::max(nff_max, x);
            }
            const uint64_t k0      = hp.n_expert_used.empty() ? 1 : std::max<uint64_t>(hp.n_expert_used[0], 1);
            const uint64_t s_small = (uint64_t) std::min<int32_t>(T, 16) * k0;
            n                      = std::max<uint64_t>(s_small * (i == B_ACT ? nff_max : hp.n_embd), 1);
        }
        r[(size_t) i] = range{lay.offsets[(size_t) i], lay.offsets[(size_t) i] + n};
    }

    for (int i = 0; i < B_N; ++i) {
        CHECKF(r[(size_t) i].hi <= lay.total_floats, "%s: %s ends at %llu, past the arena's %llu floats", what,
               k_names[i], (unsigned long long) r[(size_t) i].hi, (unsigned long long) lay.total_floats);
    }
    // (a FITQ or EXL3 model never runs attn_gguf: its B_GATE, hc_mix's split up product, belongs to group 2 and must
    // only keep clear of B_XN and B_LO there)
    const bool trellis = m.file().is_fitq() || m.file().is_exl3();
    for (int a : k_dedicated) {
        for (int b = 0; b < B_N; ++b) {
            if (b == a || (trellis && a == B_GATE && b != B_XN && b != B_LO)) {
                continue;
            }
            CHECKF(!overlap(r[(size_t) a], r[(size_t) b]), "%s: %s [%llu, %llu) shares floats with %s [%llu, %llu)",
                   what, k_names[a], (unsigned long long) r[(size_t) a].lo, (unsigned long long) r[(size_t) a].hi,
                   k_names[b], (unsigned long long) r[(size_t) b].lo, (unsigned long long) r[(size_t) b].hi);
        }
    }
    for (const std::vector<int> & g : k_groups) {
        for (size_t i = 0; i < g.size(); ++i) {
            for (size_t j = i + 1; j < g.size(); ++j) {
                const int a = g[i], b = g[j];
                if (aliased(a, b, compact)) {
                    CHECKF(r[(size_t) a].lo == r[(size_t) b].lo, "%s: %s and %s are no longer one buffer", what,
                           k_names[a], k_names[b]);
                    continue;
                }
                CHECKF(!overlap(r[(size_t) a], r[(size_t) b]),
                       "%s: %s [%llu, %llu) shares floats with %s [%llu, %llu)", what, k_names[a],
                       (unsigned long long) r[(size_t) a].lo, (unsigned long long) r[(size_t) a].hi, k_names[b],
                       (unsigned long long) r[(size_t) b].lo, (unsigned long long) r[(size_t) b].hi);
            }
        }
    }
    if (g_fail > fail0) {
        std::fprintf(stderr, "  (in %s)\n", what);
    }
}

}  // namespace

int main() {
    // every buffer index is in one set: dedicated or one group
    {
        std::vector<int> seen((size_t) B_N, 0);
        for (int i : k_dedicated) {
            ++seen[(size_t) i];
        }
        for (const std::vector<int> & g : k_groups) {
            for (int i : g) {
                ++seen[(size_t) i];
            }
        }
        for (int i = 0; i < B_N; ++i) {
            CHECKF(seen[(size_t) i] == 1, "%s is in %d sets of this test", k_names[i], seen[(size_t) i]);
        }
    }
    int n_models = 0, n_layouts = 0;
    for (const char * name : {"q4tiny-full", "q4tiny-sparse", "q4tiny-split", "q4tiny-wide", "q4tiny-conv", "q4tiny-fp8"}) {
        const std::string path = std::string("bench/qwen4moe/") + name + ".gguf";
        if (!std::filesystem::exists(path)) {
            std::printf("%s: skipped (no %s)\n", name, path.c_str());
            continue;
        }
        std::unique_ptr<q4::model> m;
        try {
            m = q4::model::load(path);
        } catch (const std::exception & e) {
            CHECKF(false, "%s: %s", name, e.what());
            continue;
        }
        ++n_models;
        for (int32_t T : {1, 8, 16, 32, 64, 512, 2048}) {
            for (int64_t n_ctx : {int64_t{512}, int64_t{131072}}) {
                for (bool mtp : {false, true}) {
                    if (mtp && !m->has_mtp()) {
                        continue;
                    }
                    for (bool compact : {false, true}) {
                        check_layout(name, *m, T, n_ctx, mtp, compact);
                        ++n_layouts;
                    }
                }
            }
        }
    }
    if (n_models == 0) {
        std::printf("test_arena: skipped (no tiny model in bench/qwen4moe; tools/qwen4/make_tiny_gguf.py writes them)\n");
        return 77;
    }
    if (g_fail) {
        std::fprintf(stderr, "test_arena: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_arena: all checks passed (%d models, %d layouts)\n", n_models, n_layouts);
    return 0;
}
