#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "mlx/mlx.h"

namespace mx = mlx::core;

namespace {

constexpr int kHidden = 768;
constexpr int kHeads = 12;
constexpr int kHeadDim = 64;
constexpr int kMaxLen = 128;
constexpr int kNumBeams = 4;
constexpr int kTopCand = 24;
constexpr int kBosId = 2;
constexpr int kEosId = 3;
constexpr float kLengthPenalty = 2.0f;
constexpr int kNoRepeatNgram = 3;
constexpr int kMaxBatch = 16;
constexpr size_t kMlxCacheLimitBytes = 128ULL * 1024 * 1024; // 128 MB

struct LinearW {
    mx::array w_t;
    mx::array b;
};

struct LnW {
    mx::array w32;
    mx::array b32;
};

struct VitBlockW {
    LnW ln_before;
    LinearW q_proj;
    LinearW k_proj;
    LinearW v_proj;
    LinearW out_proj;
    LnW ln_after;
    LinearW fc1;
    LinearW fc2;
};

struct BertLayerW {
    LinearW sa_q;
    LinearW sa_k;
    LinearW sa_v;
    LinearW sa_out;
    LnW sa_ln;
    LinearW ca_q;
    LinearW ca_k;
    LinearW ca_v;
    LinearW ca_out;
    LnW ca_ln;
    LinearW fc1;
    LinearW fc2;
    LnW out_ln;
};

inline mx::array fp32_ln(const mx::array& x, const LnW& ln, float eps = 1e-12f) {
    mx::array y = mx::fast::layer_norm(mx::astype(x, mx::float32), ln.w32, ln.b32, eps);
    return mx::astype(y, x.dtype());
}

inline mx::array apply_linear(const mx::array& x, const LinearW& lin) {
    return mx::matmul(x, lin.w_t) + lin.b;
}

inline mx::array gelu_approx_exact(const mx::array& x) {
    auto dt = x.dtype();
    return mx::array(0.5f, dt) * x *
           (mx::array(1.0f, dt) + mx::erf(x * mx::array(0.7071067811865475f, dt)));
}

std::unordered_set<int32_t> banned_ngram_tokens(const std::vector<int32_t>& seq, int ngram_size) {
    std::unordered_set<int32_t> banned;
    if (ngram_size < 2 || static_cast<int>(seq.size()) < ngram_size) {
        return banned;
    }
    const int prefix_len = ngram_size - 1;
    const int n = static_cast<int>(seq.size());
    const int limit = n - ngram_size + 1;
    for (int i = 0; i < limit; ++i) {
        bool match = true;
        for (int j = 0; j < prefix_len; ++j) {
            if (seq[i + j] != seq[n - prefix_len + j]) {
                match = false;
                break;
            }
        }
        if (match) {
            banned.insert(seq[i + prefix_len]);
        }
    }
    return banned;
}

struct MlxOcrEngine {
    mx::array patch_w_nhwc;
    mx::array patch_b;
    mx::array cls_token;
    mx::array vit_pos_emb;
    std::vector<VitBlockW> vit_layers;
    LnW enc_ln;

    mx::array word_emb;
    mx::array word_emb_t;
    mx::array dec_pos_emb;
    mx::array token_type_emb0;
    LnW dec_emb_ln;
    std::vector<BertLayerW> dec_layers;
    LinearW head_dense;
    LnW head_ln;
    mx::array head_bias;
    mx::array mask_table;

    std::function<std::vector<mx::array>(const std::vector<mx::array>&)> compiled_encode;
    std::function<std::vector<mx::array>(const std::vector<mx::array>&)> compiled_dec_step;

    MlxOcrEngine(const MlxOcrEngine&) = delete;
    MlxOcrEngine& operator=(const MlxOcrEngine&) = delete;
    MlxOcrEngine(MlxOcrEngine&&) = delete;
    MlxOcrEngine& operator=(MlxOcrEngine&&) = delete;

    static LinearW load_linear(
        const std::unordered_map<std::string, mx::array>& raw,
        const std::string& prefix) {
        mx::array w = mx::astype(mx::transpose(raw.at(prefix + ".weight")), mx::float16);
        mx::array b = mx::astype(raw.at(prefix + ".bias"), mx::float16);
        return {std::move(w), std::move(b)};
    }

    static LnW load_ln(
        const std::unordered_map<std::string, mx::array>& raw,
        const std::string& prefix) {
        mx::array w = mx::astype(raw.at(prefix + ".weight"), mx::float32);
        mx::array b = mx::astype(raw.at(prefix + ".bias"), mx::float32);
        return {std::move(w), std::move(b)};
    }

    static std::unique_ptr<MlxOcrEngine> create(const std::string& model_dir) {
        mx::set_cache_limit(kMlxCacheLimitBytes);
        auto [raw, _meta] = mx::load_safetensors(model_dir + "/model.safetensors");

        mx::array patch_w = mx::astype(
            mx::transpose(
                raw.at("encoder.embeddings.patch_embeddings.projection.weight"),
                {0, 2, 3, 1}),
            mx::float16);
        mx::array patch_b = mx::astype(
            raw.at("encoder.embeddings.patch_embeddings.projection.bias"), mx::float16);
        mx::array cls_tok = mx::astype(raw.at("encoder.embeddings.cls_token"), mx::float16);
        mx::array vit_pos = mx::astype(raw.at("encoder.embeddings.position_embeddings"), mx::float16);

        std::vector<VitBlockW> vit_layers;
        vit_layers.reserve(12);
        for (int i = 0; i < 12; ++i) {
            std::string p = "encoder.encoder.layer." + std::to_string(i);
            vit_layers.push_back(VitBlockW{
                load_ln(raw, p + ".layernorm_before"),
                load_linear(raw, p + ".attention.attention.query"),
                load_linear(raw, p + ".attention.attention.key"),
                load_linear(raw, p + ".attention.attention.value"),
                load_linear(raw, p + ".attention.output.dense"),
                load_ln(raw, p + ".layernorm_after"),
                load_linear(raw, p + ".intermediate.dense"),
                load_linear(raw, p + ".output.dense"),
            });
        }
        LnW enc_ln = load_ln(raw, "encoder.layernorm");

        mx::array word_emb = mx::astype(
            raw.at("decoder.bert.embeddings.word_embeddings.weight"), mx::float16);
        mx::array word_emb_t = mx::transpose(word_emb);
        mx::array dec_pos = mx::astype(
            raw.at("decoder.bert.embeddings.position_embeddings.weight"), mx::float16);
        mx::array tt_full = mx::astype(
            raw.at("decoder.bert.embeddings.token_type_embeddings.weight"), mx::float16);
        mx::array tt0 = mx::reshape(mx::slice(tt_full, {0, 0}, {1, kHidden}), {1, 1, kHidden});
        LnW dec_emb_ln = load_ln(raw, "decoder.bert.embeddings.LayerNorm");

        std::vector<BertLayerW> dec_layers;
        dec_layers.reserve(2);
        for (int i = 0; i < 2; ++i) {
            std::string p = "decoder.bert.encoder.layer." + std::to_string(i);
            dec_layers.push_back(BertLayerW{
                load_linear(raw, p + ".attention.self.query"),
                load_linear(raw, p + ".attention.self.key"),
                load_linear(raw, p + ".attention.self.value"),
                load_linear(raw, p + ".attention.output.dense"),
                load_ln(raw, p + ".attention.output.LayerNorm"),
                load_linear(raw, p + ".crossattention.self.query"),
                load_linear(raw, p + ".crossattention.self.key"),
                load_linear(raw, p + ".crossattention.self.value"),
                load_linear(raw, p + ".crossattention.output.dense"),
                load_ln(raw, p + ".crossattention.output.LayerNorm"),
                load_linear(raw, p + ".intermediate.dense"),
                load_linear(raw, p + ".output.dense"),
                load_ln(raw, p + ".output.LayerNorm"),
            });
        }

        LinearW head_dense = load_linear(raw, "decoder.cls.predictions.transform.dense");
        LnW head_ln = load_ln(raw, "decoder.cls.predictions.transform.LayerNorm");
        mx::array head_bias = mx::astype(raw.at("decoder.cls.predictions.bias"), mx::float16);

        // Precompute static causal mask table [kMaxLen, kMaxLen] in float16
        std::vector<float> mask_host(kMaxLen * kMaxLen, 0.0f);
        for (int r = 0; r < kMaxLen; ++r) {
            for (int c = r + 1; c < kMaxLen; ++c) {
                mask_host[r * kMaxLen + c] = -1e4f;
            }
        }
        mx::array mask_table = mx::astype(
            mx::array(mask_host.data(), {kMaxLen, kMaxLen}, mx::float32), mx::float16);

        // Evaluate all loaded weights before compiling graphs
        std::vector<mx::array> to_eval = {
            patch_w, patch_b, cls_tok, vit_pos, enc_ln.w32, enc_ln.b32,
            word_emb, word_emb_t, dec_pos, tt0, dec_emb_ln.w32, dec_emb_ln.b32,
            head_dense.w_t, head_dense.b, head_ln.w32, head_ln.b32, head_bias, mask_table};
        for (auto& b : vit_layers) {
            to_eval.insert(to_eval.end(), {
                b.ln_before.w32, b.ln_before.b32, b.q_proj.w_t, b.q_proj.b,
                b.k_proj.w_t, b.k_proj.b, b.v_proj.w_t, b.v_proj.b,
                b.out_proj.w_t, b.out_proj.b, b.ln_after.w32, b.ln_after.b32,
                b.fc1.w_t, b.fc1.b, b.fc2.w_t, b.fc2.b});
        }
        for (auto& b : dec_layers) {
            to_eval.insert(to_eval.end(), {
                b.sa_q.w_t, b.sa_q.b, b.sa_k.w_t, b.sa_k.b, b.sa_v.w_t, b.sa_v.b,
                b.sa_out.w_t, b.sa_out.b, b.sa_ln.w32, b.sa_ln.b32,
                b.ca_q.w_t, b.ca_q.b, b.ca_k.w_t, b.ca_k.b, b.ca_v.w_t, b.ca_v.b,
                b.ca_out.w_t, b.ca_out.b, b.ca_ln.w32, b.ca_ln.b32,
                b.fc1.w_t, b.fc1.b, b.fc2.w_t, b.fc2.b, b.out_ln.w32, b.out_ln.b32});
        }
        mx::eval(std::move(to_eval));
        raw.clear();

        auto eng = std::unique_ptr<MlxOcrEngine>(new MlxOcrEngine{
            std::move(patch_w), std::move(patch_b), std::move(cls_tok), std::move(vit_pos),
            std::move(vit_layers), std::move(enc_ln),
            std::move(word_emb), std::move(word_emb_t), std::move(dec_pos), std::move(tt0),
            std::move(dec_emb_ln), std::move(dec_layers),
            std::move(head_dense), std::move(head_ln), std::move(head_bias), std::move(mask_table),
            {}, {}
        });
        eng->init_compiled();
        eng->warmup();
        mx::synchronize();
        mx::clear_cache();
        return eng;
    }

    void init_compiled() {
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

        compiled_encode = mx::compile([this, attn_scale](const std::vector<mx::array>& in) -> std::vector<mx::array> {
            const mx::array& pv = in[0]; // (B, 224, 224, 3) float16
            const int b = pv.shape(0);

            mx::array patches = mx::conv2d(pv, patch_w_nhwc, {16, 16}, {0, 0}, {1, 1}, 1) + patch_b;
            patches = mx::reshape(patches, {b, 196, kHidden});
            mx::array cls = mx::broadcast_to(cls_token, {b, 1, kHidden});
            mx::array x = mx::concatenate({cls, patches}, 1) + vit_pos_emb;

            for (const auto& blk : vit_layers) {
                mx::array h = fp32_ln(x, blk.ln_before);
                mx::array q = mx::transpose(mx::reshape(apply_linear(h, blk.q_proj), {b, 197, kHeads, kHeadDim}), {0, 2, 1, 3});
                mx::array k = mx::transpose(mx::reshape(apply_linear(h, blk.k_proj), {b, 197, kHeads, kHeadDim}), {0, 2, 1, 3});
                mx::array v = mx::transpose(mx::reshape(apply_linear(h, blk.v_proj), {b, 197, kHeads, kHeadDim}), {0, 2, 1, 3});
                mx::array attn = mx::fast::scaled_dot_product_attention(q, k, v, attn_scale);
                attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {b, 197, kHidden});
                x = x + apply_linear(attn, blk.out_proj);
                mx::array h2 = fp32_ln(x, blk.ln_after);
                x = x + apply_linear(gelu_approx_exact(apply_linear(h2, blk.fc1)), blk.fc2);
            }
            mx::array enc_h = fp32_ln(x, enc_ln);

            std::vector<mx::array> out;
            out.reserve(4);
            for (const auto& dblk : dec_layers) {
                mx::array ck = mx::transpose(mx::reshape(apply_linear(enc_h, dblk.ca_k), {b, 197, kHeads, kHeadDim}), {0, 2, 1, 3});
                mx::array cv = mx::transpose(mx::reshape(apply_linear(enc_h, dblk.ca_v), {b, 197, kHeads, kHeadDim}), {0, 2, 1, 3});
                out.push_back(std::move(ck));
                out.push_back(std::move(cv));
            }
            return out;
        });

        // Eager dispatch for dec_step avoids per-compaction-shape mx::compile JIT stalls
        compiled_dec_step = [this, attn_scale](const std::vector<mx::array>& in) -> std::vector<mx::array> {
            // in: {tok(B,1), pos_1d(1), sk0, sv0, sk1, sv1, mask(1,1,1,kMaxLen), ck0, cv0, ck1, cv1}
            const mx::array& tok = in[0];
            const mx::array& pos_1d = in[1];
            const mx::array& mask = in[6];
            const int b = tok.shape(0);

            mx::array pe = mx::reshape(mx::take(dec_pos_emb, pos_1d, 0), {1, 1, kHidden});
            mx::array x = mx::take(word_emb, tok, 0) + pe + token_type_emb0;
            x = fp32_ln(x, dec_emb_ln);

            std::vector<mx::array> next_sc;
            next_sc.reserve(4);
            for (int l = 0; l < 2; ++l) {
                const auto& dblk = dec_layers[l];
                const mx::array& sk_buf = in[2 + l * 2];
                const mx::array& sv_buf = in[3 + l * 2];
                const mx::array& ck = in[7 + l * 2];
                const mx::array& cv = in[8 + l * 2];

                mx::array q = mx::transpose(mx::reshape(apply_linear(x, dblk.sa_q), {b, 1, kHeads, kHeadDim}), {0, 2, 1, 3});
                mx::array k_new = mx::transpose(mx::reshape(apply_linear(x, dblk.sa_k), {b, 1, kHeads, kHeadDim}), {0, 2, 1, 3});
                mx::array v_new = mx::transpose(mx::reshape(apply_linear(x, dblk.sa_v), {b, 1, kHeads, kHeadDim}), {0, 2, 1, 3});

                mx::array sk_next = mx::slice_update(sk_buf, k_new, pos_1d, {2});
                mx::array sv_next = mx::slice_update(sv_buf, v_new, pos_1d, {2});

                mx::array sa = mx::fast::scaled_dot_product_attention(
                    q, sk_next, sv_next, attn_scale, -1, "", std::optional<mx::array>(mask));
                sa = mx::reshape(mx::transpose(sa, {0, 2, 1, 3}), {b, 1, kHidden});
                x = fp32_ln(x + apply_linear(sa, dblk.sa_out), dblk.sa_ln);

                mx::array cq = mx::transpose(mx::reshape(apply_linear(x, dblk.ca_q), {b, 1, kHeads, kHeadDim}), {0, 2, 1, 3});
                mx::array ca = mx::fast::scaled_dot_product_attention(cq, ck, cv, attn_scale);
                ca = mx::reshape(mx::transpose(ca, {0, 2, 1, 3}), {b, 1, kHidden});
                x = fp32_ln(x + apply_linear(ca, dblk.ca_out), dblk.ca_ln);

                mx::array ff = apply_linear(gelu_approx_exact(apply_linear(x, dblk.fc1)), dblk.fc2);
                x = fp32_ln(x + ff, dblk.out_ln);

                next_sc.push_back(std::move(sk_next));
                next_sc.push_back(std::move(sv_next));
            }

            mx::array x0 = mx::reshape(x, {b, kHidden});
            mx::array h = fp32_ln(gelu_approx_exact(apply_linear(x0, head_dense)), head_ln);
            mx::array logits = mx::matmul(h, word_emb_t) + head_bias;
            mx::array logits_f32 = mx::astype(logits, mx::float32);
            mx::array log_probs = logits_f32 - mx::logsumexp(logits_f32, -1, true);

            mx::array neg_lp = -log_probs;
            mx::array part = mx::argpartition(neg_lp, kTopCand - 1, -1);
            mx::array cand_ids = mx::contiguous(mx::slice(part, {0, 0}, {b, kTopCand}));
            mx::array cand_lps = mx::contiguous(mx::take_along_axis(log_probs, cand_ids, -1));

            return {
                std::move(cand_ids),
                std::move(cand_lps),
                std::move(next_sc[0]),
                std::move(next_sc[1]),
                std::move(next_sc[2]),
                std::move(next_sc[3]),
            };
        };
    }

    void warmup() {
        mx::array dummy = mx::zeros({1, 224, 224, 3}, mx::float16);
        auto ckv = compiled_encode({dummy});
        mx::array sk0 = mx::zeros({1, kHeads, kMaxLen, kHeadDim}, mx::float16);
        mx::array sv0 = mx::zeros({1, kHeads, kMaxLen, kHeadDim}, mx::float16);
        mx::array sk1 = mx::zeros({1, kHeads, kMaxLen, kHeadDim}, mx::float16);
        mx::array sv1 = mx::zeros({1, kHeads, kMaxLen, kHeadDim}, mx::float16);
        mx::array tok = mx::array({kBosId}, {1, 1}, mx::int32);
        mx::array pos = mx::array({0}, {1}, mx::int32);
        mx::array mask = mx::reshape(mx::take(mask_table, pos, 0), {1, 1, 1, kMaxLen});
        auto out = compiled_dec_step({tok, pos, sk0, sv0, sk1, sv1, mask, ckv[0], ckv[1], ckv[2], ckv[3]});
        mx::eval({out[0], out[1]});
    }

    int infer_subbatch(
        const float* nhwc_data,
        int n,
        int32_t* out_ids,
        int32_t* out_lens,
        int max_out_len) {
        if (n <= 0) {
            return 0;
        }
        std::vector<mx::array> ckv;
        {
            mx::array pv = mx::astype(
                mx::array(nhwc_data, {n, 224, 224, 3}, mx::float32), mx::float16);
            ckv = compiled_encode({pv});
            mx::eval(ckv);
        }

        mx::array sk0 = mx::zeros({n, kHeads, kMaxLen, kHeadDim}, mx::float16);
        mx::array sv0 = mx::zeros({n, kHeads, kMaxLen, kHeadDim}, mx::float16);
        mx::array sk1 = mx::zeros({n, kHeads, kMaxLen, kHeadDim}, mx::float16);
        mx::array sv1 = mx::zeros({n, kHeads, kMaxLen, kHeadDim}, mx::float16);

        std::vector<int32_t> bos_vec(n, kBosId);
        mx::array bos_toks = mx::array(bos_vec.data(), {n, 1}, mx::int32);
        mx::array pos0 = mx::array({0}, {1}, mx::int32);
        mx::array mask0 = mx::reshape(mx::take(mask_table, pos0, 0), {1, 1, 1, kMaxLen});

        auto out0 = compiled_dec_step({bos_toks, pos0, sk0, sv0, sk1, sv1, mask0, ckv[0], ckv[1], ckv[2], ckv[3]});
        mx::eval({out0[0], out0[1]});
        const int32_t* cids0 = out0[0].data<int32_t>();
        const float* clps0 = out0[1].data<float>();

        struct Hyp {
            float score;
            std::vector<int32_t> seq;
        };
        std::vector<std::vector<Hyp>> finished_hyps(n);
        std::vector<int> active_orig_idx;
        std::vector<std::vector<float>> active_scores;
        std::vector<std::vector<std::vector<int32_t>>> active_seqs;
        std::vector<int32_t> gather_src;
        std::vector<int32_t> next_toks;

        active_orig_idx.reserve(n);
        gather_src.reserve(n * kNumBeams);
        next_toks.reserve(n * kNumBeams);

        for (int i = 0; i < n; ++i) {
            std::vector<std::pair<float, int32_t>> cand0;
            cand0.reserve(kTopCand);
            for (int j = 0; j < kTopCand; ++j) {
                cand0.emplace_back(clps0[i * kTopCand + j], cids0[i * kTopCand + j]);
            }
            std::sort(cand0.begin(), cand0.end(), [](const auto& a, const auto& b) {
                return a.first > b.first;
            });

            std::vector<std::vector<int32_t>> item_seqs;
            std::vector<float> item_scores;
            for (const auto& [sc, tok] : cand0) {
                if (tok == kEosId) {
                    finished_hyps[i].push_back({sc, {}});
                    continue;
                }
                item_seqs.push_back({kBosId, tok});
                item_scores.push_back(sc);
                if (static_cast<int>(item_seqs.size()) == kNumBeams) {
                    break;
                }
            }
            active_orig_idx.push_back(i);
            for (int b = 0; b < kNumBeams; ++b) {
                gather_src.push_back(i);
                next_toks.push_back(item_seqs[b].back());
            }
            active_scores.push_back(std::move(item_scores));
            active_seqs.push_back(std::move(item_seqs));
        }

        mx::array g0 = mx::array(gather_src.data(), {static_cast<int>(gather_src.size())}, mx::int32);
        sk0 = mx::take(out0[2], g0, 0);
        sv0 = mx::take(out0[3], g0, 0);
        sk1 = mx::take(out0[4], g0, 0);
        sv1 = mx::take(out0[5], g0, 0);
        std::vector<mx::array> cur_ckv = {
            mx::take(ckv[0], g0, 0),
            mx::take(ckv[1], g0, 0),
            mx::take(ckv[2], g0, 0),
            mx::take(ckv[3], g0, 0),
        };
        mx::array cur_tokens = mx::array(next_toks.data(), {static_cast<int>(next_toks.size()), 1}, mx::int32);
        out0.clear();
        ckv.clear();

        for (int step = 1; step < kMaxLen; ++step) {
            if (active_orig_idx.empty()) {
                break;
            }
            mx::array pos = mx::array({step}, {1}, mx::int32);
            mx::array mask = mx::reshape(mx::take(mask_table, pos, 0), {1, 1, 1, kMaxLen});
            auto out = compiled_dec_step({
                cur_tokens, pos, sk0, sv0, sk1, sv1, mask,
                cur_ckv[0], cur_ckv[1], cur_ckv[2], cur_ckv[3]});
            mx::eval({out[0], out[1]});

            const int32_t* cids = out[0].data<int32_t>();
            const float* clps = out[1].data<float>();
            const int active_n = static_cast<int>(active_orig_idx.size());

            std::vector<int> next_active_orig;
            std::vector<std::vector<float>> next_active_scores;
            std::vector<std::vector<std::vector<int32_t>>> next_active_seqs;
            std::vector<int32_t> gather_rows;
            std::vector<int32_t> next_tok_ids;

            for (int il = 0; il < active_n; ++il) {
                const int orig_i = active_orig_idx[il];
                const int base_row = il * kNumBeams;

                struct Cand {
                    float score;
                    int beam_idx;
                    int32_t tok;
                };
                std::vector<Cand> cands;
                cands.reserve(kNumBeams * kTopCand);

                for (int b = 0; b < kNumBeams; ++b) {
                    const int row = base_row + b;
                    const auto& prev_seq = active_seqs[il][b];
                    const float base_sc = active_scores[il][b];
                    auto banned = banned_ngram_tokens(prev_seq, kNoRepeatNgram);
                    for (int j = 0; j < kTopCand; ++j) {
                        const int32_t tok = cids[row * kTopCand + j];
                        if (banned.count(tok)) {
                            continue;
                        }
                        cands.push_back({base_sc + clps[row * kTopCand + j], b, tok});
                    }
                }

                std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
                    return a.score > b.score;
                });

                std::vector<std::vector<int32_t>> new_item_seqs;
                std::vector<float> new_item_scores;
                std::vector<int32_t> new_item_rows;
                std::vector<int32_t> new_item_toks;

                const int check_limit = std::min(static_cast<int>(cands.size()), 2 * kNumBeams);
                for (int rp = 0; rp < check_limit; ++rp) {
                    const auto& c = cands[rp];
                    const auto& prev_seq = active_seqs[il][c.beam_idx];
                    if (c.tok == kEosId) {
                        if (rp < kNumBeams) {
                            const float eff_len = static_cast<float>(prev_seq.size());
                            const float norm_sc = c.score / std::pow(eff_len, kLengthPenalty);
                            std::vector<int32_t> body(prev_seq.begin() + 1, prev_seq.end());
                            finished_hyps[orig_i].push_back({norm_sc, std::move(body)});
                        }
                        continue;
                    }
                    auto nseq = prev_seq;
                    nseq.push_back(c.tok);
                    new_item_seqs.push_back(std::move(nseq));
                    new_item_scores.push_back(c.score);
                    new_item_rows.push_back(base_row + c.beam_idx);
                    new_item_toks.push_back(c.tok);
                    if (static_cast<int>(new_item_seqs.size()) == kNumBeams) {
                        break;
                    }
                }

                const bool item_done =
                    static_cast<int>(finished_hyps[orig_i].size()) >= kNumBeams ||
                    new_item_seqs.empty();
                if (!item_done) {
                    next_active_orig.push_back(orig_i);
                    next_active_scores.push_back(std::move(new_item_scores));
                    next_active_seqs.push_back(std::move(new_item_seqs));
                    gather_rows.insert(gather_rows.end(), new_item_rows.begin(), new_item_rows.end());
                    next_tok_ids.insert(next_tok_ids.end(), new_item_toks.begin(), new_item_toks.end());
                }
            }

            active_orig_idx = std::move(next_active_orig);
            active_scores = std::move(next_active_scores);
            active_seqs = std::move(next_active_seqs);
            if (active_orig_idx.empty()) {
                break;
            }

            mx::array g = mx::array(gather_rows.data(), {static_cast<int>(gather_rows.size())}, mx::int32);
            sk0 = mx::take(out[2], g, 0);
            sv0 = mx::take(out[3], g, 0);
            sk1 = mx::take(out[4], g, 0);
            sv1 = mx::take(out[5], g, 0);
            if (static_cast<int>(active_orig_idx.size()) < active_n) {
                cur_ckv = {
                    mx::take(cur_ckv[0], g, 0),
                    mx::take(cur_ckv[1], g, 0),
                    mx::take(cur_ckv[2], g, 0),
                    mx::take(cur_ckv[3], g, 0),
                };
            }
            cur_tokens = mx::array(next_tok_ids.data(), {static_cast<int>(next_tok_ids.size()), 1}, mx::int32);
        }

        for (size_t il = 0; il < active_orig_idx.size(); ++il) {
            const int orig_i = active_orig_idx[il];
            if (!finished_hyps[orig_i].empty()) {
                continue;
            }
            for (size_t b = 0; b < active_seqs[il].size(); ++b) {
                const auto& seq = active_seqs[il][b];
                const float norm_sc =
                    active_scores[il][b] / std::pow(static_cast<float>(seq.size()), kLengthPenalty);
                std::vector<int32_t> body(seq.begin() + 1, seq.end());
                finished_hyps[orig_i].push_back({norm_sc, std::move(body)});
            }
        }

        for (int i = 0; i < n; ++i) {
            const auto& hyps = finished_hyps[i];
            if (hyps.empty()) {
                out_lens[i] = 0;
                continue;
            }
            auto best = std::max_element(hyps.begin(), hyps.end(), [](const Hyp& a, const Hyp& b) {
                return a.score < b.score;
            });
            const int copy_len = std::min(static_cast<int>(best->seq.size()), max_out_len);
            out_lens[i] = copy_len;
            for (int j = 0; j < copy_len; ++j) {
                out_ids[i * max_out_len + j] = best->seq[j];
            }
        }
        return 0;
    }

    int infer_batch(
        const float* nhwc_data,
        int n,
        int32_t* out_ids,
        int32_t* out_lens,
        int max_out_len) {
        if (n <= 0) {
            return 0;
        }
        constexpr size_t kCropFloats = 224ULL * 224ULL * 3ULL;
        for (int start = 0; start < n; start += kMaxBatch) {
            const int chunk = std::min(kMaxBatch, n - start);
            const int rc = infer_subbatch(
                nhwc_data + static_cast<size_t>(start) * kCropFloats,
                chunk,
                out_ids + static_cast<size_t>(start) * static_cast<size_t>(max_out_len),
                out_lens + start,
                max_out_len);
            mx::synchronize();
            mx::clear_cache();
            if (rc != 0) {
                return rc;
            }
        }
        return 0;
    }
};

} // namespace

extern "C" {

void* mlx_ocr_create(const char* model_dir) {
    if (!model_dir) {
        return nullptr;
    }
    try {
        auto eng = MlxOcrEngine::create(std::string(model_dir));
        return static_cast<void*>(eng.release());
    } catch (...) {
        return nullptr;
    }
}

int mlx_ocr_infer_batch(
    void* handle,
    const float* nhwc_data,
    int batch_size,
    int32_t* out_ids,
    int32_t* out_lens,
    int max_out_len) {
    if (!handle || !nhwc_data || !out_ids || !out_lens || batch_size <= 0) {
        return -1;
    }
    try {
        auto* eng = static_cast<MlxOcrEngine*>(handle);
        return eng->infer_batch(nhwc_data, batch_size, out_ids, out_lens, max_out_len);
    } catch (...) {
        return -2;
    }
}

void mlx_ocr_destroy(void* handle) {
    if (handle) {
        delete static_cast<MlxOcrEngine*>(handle);
    }
}

} // extern "C"
