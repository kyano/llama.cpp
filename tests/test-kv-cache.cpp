#include "llama-kv-cache.h"
#include "llama-model.h"
#include "ggml-backend.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

struct test_ubatch {
    std::vector<llama_token>    tokens;
    std::vector<llama_pos>      pos;
    std::vector<int32_t>        n_seq_id;
    std::vector<llama_seq_id>   seq_storage;
    std::vector<llama_seq_id *> seq_ptrs;
    std::vector<llama_seq_id>   seq_id_unq;
    llama_ubatch                ub = {};

    explicit test_ubatch(const std::vector<std::pair<llama_seq_id, llama_pos>> & items) {
        const uint32_t n = (uint32_t) items.size();
        tokens.assign(n, 1);
        pos.resize(n);
        n_seq_id.assign(n, 1);
        seq_storage.resize(n);
        seq_ptrs.resize(n);

        for (uint32_t i = 0; i < n; ++i) {
            seq_storage[i] = items[i].first;
            pos[i]         = items[i].second;
            seq_ptrs[i]    = &seq_storage[i];
            if (std::find(seq_id_unq.begin(), seq_id_unq.end(), items[i].first) == seq_id_unq.end()) {
                seq_id_unq.push_back(items[i].first);
            }
        }

        ub.n_tokens     = n;
        ub.n_seq_tokens = n;
        ub.n_seqs       = (uint32_t) seq_id_unq.size();
        ub.n_seqs_unq   = (uint32_t) seq_id_unq.size();
        ub.n_pos        = 1;
        ub.token        = tokens.data();
        ub.pos          = pos.data();
        ub.n_seq_id     = n_seq_id.data();
        ub.seq_id       = seq_ptrs.data();
        ub.seq_id_unq   = seq_id_unq.data();
    }

    test_ubatch(const test_ubatch &) = delete;
    test_ubatch & operator=(const test_ubatch &) = delete;
};

static llama_kv_cache::slot_info kv_add_range(
        llama_kv_cache & kv, llama_seq_id seq_id, llama_pos p0, uint32_t n, bool cont = false) {
    std::vector<std::pair<llama_seq_id, llama_pos>> items;
    items.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        items.emplace_back(seq_id, p0 + (llama_pos) i);
    }
    test_ubatch tu(items);
    const auto sinfo = kv.find_slot(tu.ub, cont);
    GGML_ASSERT(!sinfo.empty());
    kv.apply_ubatch(sinfo, tu.ub);
    return sinfo;
}

static void verify_find_empty(const llama_kv_cells & cells) {
    const uint32_t n = cells.size();
    uint32_t ref_used = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (!cells.is_empty(i)) {
            ++ref_used;
        }
    }
    GGML_ASSERT(cells.get_used() == ref_used);

    for (uint32_t start = 0; start <= n + 2; ++start) {
        uint32_t expected = n;
        for (uint32_t i = start; i < n; ++i) {
            if (cells.is_empty(i)) {
                expected = i;
                break;
            }
        }
        GGML_ASSERT(cells.find_empty(start) == expected);
    }
}

static void verify_get_seq_cells(
        const llama_kv_cells & cells,
        const std::vector<llama_kv_rows_slice> & slices,
        int64_t n_per_seq) {
    const int64_t n_slices = (int64_t) slices.size();
    std::vector<int32_t> got(n_slices * n_per_seq, -999);
    cells.get_seq_cells(slices, got.data(), n_per_seq);

    for (int64_t s = 0; s < n_slices; ++s) {
        std::vector<int32_t> expected;
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (cells.is_empty(i)) {
                continue;
            }
            if (slices[s].p_min >= 0 && cells.pos_get(i) < slices[s].p_min) {
                continue;
            }
            bool match = false;
            for (llama_seq_id seq_id : slices[s].seq_ids) {
                if (cells.seq_has(i, seq_id)) {
                    match = true;
                    break;
                }
            }
            if (match) {
                expected.push_back((int32_t) i);
            }
        }
        if (slices[s].seq_ids.size() == 1) {
            std::sort(expected.begin(), expected.end(), [&](int32_t a, int32_t b) {
                return std::make_pair(cells.pos_get((uint32_t) a), a) < std::make_pair(cells.pos_get((uint32_t) b), b);
            });
        }
        GGML_ASSERT((int64_t) expected.size() <= n_per_seq);
        expected.resize(n_per_seq, -1);

        for (int64_t j = 0; j < n_per_seq; ++j) {
            GGML_ASSERT(got[s*n_per_seq + j] == expected[j]);
        }
    }
}

static void verify_seq_cell_ranges(
        const llama_kv_cells & cells,
        llama_seq_id seq_id,
        uint32_t n_swa,
        llama_swa_type swa_type) {
    uint32_t got_count = 0;
    std::vector<std::pair<uint32_t, uint32_t>> got_ranges;

    const llama_pos pos_max = cells.seq_pos_max(seq_id);
    if (pos_max >= 0) {
        cells.for_each_seq_cell(seq_id, [&](uint32_t i) {
            if (llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), pos_max)) {
                return;
            }
            ++got_count;
            if (!got_ranges.empty() && got_ranges.back().second == i) {
                got_ranges.back().second = i + 1;
            } else {
                got_ranges.emplace_back(i, i + 1);
            }
        });
    }

    uint32_t ref_count = 0;
    std::vector<std::pair<uint32_t, uint32_t>> ref_ranges;
    uint32_t range_begin = cells.size();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        bool add = !cells.is_empty(i) && cells.seq_has(i, seq_id);
        if (add) {
            add = !llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), cells.seq_pos_max(seq_id));
        }

        if (add) {
            ++ref_count;
            if (range_begin == cells.size()) {
                range_begin = i;
            }
        } else if (range_begin != cells.size()) {
            ref_ranges.emplace_back(range_begin, i);
            range_begin = cells.size();
        }
    }

    if (range_begin != cells.size()) {
        ref_ranges.emplace_back(range_begin, cells.size());
    }

    GGML_ASSERT(got_count == ref_count);
    GGML_ASSERT(got_ranges == ref_ranges);
}

static void verify_attn_mask(
        const llama_kv_cache & kv,
        const llama_ubatch & ubatch,
        int64_t n_kv,
        int64_t n_slices,
        bool causal_attn,
        uint32_t n_swa,
        llama_swa_type swa_type,
        bool alibi) {
    GGML_ASSERT(ubatch.n_tokens % n_slices == 0);
    const int64_t n_tps = ubatch.n_tokens / n_slices;
    const auto & cells  = kv.get_cells(0);

    for (ggml_type mask_type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 4, nullptr, true }));
        GGML_ASSERT(ctx != nullptr);

        ggml_tensor * rows_t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_kv, n_slices);
        ggml_tensor * raw_t  = ggml_new_tensor_4d(ctx.get(), mask_type, n_kv, n_tps, 1, n_slices);

        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        GGML_ASSERT(buf != nullptr);

        int32_t * rows_data = static_cast<int32_t *>(rows_t->data);
        std::fill_n(rows_data, n_kv * n_slices, -777);

        if (mask_type == GGML_TYPE_F32) {
            std::fill_n(static_cast<float *>(raw_t->data), n_kv * n_tps * n_slices, 123.0f);
        } else {
            std::fill_n(static_cast<ggml_fp16_t *>(raw_t->data), n_kv * n_tps * n_slices, ggml_fp32_to_fp16(123.0f));
        }

        llm_attn_mask attn_mask = {};
        attn_mask.raw  = raw_t;
        attn_mask.rows = rows_t;
        attn_mask.n_kv = (uint32_t) n_kv;

        kv.set_input_attn_mask(attn_mask, &ubatch, causal_attn);

        // verify rows match the expected cell list for each slice
        for (int64_t s = 0; s < n_slices; ++s) {
            std::vector<llama_seq_id> slice_seqs;
            if (n_slices == 1) {
                slice_seqs.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq);
            } else {
                slice_seqs = { ubatch.seq_id[s * n_tps][0] };
            }

            llama_pos p_min = -1;
            if (n_swa > 0 && (swa_type == LLAMA_SWA_TYPE_STANDARD || swa_type == LLAMA_SWA_TYPE_CHUNKED)) {
                llama_pos p = ubatch.pos[s * n_tps];
                for (int64_t ii = 1; ii < n_tps; ++ii) {
                    p = std::min(p, ubatch.pos[s * n_tps + ii]);
                }
                p_min = swa_type == LLAMA_SWA_TYPE_STANDARD
                    ? p - (llama_pos) n_swa + 1
                    : (p / (llama_pos) n_swa) * (llama_pos) n_swa;
            }

            std::vector<int32_t> expected_rows;
            for (uint32_t c = 0; c < cells.size(); ++c) {
                if (cells.is_empty(c)) {
                    continue;
                }
                if (p_min >= 0 && cells.pos_get(c) < p_min) {
                    continue;
                }
                bool match = false;
                for (llama_seq_id sid : slice_seqs) {
                    if (cells.seq_has(c, sid)) {
                        match = true;
                        break;
                    }
                }
                if (match) {
                    expected_rows.push_back((int32_t) c);
                }
            }
            if (slice_seqs.size() == 1) {
                std::sort(expected_rows.begin(), expected_rows.end(), [&](int32_t a, int32_t b) {
                    return std::make_pair(cells.pos_get((uint32_t) a), a) < std::make_pair(cells.pos_get((uint32_t) b), b);
                });
            }
            GGML_ASSERT((int64_t) expected_rows.size() <= n_kv);
            expected_rows.resize(n_kv, -1);

            for (int64_t c = 0; c < n_kv; ++c) {
                GGML_ASSERT(rows_data[s * n_kv + c] == expected_rows[c]);
            }
        }

        // verify every mask value against a direct per-cell reference
        for (int64_t s = 0; s < n_slices; ++s) {
            const int32_t * rows = rows_data + s * n_kv;
            for (int64_t ii = 0; ii < n_tps; ++ii) {
                const uint32_t     i      = (uint32_t) (s * n_tps + ii);
                const llama_seq_id seq_id = ubatch.seq_id[i][0];
                const llama_pos    p1     = ubatch.pos[i];

                for (int64_t c = 0; c < n_kv; ++c) {
                    const int32_t j = rows[c];
                    float ref = -INFINITY;

                    if (j >= 0 && !cells.is_empty(j) && cells.seq_has(j, seq_id)) {
                        const llama_pos p0 = cells.pos_get(j);
                        bool masked = false;
                        if (causal_attn && p0 > p1) {
                            masked = true;
                        }
                        if (!masked && swa_type != LLAMA_SWA_TYPE_NONE && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                            masked = true;
                        }
                        if (!masked) {
                            ref = alibi ? static_cast<float>(-std::abs(p0 - p1)) : 0.0f;
                        }
                    }

                    const int64_t idx = i * n_kv + c;
                    if (mask_type == GGML_TYPE_F32) {
                        const float got = static_cast<const float *>(raw_t->data)[idx];
                        GGML_ASSERT(got == ref);
                    } else {
                        const ggml_fp16_t got = static_cast<const ggml_fp16_t *>(raw_t->data)[idx];
                        GGML_ASSERT(got == ggml_fp32_to_fp16(ref));
                    }
                }
            }
        }
    }
}

static void verify_relative_pos(
        const llama_kv_cache & kv,
        const llama_ubatch & ubatch,
        int64_t n_kv,
        int64_t n_slices,
        bool use_rows,
        uint32_t extent) {
    GGML_ASSERT(ubatch.n_tokens % n_slices == 0);
    const int64_t n_tps = ubatch.n_tokens / n_slices;

    ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 4, nullptr, true }));
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * dst_t  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_kv, ubatch.n_tokens);
    ggml_tensor * rows_t = use_rows ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_kv, n_slices) : nullptr;

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
    GGML_ASSERT(buf != nullptr);

    int32_t * dst_data = static_cast<int32_t *>(dst_t->data);
    std::fill_n(dst_data, n_kv * ubatch.n_tokens, -777);

    llm_attn_mask attn_mask = {};
    attn_mask.rows = rows_t;
    attn_mask.n_kv = (uint32_t) n_kv;

    if (use_rows) {
        std::fill_n(static_cast<int32_t *>(rows_t->data), n_kv * n_slices, -777);
        kv.set_input_attn_mask(attn_mask, &ubatch, true);
    }

    kv.set_input_relative_pos(dst_t, attn_mask, &ubatch, extent);

    const int32_t * rows_all = use_rows ? static_cast<const int32_t *>(rows_t->data) : nullptr;
    const auto &    cells    = kv.get_cells(0);

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const int32_t * rows = rows_all ? rows_all + (i / n_tps) * n_kv : nullptr;
        for (int64_t j = 0; j < n_kv; ++j) {
            const int32_t cell     = rows ? rows[j] : (int32_t) j;
            const int64_t distance = (cell < 0 || cells.is_empty(cell)) ? -1 : int64_t(ubatch.pos[i]) - cells.pos_get(cell);
            const int32_t expected = (distance >= 0 && distance < int64_t(extent)) ? (int32_t) distance : (int32_t) extent;
            GGML_ASSERT(dst_data[i * n_kv + j] == expected);
        }
    }
}

static void verify_pos_k(
        const llama_kv_cache & kv,
        const llama_ubatch & ubatch,
        int64_t n_kv,
        int64_t n_slices,
        bool use_rows) {
    GGML_ASSERT(ubatch.n_tokens % n_slices == 0);
    const int64_t n_tps = ubatch.n_tokens / n_slices;

    ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 4, nullptr, true }));
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * dst_t  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_kv, n_slices);
    ggml_tensor * rows_t = use_rows ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_kv, n_slices) : nullptr;

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
    GGML_ASSERT(buf != nullptr);

    int32_t * dst_data = static_cast<int32_t *>(dst_t->data);
    std::fill_n(dst_data, n_kv * n_slices, -777);

    llm_attn_mask attn_mask = {};
    attn_mask.rows = rows_t;
    attn_mask.n_kv = (uint32_t) n_kv;

    if (use_rows) {
        std::fill_n(static_cast<int32_t *>(rows_t->data), n_kv * n_slices, -777);
        kv.set_input_attn_mask(attn_mask, &ubatch, true);
    }

    kv.set_input_pos_k(dst_t, attn_mask, &ubatch);

    const int32_t * rows_all = use_rows ? static_cast<const int32_t *>(rows_t->data) : nullptr;

    for (int64_t s = 0; s < n_slices; ++s) {
        const auto &    cells = kv.get_cells(ubatch.seq_id[s * n_tps][0]);
        const int32_t * rows  = rows_all ? rows_all + s * n_kv : nullptr;
        for (int64_t j = 0; j < n_kv; ++j) {
            const int32_t cell     = rows ? rows[j] : (int32_t) j;
            const int32_t expected = (cell < 0 || cells.is_empty(cell)) ? -1 : (int32_t) cells.pos_get(cell);
            GGML_ASSERT(dst_data[s * n_kv + j] == expected);
        }
    }
}

int main() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    {
        llama_kv_cells cells;
        cells.resize(128);
        auto add = [&](uint32_t i, llama_pos pos, llama_seq_id seq) {
            cells.pos_set(i, pos);
            cells.seq_add(i, seq);
        };

        add(70, 10, 0);
        cells.seq_add(70, 1);
        add(71, 11, 0);
        add( 2, 12, 0);
        add( 5, 10, 1);
        add( 4, 12, 1);

        std::vector<int32_t> rows(5*5);
        cells.get_seq_cells({ {{0}, -1}, {{1}, -1}, {{0}, 11}, {{2}, -1}, {{0, 1}, -1} }, rows.data(), 5);
        const std::vector<int32_t> expected = {
            70, 71,  2, -1, -1,
             5, 70,  4, -1, -1,
            71,  2, -1, -1, -1,
            -1, -1, -1, -1, -1,
             2,  4,  5, 70, 71,
        };
        GGML_ASSERT(rows == expected);
    }

    llama_backend_init();

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM_LOOP, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        GGML_ASSERT(add(1, 0, 4) == 8);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);
    }

    // SWA cells shared by several sequences (e.g. after seq_cp in a unified cache) must be reused once they
    // are masked for all of their sequences, otherwise they stay occupied forever
    // ref: https://github.com/ggml-org/llama.cpp/issues/32258
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size = 8;
        const uint32_t n_swa   = 4;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == kv_size);

        auto add = [&](llama_seq_id seq_id, llama_pos pos) {
            llama_token  token    = 0;
            int32_t      n_seq_id = 1;
            llama_seq_id seq_ids[1] = { seq_id };
            llama_seq_id * seq_id_ptr = seq_ids;
            int32_t      seq_idx[LLAMA_MAX_SEQ];
            int8_t       output   = 1;
            std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
            seq_idx[seq_id] = 0;

            llama_ubatch ubatch = {};
            ubatch.b_equal_seqs = 1;
            ubatch.n_tokens     = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = &token;
            ubatch.pos          = &pos;
            ubatch.n_seq_id     = &n_seq_id;
            ubatch.seq_id       = &seq_id_ptr;
            ubatch.seq_id_unq   = seq_ids;
            ubatch.seq_idx      = seq_idx;
            ubatch.output       = &output;

            const auto sinfo = kv.find_slot(ubatch, false);
            if (sinfo.empty()) {
                return false;
            }
            kv.apply_ubatch(sinfo, ubatch);
            return true;
        };

        // shared prefix [0, 1] of seq 0 and seq 1
        GGML_ASSERT(add(0, 0));
        GGML_ASSERT(add(0, 1));
        kv.seq_cp(0, 1, -1, -1);

        // fill the rest of the cache with tokens of each sequence that are still inside the window
        for (llama_pos pos = 2; pos < 5; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
        }

        // the cache is full and only the shared cells are masked for both sequences
        for (llama_pos pos = 5; pos < 16; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
            GGML_ASSERT(kv.seq_pos_max(0) == pos && kv.seq_pos_max(1) == pos);
            GGML_ASSERT(kv.seq_pos_min(0) == kv.seq_pos_min(1));
            GGML_ASSERT(kv.seq_pos_max(0) - kv.seq_pos_min(0) + 1 >= (llama_pos) n_swa);
        }
    }

    // find_empty() and used_bits lockstep invariant across sizes and mutators
    {
        for (uint32_t sz : { 1u, 63u, 64u, 65u, 130u }) {
            llama_kv_cells cells;
            cells.resize(sz);
            verify_find_empty(cells);

            std::vector<uint32_t> probe;
            for (uint32_t idx : { 0u, 1u, 62u, 63u, 64u, 65u, sz / 2, sz - 1 }) {
                if (idx < sz && std::find(probe.begin(), probe.end(), idx) == probe.end()) {
                    probe.push_back(idx);
                }
            }

            // fill all cells
            for (uint32_t i = 0; i < sz; ++i) {
                cells.pos_set(i, (llama_pos) i);
                cells.seq_add(i, 0);
            }
            verify_find_empty(cells);

            // rm at boundary indices
            for (uint32_t idx : probe) {
                cells.rm(idx);
            }
            verify_find_empty(cells);

            // pos_set + seq_add (shared cells) + seq_rm (shared then single-seq)
            for (uint32_t idx : probe) {
                cells.pos_set(idx, 100 + (llama_pos) idx);
                cells.seq_add(idx, 0);
                cells.seq_add(idx, 1);
            }
            verify_find_empty(cells);

            for (uint32_t idx : probe) {
                GGML_ASSERT(!cells.seq_rm(idx, 0));
            }
            verify_find_empty(cells);

            for (uint32_t idx : probe) {
                GGML_ASSERT(cells.seq_rm(idx, 1));
            }
            verify_find_empty(cells);

            // range seq_rm
            for (uint32_t idx : probe) {
                cells.pos_set(idx, 200 + (llama_pos) idx);
                cells.seq_add(idx, 2);
            }
            verify_find_empty(cells);
            GGML_ASSERT(cells.seq_rm(2, 200, 200 + (llama_pos) sz) == probe.front());
            verify_find_empty(cells);

            // seq_keep: keep shared cell, clear non-matching cell, keep empty cell empty
            cells.pos_set(0, 10);
            cells.seq_add(0, 0);
            cells.seq_add(0, 1);
            GGML_ASSERT(!cells.seq_keep(0, 0));
            verify_find_empty(cells);
            GGML_ASSERT(cells.seq_keep(0, 1));
            verify_find_empty(cells);
            GGML_ASSERT(!cells.seq_keep(0, 0));
            verify_find_empty(cells);

            // pos_add: staying >= 0 vs dropping < 0
            cells.pos_set(0, 5);
            cells.seq_add(0, 0);
            GGML_ASSERT(!cells.pos_add(0, -3));
            verify_find_empty(cells);
            GGML_ASSERT(cells.pos_add(0, -5));
            verify_find_empty(cells);

            if (sz > 1) {
                const uint32_t last = sz - 1;
                if (!cells.is_empty(last)) {
                    cells.rm(last);
                }
                cells.pos_set(last, 2);
                cells.seq_add(last, 0);
                GGML_ASSERT(!cells.pos_add(last, 1));
                verify_find_empty(cells);
                GGML_ASSERT(cells.pos_add(last, -4));
                verify_find_empty(cells);
            }
            cells.reset_shift();

            // cp + set (range overload): exercise empty->used and used->empty transitions
            const auto snap_range = cells.cp(0, sz);
            for (uint32_t idx : probe) {
                if (cells.is_empty(idx)) {
                    cells.pos_set(idx, 300 + (llama_pos) idx);
                    cells.seq_add(idx, 0);
                } else {
                    cells.rm(idx);
                }
            }
            verify_find_empty(cells);
            cells.set(0, snap_range);
            verify_find_empty(cells);

            // cp + set (vector overload)
            const auto snap_vec = cells.cp(probe);
            for (uint32_t idx : probe) {
                if (cells.is_empty(idx)) {
                    cells.pos_set(idx, 400 + (llama_pos) idx);
                    cells.seq_add(idx, 1);
                } else {
                    cells.rm(idx);
                }
            }
            verify_find_empty(cells);
            cells.set(probe, snap_vec);
            verify_find_empty(cells);

            // reset
            cells.reset();
            GGML_ASSERT(cells.get_used() == 0);
            verify_find_empty(cells);
        }
    }

    // get_seq_cells() and seq_bits_l1 across multiple L0/L1 word boundaries
    {
        llama_kv_cells cells;
        cells.resize(10000);

        const std::vector<std::pair<uint32_t, llama_pos>> s0_cells = {
            { 0, 10 }, { 63, 20 }, { 64, 30 }, { 4095, 40 },
            { 4096, 50 }, { 4097, 60 }, { 8192, 70 }, { 9999, 80 },
        };
        for (const auto & [idx, pos] : s0_cells) {
            cells.pos_set(idx, pos);
            cells.seq_add(idx, 0);
        }

        // seq 1 shares several cells with seq 0 and owns cell 5000
        for (uint32_t idx : { 63u, 64u, 4096u, 8192u }) {
            cells.seq_add(idx, 1);
        }
        cells.pos_set(5000, 55);
        cells.seq_add(5000, 1);

        // seq 2 shares two cells across an L1 boundary
        cells.seq_add(4095, 2);
        cells.seq_add(4096, 2);

        // seq 5 stays unused (empty seq_bits)
        const std::vector<llama_kv_rows_slice> slices = {
            { { 0 },       -1 },
            { { 0 },       50 },
            { { 1 },       -1 },
            { { 1 },       55 },
            { { 2 },       -1 },
            { { 5 },       -1 },
            { { 0, 1 },    -1 },
            { { 0, 1, 5 }, 45 },
        };
        verify_get_seq_cells(cells, slices, 16);

        // remove one of two cells in L0 word 64 (4097 remains -> L1 bit stays set)
        GGML_ASSERT(!cells.seq_rm(4096, 0));
        verify_get_seq_cells(cells, slices, 16);

        // remove last cell of seq 0 in L0 word 64 (L1 bit must clear)
        GGML_ASSERT(cells.seq_rm(4097, 0));
        verify_get_seq_cells(cells, slices, 16);

        // clear L0 word 0 for seq 0 and remove highest cell (shrinks used_max_p1)
        GGML_ASSERT(cells.seq_rm(0, 0));
        GGML_ASSERT(!cells.seq_rm(63, 0));
        GGML_ASSERT(cells.seq_rm(9999, 0));
        verify_get_seq_cells(cells, slices, 16);

        // clear all cells of seq 2 (allocated but all-zero seq_bits and seq_bits_l1)
        GGML_ASSERT(!cells.seq_rm(4095, 2));
        GGML_ASSERT(!cells.seq_rm(4096, 2));
        verify_get_seq_cells(cells, slices, 16);

        // re-populate a cell in the previously cleared L0 word 64
        cells.pos_set(4098, 65);
        cells.seq_add(4098, 0);
        verify_get_seq_cells(cells, slices, 16);

        // non-monotonic cell/position ordering across L0/L1 boundaries:
        // seq 3 exercises dense L1 scatter (contiguous positions in out-of-order cells)
        for (const auto & [idx, pos] : std::vector<std::pair<uint32_t, llama_pos>>{
                { 8200, 0 }, { 65, 1 }, { 4100, 2 }, { 1, 3 } }) {
            cells.pos_set(idx, pos);
            cells.seq_add(idx, 3);
        }

        // seq 4 exercises !dense fallback: gap at pos 11 cancels duplicate pos 10 in range check
        for (const auto & [idx, pos] : std::vector<std::pair<uint32_t, llama_pos>>{
                { 8201, 10 }, { 66, 10 }, { 4101, 13 }, { 2, 12 } }) {
            cells.pos_set(idx, pos);
            cells.seq_add(idx, 4);
        }

        const std::vector<llama_kv_rows_slice> order_slices = {
            { { 3 },    -1 },
            { { 3 },     0 },
            { { 3 },     2 },
            { { 4 },    -1 },
            { { 4 },    10 },
            { { 4 },    11 },
            { { 3, 4 }, -1 },
            { { 3, 4 },  2 },
        };
        verify_get_seq_cells(cells, order_slices, 16);

        // remove duplicate pos 10 so seq 4 has a pure gap (10, 12, 13)
        GGML_ASSERT(cells.seq_rm(8201, 4));
        verify_get_seq_cells(cells, order_slices, 16);
    }

    // find_slot() non-SWA fast path (cont = false and cont = true) on non-64-aligned cache
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size = 70;
        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 4, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == kv_size);

        auto try_find = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n, bool cont, bool apply) {
            std::vector<std::pair<llama_seq_id, llama_pos>> items;
            items.reserve(n);
            for (uint32_t i = 0; i < n; ++i) {
                items.emplace_back(seq_id, p0 + (llama_pos) i);
            }
            test_ubatch tu(items);
            const auto sinfo = kv.find_slot(tu.ub, cont);
            if (apply && !sinfo.empty()) {
                kv.apply_ubatch(sinfo, tu.ub);
            }
            return sinfo;
        };

        // cont = false: hole filling
        GGML_ASSERT(kv_add_range(kv, 0, 0, 10, false).head() == 0);
        GGML_ASSERT(kv_add_range(kv, 1, 0, 50, false).head() == 10);
        GGML_ASSERT(kv.seq_rm(0, 2, 5)); // frees 2, 3, 4
        GGML_ASSERT(kv.seq_rm(1, 5, 7)); // frees 15, 16

        auto sinfo = try_find(2, 0, 5, false, true);
        GGML_ASSERT(!sinfo.empty());
        GGML_ASSERT((sinfo.idxs[0] == std::vector<uint32_t>{ 2, 3, 4, 15, 16 }));

        // cont = false: wrap-around when head is near the end (head = 68, free = {0, 1, 7, 8, 9, 68, 69})
        GGML_ASSERT(kv.seq_rm(0, 0, 2));  // frees 0, 1
        GGML_ASSERT(kv.seq_rm(0, 7, 10)); // frees 7, 8, 9
        sinfo = try_find(3, 0, 8, true, true);
        GGML_ASSERT(!sinfo.empty() && sinfo.is_contiguous() && sinfo.head() == 60);

        sinfo = try_find(3, 8, 4, false, true);
        GGML_ASSERT(!sinfo.empty());
        GGML_ASSERT((sinfo.idxs[0] == std::vector<uint32_t>{ 68, 69, 0, 1 }));

        // cont = false: free < n_tokens fails, exact capacity succeeds, full cache fails
        GGML_ASSERT(try_find(3, 12, 4, false, false).empty());
        sinfo = try_find(3, 12, 3, false, true);
        GGML_ASSERT(!sinfo.empty());
        GGML_ASSERT((sinfo.idxs[0] == std::vector<uint32_t>{ 7, 8, 9 }));
        GGML_ASSERT(try_find(3, 15, 1, false, false).empty());

        // cont = true: skip occupied cells to find a contiguous run
        kv.clear(false);
        kv_add_range(kv, 0, 0, 4, true);  // 0..3
        kv_add_range(kv, 1, 0, 10, true); // 4..13
        kv_add_range(kv, 2, 0, 50, true); // 14..63
        GGML_ASSERT(kv.seq_rm(0, 0, 3));  // frees 0..2 (run of 3)
        GGML_ASSERT(kv.seq_rm(1, 2, 7));  // frees 6..10 (run of 5)

        sinfo = try_find(3, 0, 4, true, true);
        GGML_ASSERT(!sinfo.empty() && sinfo.is_contiguous());
        GGML_ASSERT((sinfo.idxs[0] == std::vector<uint32_t>{ 6, 7, 8, 9 }));

        // cont = true: move head to 68, then wrap around to 0 to find {0, 1, 2}
        sinfo = try_find(3, 4, 4, true, true);
        GGML_ASSERT(!sinfo.empty() && sinfo.is_contiguous());
        GGML_ASSERT((sinfo.idxs[0] == std::vector<uint32_t>{ 64, 65, 66, 67 }));

        sinfo = try_find(3, 8, 3, true, false);
        GGML_ASSERT(!sinfo.empty() && sinfo.is_contiguous());
        GGML_ASSERT((sinfo.idxs[0] == std::vector<uint32_t>{ 0, 1, 2 }));

        // cont = true: 6 free cells exist ({0..2, 10, 68..69}), but no contiguous run of 4 fits
        GGML_ASSERT(try_find(3, 8, 4, true, false).empty());
        GGML_ASSERT(try_find(3, 8, kv_size + 1, true, false).empty());
    }

    // set_input_attn_mask() with kv_rows (F32 and F16)
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        // non-SWA cache with interleaved sequences and holes
        {
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, 32, 4, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

            kv_add_range(kv, 0, 0, 4);
            kv_add_range(kv, 1, 0, 3);
            kv_add_range(kv, 2, 0, 5);
            kv_add_range(kv, 0, 4, 4);
            kv_add_range(kv, 1, 3, 3);
            kv_add_range(kv, 2, 5, 5);

            // multi-slot decode (n_slices = 3, n_tps = 1, causal, non-SWA -> 1-token fast path)
            {
                test_ubatch tu({ { 0, 7 }, { 1, 5 }, { 2, 9 } });
                GGML_ASSERT(llama_kv_cache::get_n_kv_slices(tu.ub) == 3);
                verify_attn_mask(kv, tu.ub, 16, 3, true, 0, LLAMA_SWA_TYPE_NONE, false);
            }

            // single-slot decode with p1 < seq_pos_max (causal -> fast path not taken, future masked)
            {
                test_ubatch tu({ { 0, 3 } });
                GGML_ASSERT(llama_kv_cache::get_n_kv_slices(tu.ub) == 1);
                verify_attn_mask(kv, tu.ub, 16, 1, true, 0, LLAMA_SWA_TYPE_NONE, false);
            }

            // multi-token per slice (n_slices = 2, n_tps = 3, causal -> fallback + trailing -1 fill)
            {
                test_ubatch tu({ { 0, 5 }, { 0, 6 }, { 0, 7 }, { 1, 3 }, { 1, 4 }, { 1, 5 } });
                GGML_ASSERT(llama_kv_cache::get_n_kv_slices(tu.ub) == 2);
                verify_attn_mask(kv, tu.ub, 16, 2, true, 0, LLAMA_SWA_TYPE_NONE, false);
            }

            // non-causal (n_tps = 1, both single-slice and multi-slice with p1 < seq_pos_max)
            {
                test_ubatch tu1({ { 0, 3 } });
                verify_attn_mask(kv, tu1.ub, 16, 1, false, 0, LLAMA_SWA_TYPE_NONE, false);

                test_ubatch tu2({ { 0, 3 }, { 1, 2 } });
                verify_attn_mask(kv, tu2.ub, 16, 2, false, 0, LLAMA_SWA_TYPE_NONE, false);
            }

            // multi-seq single slice (mixed sequences + shared prefix cells)
            {
                kv.seq_cp(0, 3, 0, 2);
                kv_add_range(kv, 3, 2, 3);
                test_ubatch tu({ { 0, 4 }, { 3, 4 }, { 0, 7 } });
                GGML_ASSERT(llama_kv_cache::get_n_kv_slices(tu.ub) == 1);
                verify_attn_mask(kv, tu.ub, 24, 1, true, 0, LLAMA_SWA_TYPE_NONE, false);
            }
        }

        // SWA standard (n_swa = 4, n_tps = 1 and n_tps = 2)
        {
            const uint32_t n_swa = 4;
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, 32, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);

            kv_add_range(kv, 0, 0, 10);
            kv_add_range(kv, 1, 0, 8);

            // n_tps = 1 at seq_pos_max -> 1-token fast path
            {
                test_ubatch tu({ { 0, 9 }, { 1, 7 } });
                verify_attn_mask(kv, tu.ub, 16, 2, true, n_swa, LLAMA_SWA_TYPE_STANDARD, false);
            }

            // n_tps = 1 with p1 < seq_pos_max -> fallback
            {
                test_ubatch tu({ { 0, 5 } });
                verify_attn_mask(kv, tu.ub, 16, 1, true, n_swa, LLAMA_SWA_TYPE_STANDARD, false);
            }

            // n_tps = 2 -> fallback with per-token SWA masking inside the slice
            {
                test_ubatch tu({ { 0, 8 }, { 0, 9 }, { 1, 6 }, { 1, 7 } });
                verify_attn_mask(kv, tu.ub, 16, 2, true, n_swa, LLAMA_SWA_TYPE_STANDARD, false);
            }
        }

        // SWA chunked (n_swa = 4, n_tps = 1 and boundary-crossing n_tps = 2)
        {
            const uint32_t n_swa = 4;
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, 32, 2, n_swa, LLAMA_SWA_TYPE_CHUNKED, nullptr, nullptr, nullptr, nullptr);

            kv_add_range(kv, 0, 0, 10);

            {
                test_ubatch tu({ { 0, 9 } });
                verify_attn_mask(kv, tu.ub, 16, 1, true, n_swa, LLAMA_SWA_TYPE_CHUNKED, false);
            }

            {
                test_ubatch tu({ { 0, 7 }, { 0, 8 } });
                verify_attn_mask(kv, tu.ub, 16, 1, true, n_swa, LLAMA_SWA_TYPE_CHUNKED, false);
            }
        }

        // SWA symmetric (n_swa = 4, n_tps = 1 -> fast path not taken, both sides masked)
        {
            const uint32_t n_swa = 4;
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, 32, 2, n_swa, LLAMA_SWA_TYPE_SYMMETRIC, nullptr, nullptr, nullptr, nullptr);

            kv_add_range(kv, 0, 0, 10);

            {
                test_ubatch tu({ { 0, 5 } });
                verify_attn_mask(kv, tu.ub, 16, 1, false, n_swa, LLAMA_SWA_TYPE_SYMMETRIC, false);
            }

            {
                test_ubatch tu({ { 0, 9 } });
                verify_attn_mask(kv, tu.ub, 16, 1, true, n_swa, LLAMA_SWA_TYPE_SYMMETRIC, false);
            }
        }

        // alibi = true (fast path not taken, outputs -|p0 - p1|)
        {
            model->hparams.use_alibi = true;
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

            kv_add_range(kv, 0, 0, 8);
            kv_add_range(kv, 1, 0, 6);

            {
                test_ubatch tu({ { 0, 7 }, { 1, 5 } });
                verify_attn_mask(kv, tu.ub, 16, 2, true, 0, LLAMA_SWA_TYPE_NONE, true);
            }

            {
                test_ubatch tu({ { 0, 6 }, { 0, 7 } });
                verify_attn_mask(kv, tu.ub, 16, 1, true, 0, LLAMA_SWA_TYPE_NONE, true);
            }
        }
    }

    // for_each_seq_cell() range coalescing vs brute-force scan on a fragmented multi-sequence cache
    {
        llama_kv_cells cells;
        cells.resize(10000);

        auto add_cell = [&](uint32_t idx, llama_pos pos, llama_seq_id seq_id) {
            if (cells.is_empty(idx)) {
                cells.pos_set(idx, pos);
            }
            cells.seq_add(idx, seq_id);
        };

        // contiguous runs across L0 (64) and L1 (4096) word boundaries, with mixed positions so SWA splits runs
        for (uint32_t i = 0; i <= 3; ++i) {
            add_cell(i, (llama_pos) (i * 10), 0);
        }
        for (uint32_t i = 61; i <= 67; ++i) {
            add_cell(i, (i % 2 == 0) ? 95 : 15, 0);
        }
        for (uint32_t i = 4093; i <= 4100; ++i) {
            add_cell(i, (llama_pos) (80 + (i - 4093) * 3), 0);
        }
        for (uint32_t i = 9997; i <= 9999; ++i) {
            add_cell(i, (llama_pos) (90 + (i - 9997)), 0);
        }

        // sparse cells across L0/L1 boundaries
        for (const auto & [idx, pos] : std::vector<std::pair<uint32_t, llama_pos>>{
                { 128, 5 }, { 130, 99 }, { 5000, 100 }, { 8191, 88 }, { 8192, 42 } }) {
            add_cell(idx, pos, 0);
        }

        // seq 1 shares several cells with seq 0 and owns its own runs/sparse cells
        for (uint32_t idx : { 63u, 64u, 4095u, 4096u, 8192u }) {
            cells.seq_add(idx, 1);
        }
        for (uint32_t i = 200; i <= 204; ++i) {
            add_cell(i, (llama_pos) (50 + (i - 200)), 1);
        }
        add_cell(6000, 120, 1);

        // seq 2 gets populated then cleared (allocated all-zero bitmaps); seq 3 is never used
        add_cell(70, 10, 2);
        add_cell(4200, 20, 2);
        GGML_ASSERT(cells.seq_rm(70, 2));
        GGML_ASSERT(cells.seq_rm(4200, 2));

        auto check_all = [&]() {
            const std::vector<std::pair<uint32_t, llama_swa_type>> swa_modes = {
                {  0, LLAMA_SWA_TYPE_NONE      },
                { 16, LLAMA_SWA_TYPE_STANDARD  },
                { 16, LLAMA_SWA_TYPE_CHUNKED   },
                { 16, LLAMA_SWA_TYPE_SYMMETRIC },
            };
            for (llama_seq_id seq_id : { 0, 1, 2, 3 }) {
                for (const auto & [n_swa, swa_type] : swa_modes) {
                    verify_seq_cell_ranges(cells, seq_id, n_swa, swa_type);
                }
            }
        };

        check_all();

        // punch holes inside runs and shrink used_max_p1
        GGML_ASSERT(cells.seq_rm(65, 0));
        GGML_ASSERT(!cells.seq_rm(4096, 0));
        GGML_ASSERT(cells.seq_rm(9999, 0));
        GGML_ASSERT(cells.seq_rm(202, 1));
        check_all();
    }

    // get_seq_cells() emit_multi with sparse high-index cells across empty L1 regions
    {
        llama_kv_cells cells;
        cells.resize(25000);

        // seq 0 spans distant L1 words with empty 4096-cell regions in between
        for (const auto & [idx, pos] : std::vector<std::pair<uint32_t, llama_pos>>{
                { 10, 5 }, { 16384, 50 }, { 24575, 80 }, { 24999, 100 } }) {
            cells.pos_set(idx, pos);
            cells.seq_add(idx, 0);
        }

        // seq 1 populates different L1 words plus shared cells
        cells.pos_set(8192, 30);
        cells.seq_add(8192, 1);
        cells.pos_set(20480, 70);
        cells.seq_add(20480, 1);
        cells.seq_add(16384, 1);

        // seq 2 is populated then cleared (allocated all-zero L1), seq 3 is never used
        cells.pos_set(12345, 40);
        cells.seq_add(12345, 2);
        GGML_ASSERT(cells.seq_rm(12345, 2));

        const std::vector<llama_kv_rows_slice> sparse_slices = {
            { { 0, 1 },       -1 },
            { { 0, 1 },       60 },
            { { 0, 2, 3 },    -1 },
            { { 0, 1, 2, 3 }, 35 },
            { { 2, 3 },       -1 },
        };
        verify_get_seq_cells(cells, sparse_slices, 16);

        // clear highest L1 region and an intermediate L1 region
        GGML_ASSERT(cells.seq_rm(24575, 0));
        GGML_ASSERT(cells.seq_rm(24999, 0));
        GGML_ASSERT(cells.seq_rm(8192, 1));
        verify_get_seq_cells(cells, sparse_slices, 16);
    }

    // llama_kv_cache::seq_cp() same-stream (full, bounded, self, sparse) and cross-stream (with shift)
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        // unified (same-stream) seq_cp
        {
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, 5000, 4, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

            // place seq 0 cells in both low and high L1 words
            kv_add_range(kv, 0, 0, 4);
            kv_add_range(kv, 1, 0, 4200);
            kv_add_range(kv, 0, 4, 4); // cells 4204..4207 (L1 word 1)
            GGML_ASSERT(kv.seq_rm(1, -1, -1));

            // self-copy is a no-op
            kv.seq_cp(0, 0, -1, -1);
            GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 7);

            // bounded copy [2, 6) into seq 2
            kv.seq_cp(0, 2, 2, 6);
            GGML_ASSERT(kv.seq_pos_min(2) == 2 && kv.seq_pos_max(2) == 5);
            {
                test_ubatch tu({ { 2, 5 } });
                verify_attn_mask(kv, tu.ub, 8, 1, true, 0, LLAMA_SWA_TYPE_NONE, false);
            }

            // full copy into seq 3
            kv.seq_cp(0, 3, -1, -1);
            GGML_ASSERT(kv.seq_pos_min(3) == 0 && kv.seq_pos_max(3) == 7);

            // removing seq 0 keeps shared cells alive for seq 2 and seq 3
            GGML_ASSERT(kv.seq_rm(0, -1, -1));
            GGML_ASSERT(kv.seq_pos_min(0) == -1);
            GGML_ASSERT(kv.seq_pos_min(2) == 2 && kv.seq_pos_max(2) == 5);
            GGML_ASSERT(kv.seq_pos_min(3) == 0 && kv.seq_pos_max(3) == 7);
        }

        // non-unified (cross-stream) seq_cp including pending shift
        {
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, false, 64, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

            kv_add_range(kv, 0, 0, 8);
            kv.seq_add(0, 4, 8, 2); // shifts positions 4..7 -> 6..9
            GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 9);

            kv.seq_cp(0, 1, -1, -1);
            GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 9);
        }
    }

    // set_n_kv_pad() and get_n_kv_rows() padding for non-SWA and SWA caches
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        // non-SWA: default 256, 512, capped at 1024 for n_kv_pad = 4096, and 1024-token boundary crossing
        {
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, 4096, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

            const auto sinfo = kv_add_range(kv, 0, 0, 100);
            test_ubatch tu({ { 0, 99 } });

            GGML_ASSERT(kv.get_n_kv_rows(tu.ub) == 256);
            GGML_ASSERT(kv.get_n_kv(sinfo)      == 256);

            kv.set_n_kv_pad(512);
            GGML_ASSERT(kv.get_n_kv_rows(tu.ub) == 512);
            GGML_ASSERT(kv.get_n_kv(sinfo)      == 512);

            kv.set_n_kv_pad(4096);
            GGML_ASSERT(kv.get_n_kv_rows(tu.ub) == 1024);
            GGML_ASSERT(kv.get_n_kv(sinfo)      == 4096);

            kv_add_range(kv, 0, 100, 924);
            test_ubatch tu_1024({ { 0, 1023 } });
            GGML_ASSERT(kv.get_n_kv_rows(tu_1024.ub) == 1024);

            kv_add_range(kv, 0, 1024, 1);
            test_ubatch tu_1025({ { 0, 1024 } });
            GGML_ASSERT(kv.get_n_kv_rows(tu_1025.ub) == 2048);
        }

        // SWA: get_n_kv_rows() keeps 256 padding regardless of set_n_kv_pad()
        {
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, 4096, 1, 1024, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);

            const auto sinfo = kv_add_range(kv, 0, 0, 100);
            test_ubatch tu({ { 0, 99 } });

            GGML_ASSERT(kv.get_n_kv_rows(tu.ub) == 256);

            kv.set_n_kv_pad(512);
            GGML_ASSERT(kv.get_n_kv_rows(tu.ub) == 256);

            kv.set_n_kv_pad(4096);
            GGML_ASSERT(kv.get_n_kv_rows(tu.ub) == 256);
            GGML_ASSERT(kv.get_n_kv(sinfo)      == 4096);

            kv_add_range(kv, 0, 100, 200);
            test_ubatch tu_300({ { 0, 299 } });
            GGML_ASSERT(kv.get_n_kv_rows(tu_300.ub) == 512);
        }

        // clamp to get_size() when cache size is smaller than n_pad_cur
        {
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, 600, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

            const auto sinfo = kv_add_range(kv, 0, 0, 10);
            test_ubatch tu({ { 0, 9 } });

            kv.set_n_kv_pad(4096);
            GGML_ASSERT(kv.get_n_kv_rows(tu.ub) == 600);
            GGML_ASSERT(kv.get_n_kv(sinfo)      == 600);
        }
    }

    // set_input_relative_pos() sparse path, dense path, SWA-filtered rows, and edge cases
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        {
            const uint32_t kv_size = 300;
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, kv_size, 4, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

            // interleave seq 0 and seq 1 across cells 0..255 (n_valid = 128 per sequence)
            for (llama_pos p = 0; p < 128; ++p) {
                kv_add_range(kv, 0, p, 1);
                kv_add_range(kv, 1, p, 1);
            }

            // sparse path: extent = 8 < n_valid/8 (= 16), single-seq slice and 2-slice interleaved
            {
                test_ubatch tu1({ { 0, 127 }, { 0, 64 }, { 0, 3 }, { 0, 0 } });
                verify_relative_pos(kv, tu1.ub, 160, 1, true, 8);

                test_ubatch tu2({ { 0, 127 }, { 0, 3 }, { 1, 127 }, { 1, 0 } });
                verify_relative_pos(kv, tu2.ub, 160, 2, true, 8);

                // threshold boundary: 15 hits sparse, 16 hits dense
                test_ubatch tu3({ { 0, 100 } });
                verify_relative_pos(kv, tu3.ub, 160, 1, true, 15);
                verify_relative_pos(kv, tu3.ub, 160, 1, true, 16);
            }

            // dense path: extent = 32 with n_valid = 128
            {
                test_ubatch tu({ { 0, 127 }, { 0, 20 }, { 1, 127 }, { 1, 5 } });
                verify_relative_pos(kv, tu.ub, 160, 2, true, 32);
            }

            // edge cases: extent = 0, extent = INT32_MAX, empty slice (n_valid = 0), multi-seq single slice, rows = nullptr
            {
                test_ubatch tu_zero({ { 0, 127 }, { 1, 50 } });
                verify_relative_pos(kv, tu_zero.ub, 160, 2, true, 0);

                test_ubatch tu_max({ { 0, 127 }, { 0, 50 } });
                verify_relative_pos(kv, tu_max.ub, 160, 1, true, (uint32_t) INT32_MAX);

                test_ubatch tu_empty({ { 2, 10 } });
                verify_relative_pos(kv, tu_empty.ub, 160, 1, true, 8);
                verify_relative_pos(kv, tu_empty.ub, 160, 1, true, 32);

                test_ubatch tu_mixed({ { 0, 127 }, { 1, 64 }, { 0, 5 } });
                GGML_ASSERT(llama_kv_cache::get_n_kv_slices(tu_mixed.ub) == 1);
                verify_relative_pos(kv, tu_mixed.ub, 260, 1, true, 8);
                verify_relative_pos(kv, tu_mixed.ub, 260, 1, true, 32);

                test_ubatch tu_norows({ { 0, 127 }, { 1, 50 } });
                verify_relative_pos(kv, tu_norows.ub, kv_size, 1, false, 8);
                verify_relative_pos(kv, tu_norows.ub, kv_size, 1, false, 32);
            }
        }

        // sparse path with SWA-filtered rows where some in-window seq_pos cells are absent from rows
        {
            const uint32_t n_swa = 128;
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, 300, 2, n_swa, LLAMA_SWA_TYPE_CHUNKED, nullptr, nullptr, nullptr, nullptr);

            // place filtered positions both before and after the kept cell range in the cell array
            kv_add_range(kv, 0, 0, 125);   // cells 0..124
            kv_add_range(kv, 0, 128, 132); // cells 125..256 (kept for p1 = 130 -> n_valid = 132)
            kv_add_range(kv, 0, 125, 3);   // cells 257..259

            // p1 = 130, p_min = 128, extent = 8 -> window [123, 130] contains cells absent from rows on both sides
            test_ubatch tu({ { 0, 130 } });
            verify_relative_pos(kv, tu.ub, 160, 1, true, 8);
            verify_relative_pos(kv, tu.ub, 160, 1, true, 32);
            verify_pos_k(kv, tu.ub, 160, 1, true);
            verify_pos_k(kv, tu.ub, 300, 1, false);
        }

        // sparse path with non-monotonic cell indices relative to position (dense range, gap, and SWA filter)
        {
            const uint32_t kv_size = 200;
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, kv_size, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

            kv_add_range(kv, 1, 0, 32);  // cells 0..31
            kv_add_range(kv, 0, 0, 96);  // cells 32..127 (pos 0..95)
            kv_add_range(kv, 1, 32, 32); // cells 128..159
            GGML_ASSERT(kv.seq_rm(1, 0, 32)); // frees cells 0..31

            // higher positions wrap into freed low cell indices (cells 0..31 hold pos 96..127)
            const auto sinfo_hi = kv_add_range(kv, 0, 96, 32);
            GGML_ASSERT(sinfo_hi.head() == 0);

            // dense position range (n_valid = 128, n_valid/8 = 16)
            {
                test_ubatch tu({ { 0, 127 }, { 0, 98 }, { 0, 95 }, { 0, 3 } });
                verify_relative_pos(kv, tu.ub, 160, 1, true, 8);
                verify_relative_pos(kv, tu.ub, 160, 1, true, 32);
                verify_pos_k(kv, tu.ub, 160, 1, true);
            }

            // punch a gap across the wrap boundary (n_valid = 124, n_valid/8 = 15)
            GGML_ASSERT(kv.seq_rm(0, 94, 98));
            {
                test_ubatch tu({ { 0, 127 }, { 0, 100 }, { 0, 96 }, { 0, 50 } });
                verify_relative_pos(kv, tu.ub, 160, 1, true, 8);
                verify_relative_pos(kv, tu.ub, 160, 1, true, 32);
                verify_pos_k(kv, tu.ub, 160, 1, true);
            }
        }

        {
            const uint32_t n_swa = 128;
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, 300, 2, n_swa, LLAMA_SWA_TYPE_CHUNKED, nullptr, nullptr, nullptr, nullptr);

            kv_add_range(kv, 1, 0, 40);    // cells 0..39
            kv_add_range(kv, 0, 0, 128);   // cells 40..167 (filtered out when p_min = 128)
            kv_add_range(kv, 0, 128, 100); // cells 168..267 (pos 128..227)
            GGML_ASSERT(kv.seq_rm(1, 0, 40));

            // pos 228..267 land in cells 0..39 while pos 128..227 stay in cells 168..267 (n_valid = 140)
            const auto sinfo_hi = kv_add_range(kv, 0, 228, 40);
            GGML_ASSERT(sinfo_hi.head() == 0);

            test_ubatch tu({ { 0, 130 }, { 0, 230 }, { 0, 255 } });
            verify_relative_pos(kv, tu.ub, 160, 1, true, 8);
            verify_relative_pos(kv, tu.ub, 160, 1, true, 32);
            verify_pos_k(kv, tu.ub, 160, 1, true);
        }

        // set_input_pos_k() dense cache, compacted kv_rows, multi-slice kv_rows, empty cells, -1 padding, and non-unified streams
        {
            const uint32_t kv_size = 300;
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, kv_size, 4, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

            for (llama_pos p = 0; p < 64; ++p) {
                kv_add_range(kv, 0, p * 2, 1);
                kv_add_range(kv, 1, p * 3 + 1, 1);
            }
            // leave empty holes inside the cache
            kv.seq_rm(0, 10, 30);

            // single-slice compacted kv_rows with trailing -1 padding
            test_ubatch tu1({ { 0, 126 }, { 0, 64 } });
            verify_pos_k(kv, tu1.ub, 96, 1, true);
            verify_pos_k(kv, tu1.ub, kv_size, 1, false);

            // multi-slice kv_rows (2 slices: seq 0 and seq 1)
            test_ubatch tu2({ { 0, 126 }, { 0, 4 }, { 1, 190 }, { 1, 1 } });
            verify_pos_k(kv, tu2.ub, 96, 2, true);

            // empty slice (n_valid = 0 -> all -1)
            test_ubatch tu_empty({ { 2, 10 } });
            verify_pos_k(kv, tu_empty.ub, 96, 1, true);

            // multi-seq single slice
            test_ubatch tu_mixed({ { 0, 126 }, { 1, 100 }, { 0, 2 } });
            GGML_ASSERT(llama_kv_cache::get_n_kv_slices(tu_mixed.ub) == 1);
            verify_pos_k(kv, tu_mixed.ub, 160, 1, true);
        }

        // non-unified multi-stream KV cache (n_stream > 1, dense rows = nullptr)
        {
            const uint32_t kv_size = 64;
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, false, kv_size, 3, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

            kv_add_range(kv, 0, 10, 12);
            kv_add_range(kv, 2, 100, 8);
            kv.seq_rm(0, 14, 18);

            // slices map to streams via seq_to_stream (seq 2 in slice 0, seq 0 in slice 1)
            test_ubatch tu_streams({ { 2, 108 }, { 0, 22 } });
            verify_pos_k(kv, tu_streams.ub, kv_size, 2, false);
        }
    }

    llama_backend_free();
    return 0;
}
