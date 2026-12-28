// s429 ggml raw-logit harness: links local official b13368 libllama.
// Reimplementation to the s164/s165 output format (original llref.cpp
// was not committed, only bench-llama-ref/out-vm outputs).
// Usage: llref <model.gguf> score <textfile>
//        llref <model.gguf> greedy <n> <prompt>
// Env: KVF32=1 -> type_k/type_v f32; NOFA=1 -> flash_attn disabled.
// [VM t1]: n_threads=n_threads_batch=1, n_ctx=1024, add_special=true
// (GGUF adds no BOS), parse_special=false.
#include "llama.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<llama_token> tokenize(const llama_vocab * v, const std::string & s) {
    int n = llama_tokenize(v, s.data(), (int)s.size(), nullptr, 0, true, false);
    std::vector<llama_token> t(-n);
    llama_tokenize(v, s.data(), (int)s.size(), t.data(), (int)t.size(), true, false);
    return t;
}
static void print_ids(const char * label, const std::vector<llama_token> & ids) {
    printf("%s ", label);
    for (size_t i = 0; i < ids.size(); i++) printf("%s%d", i ? "," : "", ids[i]);
    printf("\n");
}
// decode tokens as one batch with logits at every position (score)
// or only last (greedy prompt); returns logits rows via ith.
static bool decode_batch(llama_context * ctx, std::vector<llama_token> & toks, bool all_logits) {
    llama_batch b = llama_batch_init((int)toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); i++) {
        b.token[i] = toks[i]; b.pos[i] = (llama_pos)i;
        b.n_seq_id[i] = 1; b.seq_id[i][0] = 0;
        b.logits[i] = (all_logits || i + 1 == toks.size()) ? 1 : 0;
    }
    b.n_tokens = (int)toks.size();
    int rc = llama_decode(ctx, b);
    llama_batch_free(b);
    return rc == 0;
}
static int argmax_gap(const float * lg, int nv, double * gap) {
    int best = 0; float b1 = lg[0], b2 = -1e30f;
    for (int i = 1; i < nv; i++) {
        if (lg[i] > b1) { b2 = b1; b1 = lg[i]; best = i; }
        else if (lg[i] > b2) b2 = lg[i];
    }
    *gap = (double)b1 - b2;
    return best;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: llref model score|greedy ...\n"); return 2; }
    llama_backend_init();
    if (const char * d = getenv("LLAMA_LIBDIR")) ggml_backend_load_all_from_path(d);
    else ggml_backend_load_all();
    auto mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    int nv = llama_vocab_n_tokens(vocab);
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024; cp.n_batch = 1024; cp.n_ubatch = 1024;
    cp.n_threads = 1; cp.n_threads_batch = 1;
    if (getenv("KVF32")) { cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32; }
    if (getenv("NOFA")) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }
    std::string mode = argv[2];

    if (mode == "score") {
        FILE * f = fopen(argv[3], "rb");
        std::string text; char buf[8192]; size_t r;
        while ((r = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, r);
        fclose(f);
        auto ids = tokenize(vocab, text);
        printf("tokens=%zu\n", ids.size());
        print_ids("prompt_ids", ids);
        if (!decode_batch(ctx, ids, true)) { fprintf(stderr, "decode failed\n"); return 1; }
        double sum = 0; int top1 = 0, scored = 0;
        for (size_t pos = 0; pos + 1 < ids.size(); pos++) {
            const float * lg = llama_get_logits_ith(ctx, (int)pos);
            double mx = lg[0];
            for (int i = 1; i < nv; i++) if (lg[i] > mx) mx = lg[i];
            double se = 0;
            for (int i = 0; i < nv; i++) se += exp((double)lg[i] - mx);
            double nll = mx + log(se) - lg[ids[pos + 1]];
            double gap; int am = argmax_gap(lg, nv, &gap);
            if (pos == 0) printf("pos0_target_nll=%.6f\n", nll);
            printf("score pos=%zu nll=%.6f top1=%d\n", pos, nll, am);
            sum += nll; scored++; if (am == ids[pos + 1]) top1++;
        }
        double mean = sum / scored;
        printf("ppl tokens_scored=%d mean_nll=%.6f ppl=%.4f top1=%d/%d\n",
               scored, mean, exp(mean), top1, scored);
    } else if (mode == "greedy") {
        int n = atoi(argv[3]);
        std::string prompt = argv[4];
        auto ids = tokenize(vocab, prompt);
        printf("PROMPT: %s\n", prompt.c_str());
        print_ids("prompt_ids", ids);
        if (!decode_batch(ctx, ids, false)) { fprintf(stderr, "decode failed\n"); return 1; }
        std::vector<llama_token> gen; std::vector<double> gaps;
        int first_eog = -1;
        for (int step = 0; step < n; step++) {
            const float * lg = (step == 0) ? llama_get_logits_ith(ctx, (int)ids.size() - 1)
                                           : llama_get_logits(ctx);
            double gap; int am = argmax_gap(lg, nv, &gap);
            gen.push_back(am); gaps.push_back(gap);
            if (first_eog < 0 && llama_vocab_is_eog(vocab, am)) first_eog = step;
            if (step + 1 < n) {
                llama_batch b = llama_batch_init(1, 0, 1);
                b.token[0] = am; b.pos[0] = (llama_pos)(ids.size() + step);
                b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1; b.n_tokens = 1;
                int rc = llama_decode(ctx, b);
                llama_batch_free(b);
                if (rc != 0) { fprintf(stderr, "decode failed step %d\n", step); return 1; }
            }
        }
        print_ids("gen_ids", gen);
        printf("gaps ");
        for (size_t i = 0; i < gaps.size(); i++) printf("%s%.6f", i ? "," : "", gaps[i]);
        printf("\nfirst_eog_at=%d\n", first_eog);
    } else { fprintf(stderr, "bad mode\n"); return 2; }
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
