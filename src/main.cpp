#include "engine.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>
#include <sstream>

static std::vector<int> parse_tokens(const std::string& s) {
    std::vector<int> res;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) res.push_back(std::stoi(item));
    }
    return res;
}

int main(int argc, char** argv) {
    glimmer::EngineConfig cfg;
    cfg.model_path = "D:\\LLM\\llama.cpp\\glimmer1.5\\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
    cfg.max_ctx = 16384;
    cfg.max_prefill_chunk = 2048;
    cfg.use_cuda_graph = true;

    std::vector<int> prompt = {200000, 791, 6864, 315, 9822, 374}; // default placeholder
    int n_gen = 32;
    bool show_top5 = true;
    int bench_prefill_len = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) cfg.model_path = argv[++i];
        else if (a == "--dflash" && i + 1 < argc) cfg.dflash_path = argv[++i];
        else if (a == "--cvec" && i + 1 < argc) cfg.cvec_path = argv[++i];
        else if (a == "--dose" && i + 1 < argc) cfg.cvec_dose = std::stof(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) cfg.max_ctx = std::stoi(argv[++i]);
        else if (a == "--chunk" && i + 1 < argc) cfg.max_prefill_chunk = std::stoi(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) prompt = parse_tokens(argv[++i]);
        else if (a == "--n-gen" && i + 1 < argc) n_gen = std::stoi(argv[++i]);
        else if (a == "--no-graph") cfg.use_cuda_graph = false;
        else if (a == "--bench-prefill" && i + 1 < argc) bench_prefill_len = std::stoi(argv[++i]);
    }

    glimmer::GlimmerEngine engine;
    if (!engine.init(cfg)) {
        fprintf(stderr, "Engine init failed!\n");
        return 1;
    }

    if (bench_prefill_len > 0) {
        std::vector<int> dummy(bench_prefill_len, 1000);
        dummy[0] = 200000;
        engine.reset_kv();
        auto t0 = std::chrono::high_resolution_clock::now();
        engine.prefill(dummy);
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        printf("[BENCH] Prefill %d tokens: %.3f s (%.1f t/s)\n", bench_prefill_len, sec, bench_prefill_len / sec);
        engine.reset_kv();
    }

    // Run prompt prefill
    auto tp0 = std::chrono::high_resolution_clock::now();
    int next_tok = engine.prefill(prompt);
    auto tp1 = std::chrono::high_resolution_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    printf("Prefill %zu tokens in %.2f ms (%.1f t/s)\n",
           prompt.size(), prefill_ms, prompt.size() * 1000.0 / prefill_ms);

    if (show_top5) {
        std::vector<float> logits;
        engine.copy_last_logits_to_host(logits);
        std::vector<std::pair<float, int>> top;
        top.reserve(logits.size());
        for (int i = 0; i < (int)logits.size(); ++i) top.emplace_back(logits[i], i);
        std::partial_sort(top.begin(), top.begin() + 5, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        printf("Top-5 logits at pos %zu:\n", prompt.size());
        for (int k = 0; k < 5; ++k) {
            printf("  #%d: token=%d logit=%.4f\n", k + 1, top[k].second, top[k].first);
        }
    }

    // Decode n_gen tokens (greedy, with DFlash-2 if enabled!)
    std::vector<int> generated;
    generated.push_back(next_tok);

    int total_drafted = 0, total_accepted = 0, df_steps = 0;
    auto td0 = std::chrono::high_resolution_clock::now();
    if (engine.dflash_enabled()) {
        while ((int)generated.size() < n_gen) {
            int drafted = 0;
            int got = engine.decode_dflash_step(generated.back(), generated, drafted);
            total_drafted += drafted;
            total_accepted += (got - 1);
            ++df_steps;
        }
        if ((int)generated.size() > n_gen) generated.resize(n_gen);
    } else {
        for (int step = 1; step < n_gen; ++step) {
            next_tok = engine.decode_step(next_tok);
            generated.push_back(next_tok);
        }
    }
    auto td1 = std::chrono::high_resolution_clock::now();
    double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    int decoded = (int)generated.size() - 1;
    printf("Decoded %d tokens in %.2f ms -> %.2f t/s (%.2f ms/tok)\n",
           decoded, decode_ms, decoded * 1000.0 / decode_ms, decode_ms / decoded);
    if (engine.dflash_enabled() && df_steps > 0) {
        printf("[DFlash-2] steps=%d, drafted=%d, accepted=%d (%.1f%%), mean_len=%.2f tok/step\n",
               df_steps, total_drafted, total_accepted,
               total_drafted > 0 ? 100.0 * total_accepted / total_drafted : 0.0,
               double(decoded) / df_steps);
    }

    printf("Generated token IDs:");
    for (int t : generated) printf(" %d", t);
    printf("\n");

    return 0;
}
