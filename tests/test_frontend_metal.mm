#include "../src/common.cuh"
#include "../src/compiler_api.hpp"
#include "../src/host_vfs.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    std::vector<std::string> files, incs, defs;
    bool dump_pp = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a.rfind("-I", 0) == 0) incs.push_back(a.substr(2));
        else if (a.rfind("-D", 0) == 0) defs.push_back(a.substr(2));
        else if (a == "--dump-pp") dump_pp = true;
        else files.push_back(a);
    }

    METAL_CHECK(metalInit());
    auto t0 = std::chrono::high_resolution_clock::now();
    HostVfsBuilder vfs_b;
    GpuVfs vfs{};
    const char* inc_dir = getenv("GPUCC_INCLUDE_DIR");
    auto tu_fids = vfs_b.build_and_upload(files, incs, inc_dir ? inc_dir : "include", defs, vfs);
    auto t1 = std::chrono::high_resolution_clock::now();
    double vfs_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    uint32_t num_tus = (uint32_t)tu_fids.size();
    std::vector<TuDesc> h_tus(num_tus);
    for (uint32_t i = 0; i < num_tus; i++) {
        memset(&h_tus[i], 0, sizeof(TuDesc));
        h_tus[i].tu_id = i;
        h_tus[i].vfs_file_id = tu_fids[i];
    }
    TuDesc* d_tus = nullptr;
    METAL_CHECK(metal_malloc_typed(&d_tus, sizeof(TuDesc) * num_tus));
    METAL_CHECK(metal_memcpy(d_tus, h_tus.data(), sizeof(TuDesc) * num_tus, metalMemcpyHostToDevice));

    TokenStreamSoA ts{};
    CompileProfile prof{};
    gpu_run_frontend(vfs, d_tus, num_tus, ts, prof, nullptr);

    METAL_CHECK(metal_memcpy(h_tus.data(), d_tus, sizeof(TuDesc) * num_tus, metalMemcpyDeviceToHost));
    std::vector<uint8_t> h_kind(ts.total_tokens);
    std::vector<uint32_t> h_match(ts.total_tokens);
    std::vector<int32_t> h_depth(ts.total_tokens);
    METAL_CHECK(metal_memcpy(h_kind.data(), ts.d_kind, ts.total_tokens, metalMemcpyDeviceToHost));
    METAL_CHECK(metal_memcpy(h_match.data(), ts.d_match, ts.total_tokens * sizeof(uint32_t), metalMemcpyDeviceToHost));
    METAL_CHECK(metal_memcpy(h_depth.data(), ts.d_depth, ts.total_tokens * sizeof(int32_t), metalMemcpyDeviceToHost));

    uint32_t top_braces = 0, unmatched = 0, errs = 0;
    for (uint32_t i = 0; i < num_tus; i++) if (h_tus[i].error_code != 0) errs++;
    for (uint32_t i = 0; i < ts.total_tokens; i++) {
        if (h_kind[i] == TK_LBRACE) {
            if (h_match[i] == UINT32_MAX || h_kind[h_match[i]] != TK_RBRACE || h_match[h_match[i]] != i) {
                unmatched++;
            }
            if (h_depth[i] == 0) top_braces++;
        }
    }

    printf("TUs=%u VFS_files=%u VFS_MB=%.2f PP_MB=%.2f Tokens=%u TopBraces=%u Unmatched=%u Errors=%u\n",
           num_tus, vfs.num_files, vfs.data_size / 1048576.0, ts.src_size / 1048576.0,
           ts.total_tokens, top_braces, unmatched, errs);
    printf("Times: VFS+H2D=%.2fms | GPU_PP=%.2fms | GPU_DFA=%.2fms | GPU_Tok=%.2fms | GPU_Idx=%.2fms | Total_GPU=%.2fms\n",
           vfs_ms, prof.gpu_preprocess_ms, prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, prof.gpu_struct_idx_ms,
           prof.gpu_preprocess_ms + prof.gpu_lex_dfa_ms + prof.gpu_lex_tok_ms + prof.gpu_struct_idx_ms);

    if (dump_pp) {
        std::vector<char> h_src(ts.src_size + 1, 0);
        METAL_CHECK(metal_memcpy(h_src.data(), ts.d_src, ts.src_size, metalMemcpyDeviceToHost));
        for (uint32_t i = 0; i < ts.src_size; i++) putchar(h_src[i] ? h_src[i] : '\n');
    }

    HostVfsBuilder::free_gpu(vfs);
    METAL_CHECK(metal_free(d_tus));
    return (unmatched || errs) ? 1 : 0;
}
