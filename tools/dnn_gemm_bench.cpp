// dnn_gemm_bench.cpp — does oneDNN's f16 XMX matmul beat the engine's quantized
// prefill GEMM on DG2 (Arc A770M)?  Build: see scripts/dnn-bench.sh
//
// Measures dnnl::matmul (f16 x f16 -> f32) for prefill-shaped problems, plus the
// cost of transcoding the quantized weights to f16 first (the step the engine
// would have to add on DG2).
#include <sycl/sycl.hpp>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    const int M = argc > 1 ? std::atoi(argv[1]) : 512;
    const int N = argc > 2 ? std::atoi(argv[2]) : 4096;
    const int K = argc > 3 ? std::atoi(argv[3]) : 2048;
    const int iters = argc > 4 ? std::atoi(argv[4]) : 20;

    sycl::device dev{sycl::gpu_selector_v};
    sycl::queue q(dev, sycl::property::queue::in_order{});
    std::printf("device: %s\n", dev.get_info<sycl::info::device::name>().c_str());

    dnnl::engine eng = dnnl::sycl_interop::make_engine(dev, q.get_context());
    dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, q);

    using tag = dnnl::memory::format_tag;
    using dt = dnnl::memory::data_type;
    using dims = dnnl::memory::dims;

    const dims src_dims   = {M, K};
    const dims w_dims     = {K, N};
    const dims dst_dims   = {M, N};

    auto src_md = dnnl::memory::desc(src_dims, dt::f16, tag::ab);
    // Weights arrive as N x K row-major (GGUF layout) = K x N column-major.
    auto w_md   = dnnl::memory::desc(w_dims, dt::f16, tag::ba);
    auto dst_md = dnnl::memory::desc(dst_dims, dt::f32, tag::ab);

    auto src_mem = dnnl::sycl_interop::make_memory(src_md, eng, dnnl::sycl_interop::memory_kind::usm,
                                                   sycl::malloc_device<sycl::half>((size_t)M * K, q));
    auto w_mem   = dnnl::sycl_interop::make_memory(w_md, eng, dnnl::sycl_interop::memory_kind::usm,
                                                   sycl::malloc_device<sycl::half>((size_t)N * K, q));
    auto dst_mem = dnnl::sycl_interop::make_memory(dst_md, eng, dnnl::sycl_interop::memory_kind::usm,
                                                   sycl::malloc_device<float>((size_t)M * N, q));

    dnnl::primitive_attr attr;
    attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
    dnnl::matmul::primitive_desc pd(eng, src_md, w_md, dst_md, attr);
    dnnl::matmul prim(pd);

    size_t scratchpad = (size_t)pd.scratchpad_desc().get_size();
    void* scratch = sycl::malloc_device(scratchpad ? scratchpad : 1, q);
    dnnl::memory scratch_mem(pd.scratchpad_desc(), eng, scratch);
    std::printf("scratchpad: %.1f MiB, impl: %s\n", scratchpad / 1048576.0,
                pd.impl_info_str());

    auto run = [&]() {
        dnnl::sycl_interop::execute(prim, strm,
            {{DNNL_ARG_SRC, src_mem}, {DNNL_ARG_WEIGHTS, w_mem},
             {DNNL_ARG_DST, dst_mem}, {DNNL_ARG_SCRATCHPAD, scratch_mem}});
        strm.wait();
    };

    for (int i = 0; i < 3; ++i) run();  // warm up (XMX JIT inside oneDNN)

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) run();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;

    const double flops = 2.0 * M * N * K;
    std::printf("M=%d N=%d K=%d  %.3f ms  %.1f TFLOPS  (%.0f tok/s prefill equivalent)\n",
                M, N, K, sec * 1e3, flops / sec / 1e12, M / sec);
    return 0;
}
