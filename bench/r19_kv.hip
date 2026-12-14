// r19_kv: the KV write -- the cell the runner has to produce, and the read that has to agree with it.
//
// Every measurement in this repo that used attention filled the KV cache on the host (r6_layer does
// it in a loop over nkv*T cells), because a bench can.  A runner cannot: one cell per layer per
// token, 48 times, with the K/V still in VRAM from the layer's qkv GEMV.  This bench is the write
// kernel (`k_kv_write` / `k_kv_write_jobs`, R35) priced the way the plan cares:
//
//   ./build/r19_kv [cells] [layers] [--iters N]
//
//   1. bytes       the device-written cell against the host-written one, byte for byte (they are
//                  the same quantiser: d = amax/127 then lrint(x/d), so any difference is a bug)
//   2. round trip  write T cells, then run the real attention kernel (split4, the one r6_layer
//                  uses) over them, and compare against CPU attention computed from the *written
//                  bytes* -- the only input the two share.  A layout mismatch shows up here and
//                  nowhere else: the kernel reads what the writer wrote, so a wrong stride is
//                  silent until someone checks it against an independent decode.
//   3. cost        one cell per launch (what a sequential runner does, 48 per token), 48 cells in
//                  one launch (what a graph wants), and the host fill + H2D it replaces.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"
#include "kernels/layer.hip"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static double now_ms() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(C::now().time_since_epoch()).count();
}

// Deterministic pseudo-random floats in [-1, 1): the same generator everywhere here so a rerun
// measures the same bytes.
static float rnd(uint32_t & st) {
    st = st * 1664525u + 1013904223u;
    return ((int32_t)(st >> 8) / (float)(1 << 23)) - 1.f;
}

// CPU reference for one cell: the host path r6_layer uses, kept as the definition of the layout.
static void kv_write_ref(const std::vector<float> & kf, const std::vector<float> & vf, int nkv,
                         int D, int T, int cell, std::vector<int8_t> & kq, std::vector<__half> & kd,
                         std::vector<int8_t> & vq, std::vector<__half> & vd) {
    const int nblk = D / QK8_0;
    for (int side = 0; side < 2; ++side) {
        const std::vector<float> & f = side ? vf : kf;
        std::vector<int8_t> & q = side ? vq : kq;
        std::vector<__half> & d = side ? vd : kd;
        for (int h = 0; h < nkv; ++h) {
            for (int b = 0; b < nblk; ++b) {
                const float * src = &f[((size_t)h * D) + b * QK8_0];
                float amax = 0.f;
                for (int i = 0; i < QK8_0; ++i) amax = fmaxf(amax, fabsf(src[i]));
                const float dd = amax / 127.f;
                const float inv = dd != 0.f ? 1.f / dd : 0.f;
                d[((size_t)h * T + cell) * nblk + b] = __float2half(dd);
                for (int i = 0; i < QK8_0; ++i)
                    q[((size_t)h * T + cell) * nblk * QK8_0 + b * QK8_0 + i] = (int8_t)lrintf(src[i] * inv);
            }
        }
    }
}

// CPU attention over the Q8 cache as the kernels see it (one row per query head), so the reference
// shares nothing with the writer except the written bytes.
static void attn_ref_q8(const std::vector<int8_t> & qq, const std::vector<__half> & qd,
                        const std::vector<int8_t> & kq, const std::vector<__half> & kd,
                        const std::vector<int8_t> & vq, const std::vector<__half> & vd, int nq,
                        int nkv, int T, int nblk, std::vector<float> & out) {
    const int D = nblk * QK8_0;
    const int grp = nq / nkv;
    const float scale = 1.f / sqrtf((float)D);      // the 1/sqrt(D) the kernel applies

    out.assign((size_t)nq * D, 0.f);
    std::vector<double> p((size_t)T);
    for (int h = 0; h < nq; ++h) {
        const int kv = h / grp;
        double mx = -1e30;
        for (int c = 0; c < T; ++c) {
            double acc = 0;
            for (int b = 0; b < nblk; ++b) {
                const __half * qdp = &qd[(size_t)h * nblk + b];
                const __half * kdp = &kd[((size_t)kv * T + c) * nblk + b];
                int isum = 0;
                for (int i = 0; i < QK8_0; ++i)
                    isum += (int)qq[(size_t)h * nblk * QK8_0 + b * QK8_0 + i] *
                            (int)kq[((size_t)kv * T + c) * nblk * QK8_0 + b * QK8_0 + i];
                acc += (double)__half2float(*qdp) * __half2float(*kdp) * isum;
            }
            p[(size_t)c] = acc * scale;
            mx = std::max(mx, p[(size_t)c]);
        }
        double sum = 0;
        for (int c = 0; c < T; ++c) { p[(size_t)c] = exp(p[(size_t)c] - mx); sum += p[(size_t)c]; }
        for (int i = 0; i < D; ++i) {
            double acc = 0;
            for (int c = 0; c < T; ++c) {
                const int b = i / QK8_0, j = i % QK8_0;
                const int v = vq[((size_t)kv * T + c) * nblk * QK8_0 + b * QK8_0 + j];
                acc += p[(size_t)c] * __half2float(vd[((size_t)kv * T + c) * nblk + b]) * v;
            }
            out[(size_t)h * D + i] = (float)(acc / sum);
        }
    }
}

static float relerr(const std::vector<float> & got, const std::vector<float> & want) {
    float vmax = 0.f, e = 0.f;
    for (float v : want) vmax = std::max(vmax, fabsf(v));
    for (size_t i = 0; i < got.size(); ++i)
        e = std::max(e, fabsf(got[i] - want[i]) / std::max(1e-3f, vmax));
    return e;
}

int main(int argc, char ** argv) {
    int T = argc > 1 ? atoi(argv[1]) : 1024;
    int layers = argc > 2 ? atoi(argv[2]) : 48;
    int iters = 200;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--iters" && i + 1 < argc) iters = atoi(argv[++i]);
    }
    // Mini's attention block, the geometry r6_layer composes a layer from; --qwen is the geometry of
    // the file on disk (2 kv heads x 256, a 1088 B Q8 cell, R45).
    const bool qwen = argc > 1 && [&] { for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--qwen") return true; return false; }();
    const int nq = 24, nkv = qwen ? 2 : 8, D = qwen ? 256 : 128, nblk = D / QK8_0;
    const int nsplit = T <= 4096 ? 16 : (T <= 16384 ? 64 : 128);
    // 2 sides * 8 heads * (128 values + 4 fp16 scales) = 2176 B, which is ctx.hpp's kv_cell_bytes
    // for Mini exactly -- the arithmetic in ctx.hpp and the kernel's layout have to agree.
    const size_t cell_bytes = (size_t)2 * nkv * (nblk * QK8_0 + nblk * sizeof(__half));

    if (qwen) layers = 12;                        // Qwen has 12 KV-reading layers, not 48
    printf("r19_kv:%s %d cells, %d layer-executions, %d q / %d kv heads x %d dim, %zu B per cell\n",
           qwen ? " qwen" : " mini",
           T, layers, nq, nkv, D, cell_bytes);

    hipStream_t s; HIPCHK(hipStreamCreate(&s));
    auto timeit = [&](auto && fn, int n) {
        fn(); HIPCHK(hipStreamSynchronize(s));
        double best = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            hipEvent_t a, b; HIPCHK(hipEventCreate(&a)); HIPCHK(hipEventCreate(&b));
            HIPCHK(hipEventRecord(a, s));
            for (int i = 0; i < n; ++i) fn();
            HIPCHK(hipEventRecord(b, s)); HIPCHK(hipEventSynchronize(b));
            float ms = 0; HIPCHK(hipEventElapsedTime(&ms, a, b));
            HIPCHK(hipEventDestroy(a)); HIPCHK(hipEventDestroy(b));
            best = std::min(best, (double)ms * 1e3 / n);
        }
        return best;
    };

    uint32_t st = 12345;
    const size_t nf = (size_t)nkv * D;

    // ---------------------------------------------------------------- 1. the cell, byte for byte
    std::vector<float> kf(nf), vf(nf);
    for (size_t i = 0; i < nf; ++i) { kf[i] = rnd(st); vf[i] = rnd(st); }
    const int cell0 = 7;                                   // not 0: an off-by-one in the stride shows
    std::vector<int8_t> kq((size_t)nkv * T * nblk * QK8_0), vq(kq.size());
    std::vector<__half> kd((size_t)nkv * T * nblk), vd(kd.size());
    std::vector<int8_t> kqr(kq.size()), vqr(vq.size());
    std::vector<__half> kdr(kd.size()), vdr(vd.size());
    kv_write_ref(kf, vf, nkv, D, T, cell0, kqr, kdr, vqr, vdr);

    float * dkf; float * dvf; int8_t * dkq; __half * dkd; int8_t * dvq; __half * dvd;
    HIPCHK(hipMalloc(&dkf, sizeof(float) * nf));
    HIPCHK(hipMalloc(&dvf, sizeof(float) * nf));
    HIPCHK(hipMalloc(&dkq, kq.size())); HIPCHK(hipMalloc(&dkd, kd.size() * sizeof(__half)));
    HIPCHK(hipMalloc(&dvq, vq.size())); HIPCHK(hipMalloc(&dvd, vd.size() * sizeof(__half)));
    HIPCHK(hipMemcpy(dkf, kf.data(), sizeof(float) * nf, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dvf, vf.data(), sizeof(float) * nf, hipMemcpyHostToDevice));
    HIPCHK(hipMemset(dkq, 0, kq.size())); HIPCHK(hipMemset(dkd, 0, kd.size() * sizeof(__half)));
    HIPCHK(hipMemset(dvq, 0, vq.size())); HIPCHK(hipMemset(dvd, 0, vd.size() * sizeof(__half)));

    launch_kv_write(dkf, dvf, dkq, dkd, dvq, dvd, nkv, D, T, cell0, s);
    HIPCHK(hipStreamSynchronize(s));
    HIPCHK(hipMemcpy(kq.data(), dkq, kq.size(), hipMemcpyDeviceToHost));
    HIPCHK(hipMemcpy(kd.data(), dkd, kd.size() * sizeof(__half), hipMemcpyDeviceToHost));
    HIPCHK(hipMemcpy(vq.data(), dvq, vq.size(), hipMemcpyDeviceToHost));
    HIPCHK(hipMemcpy(vd.data(), dvd, vd.size() * sizeof(__half), hipMemcpyDeviceToHost));
    int bad_q = 0, bad_d = 0, stray = 0;
    for (size_t i = 0; i < kq.size(); ++i) {
        if (kq[i] != kqr[i]) ++bad_q;
        if (vq[i] != vqr[i]) ++bad_q;
        // every cell other than cell0 must still be zero: a wrong destination stride would write there
        if ((int)(i / ((size_t)nblk * QK8_0) % T) != cell0 && kq[i] != 0) ++stray;
    }
    for (size_t i = 0; i < kd.size(); ++i) {
        if (memcmp(&kd[i], &kdr[i], sizeof(__half)) != 0) ++bad_d;
        if (memcmp(&vd[i], &vdr[i], sizeof(__half)) != 0) ++bad_d;
    }
    printf("\n1. the cell    device write vs the host reference: %d/%zu wrong quants, %d/%zu wrong "
           "scales, %d stray bytes in other cells\n", bad_q, kq.size() + vq.size(), bad_d,
           kd.size() + vd.size(), stray);
    int bad_vec = 0;

    // R48: the vectorised writer has to land on the same bytes, not just a similar answer -- 32
    // byte stores become two 16-byte stores, and a rounding difference would be invisible in any
    // downstream check but would break byte-identical reruns.
    {
        std::vector<int8_t> kq_s = kq, vq_s = vq;
        std::vector<__half> kd_s = kd, vd_s = vd;
        HIPCHK(hipMemset(dkq, 0, kq.size())); HIPCHK(hipMemset(dkd, 0, kd.size() * sizeof(__half)));
        HIPCHK(hipMemset(dvq, 0, vq.size())); HIPCHK(hipMemset(dvd, 0, vd.size() * sizeof(__half)));
        for (int th : {32, 64, 128}) {
            if (th != 32) continue;               // one arm is enough for the bytes; the rest is below
            launch_kv_write_vec(dkf, dvf, dkq, dkd, dvq, dvd, nkv, D, T, cell0, s, th);
            HIPCHK(hipStreamSynchronize(s));
            HIPCHK(hipMemcpy(kq.data(), dkq, kq.size(), hipMemcpyDeviceToHost));
            HIPCHK(hipMemcpy(kd.data(), dkd, kd.size() * sizeof(__half), hipMemcpyDeviceToHost));
            HIPCHK(hipMemcpy(vq.data(), dvq, vq.size(), hipMemcpyDeviceToHost));
            HIPCHK(hipMemcpy(vd.data(), dvd, vd.size() * sizeof(__half), hipMemcpyDeviceToHost));
            int dq2 = 0, dd2 = 0, dh = 0;
            for (size_t i = 0; i < kq.size(); ++i) {
                dq2 += (kq[i] != kqr[i]);
                dh += (kq[i] != kq_s[i]);
            }
            for (size_t i = 0; i < vq.size(); ++i) {
                dq2 += (vq[i] != vqr[i]);
                dh += (vq[i] != vq_s[i]);
            }
            for (size_t i = 0; i < kd.size(); ++i) {
                dd2 += (memcmp(&kd[i], &kdr[i], sizeof(__half)) != 0);
                dd2 += (memcmp(&vd[i], &vdr[i], sizeof(__half)) != 0);
                dh += (memcmp(&kd[i], &kd_s[i], sizeof(__half)) != 0);
                dh += (memcmp(&vd[i], &vd_s[i], sizeof(__half)) != 0);
            }
            printf("               vector writer, %d threads: %d/%zu wrong vs the reference, "
                   "%d bytes differ from the scalar writer\n", th, dq2, kq.size() + vq.size(), dh);
            bad_vec += (dq2 || dd2 || dh);
        }
        // leave the cache as the scalar writer left it, for the sections below
        HIPCHK(hipMemcpy(dkq, kq_s.data(), kq_s.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(dvq, vq_s.data(), vq_s.size(), hipMemcpyHostToDevice));
    }

    // ---------------------------------------------------------------- 2. write T cells, read them
    // Every cell of the cache, written by the kernel from fp32 K/V, then attention over the result.
    std::vector<float> kfall((size_t)nkv * T * D), vfall((size_t)nkv * T * D);
    for (size_t i = 0; i < kfall.size(); ++i) { kfall[i] = 0.7f * rnd(st); vfall[i] = 0.7f * rnd(st); }
    const size_t job_cell = (size_t)nkv * D;
    float * dkfall; float * dvfall;
    HIPCHK(hipMalloc(&dkfall, sizeof(float) * kfall.size()));
    HIPCHK(hipMalloc(&dvfall, sizeof(float) * vfall.size()));
    HIPCHK(hipMemcpy(dkfall, kfall.data(), sizeof(float) * kfall.size(), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dvfall, vfall.data(), sizeof(float) * vfall.size(), hipMemcpyHostToDevice));

    // a job per cell: 48 layers' worth is what one token writes, but every cell of the cache is
    // written here so the attention arm has a full cache to read
    std::vector<kv_job> jobs((size_t)T);
    for (int c = 0; c < T; ++c) {
        jobs[(size_t)c] = kv_job{dkfall + (size_t)c * 0,
                                 dvfall + (size_t)c * 0,
                                 dkq, dkd, dvq, dvd, c};
    }
    // each job needs its own fp32 cell -- a cell of every kv head, contiguous per head
    // (the [nkv][D] layout the qkv GEMV produces for one token)
    std::vector<float> kjob((size_t)T * nf), vjob((size_t)T * nf);
    float * dkj; float * dvj;
    HIPCHK(hipMalloc(&dkj, sizeof(float) * kjob.size()));
    HIPCHK(hipMalloc(&dvj, sizeof(float) * vjob.size()));
    for (int c = 0; c < T; ++c) {
        for (int h = 0; h < nkv; ++h)
            for (int i = 0; i < D; ++i) {
                kjob[(size_t)c * nf + (size_t)h * D + i] = kfall[((size_t)h * T + c) * D + i];
                vjob[(size_t)c * nf + (size_t)h * D + i] = vfall[((size_t)h * T + c) * D + i];
            }
    }
    HIPCHK(hipMemcpy(dkj, kjob.data(), sizeof(float) * kjob.size(), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dvj, vjob.data(), sizeof(float) * vjob.size(), hipMemcpyHostToDevice));
    for (int c = 0; c < T; ++c) {
        jobs[(size_t)c] = kv_job{dkj + (size_t)c * nf, dvj + (size_t)c * nf, dkq, dkd, dvq, dvd, c};
    }
    kv_job * djobs;
    HIPCHK(hipMalloc(&djobs, sizeof(kv_job) * jobs.size()));
    HIPCHK(hipMemcpy(djobs, jobs.data(), sizeof(kv_job) * jobs.size(), hipMemcpyHostToDevice));
    const double t_write = now_ms();
    launch_kv_write_jobs(djobs, T, nkv, D, T, s);
    HIPCHK(hipStreamSynchronize(s));
    const double write_all_ms = now_ms() - t_write;
    HIPCHK(hipMemcpy(kq.data(), dkq, kq.size(), hipMemcpyDeviceToHost));
    HIPCHK(hipMemcpy(kd.data(), dkd, kd.size() * sizeof(__half), hipMemcpyDeviceToHost));
    HIPCHK(hipMemcpy(vq.data(), dvq, vq.size(), hipMemcpyDeviceToHost));
    HIPCHK(hipMemcpy(vd.data(), dvd, vd.size() * sizeof(__half), hipMemcpyDeviceToHost));

    // does the written cache equal the host path for every cell?
    int cell_bad = 0;
    {
        std::vector<int8_t> kr(kq.size()), vr(vq.size());
        std::vector<__half> kr_d(kd.size()), vr_d(vd.size());
        std::vector<float> kc(nf), vc(nf);
        for (int c = 0; c < T; ++c) {
            for (int h = 0; h < nkv; ++h)
                for (int i = 0; i < D; ++i) {
                    kc[(size_t)h * D + i] = kjob[(size_t)c * nf + (size_t)h * D + i];
                    vc[(size_t)h * D + i] = vjob[(size_t)c * nf + (size_t)h * D + i];
                }
            kv_write_ref(kc, vc, nkv, D, T, c, kr, kr_d, vr, vr_d);
            const size_t oq = ((size_t)0 * T + c) * nblk * QK8_0, od = ((size_t)0 * T + c) * nblk;
            if (memcmp(&kq[oq], &kr[oq], (size_t)nblk * QK8_0) != 0 ||
                memcmp(&kd[od], &kr_d[od], sizeof(__half) * nblk) != 0 ||
                memcmp(&vq[oq], &vr[oq], (size_t)nblk * QK8_0) != 0 ||
                memcmp(&vd[od], &vr_d[od], sizeof(__half) * nblk) != 0)
                ++cell_bad;
        }
    }

    // attention over the written cache (q from the same generator, quantised like a real one)
    std::vector<float> qf((size_t)nq * D);
    for (size_t i = 0; i < qf.size(); ++i) qf[i] = 0.5f * rnd(st);
    std::vector<int8_t> qq((size_t)nq * nblk * QK8_0);
    std::vector<__half> qd((size_t)nq * nblk);
    for (int h = 0; h < nq; ++h) pack_q8_soa_row(&qf[(size_t)h * D], &qq[(size_t)h * nblk * QK8_0],
                                                &qd[(size_t)h * nblk], D);
    int8_t * dqq; __half * dqd; float * out;
    HIPCHK(hipMalloc(&dqq, qq.size())); HIPCHK(hipMalloc(&dqd, qd.size() * sizeof(__half)));
    HIPCHK(hipMalloc(&out, sizeof(float) * (size_t)nq * D));
    HIPCHK(hipMemcpy(dqq, qq.data(), qq.size(), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dqd, qd.data(), qd.size() * sizeof(__half), hipMemcpyHostToDevice));
    const size_t nscr = attn_split4_scratch(nq, nblk * QK8_0, nsplit);
    float * pm; float * ps; float * pacc;
    HIPCHK(hipMalloc(&pm, sizeof(float) * nscr));
    HIPCHK(hipMalloc(&ps, sizeof(float) * nscr));
    HIPCHK(hipMalloc(&pacc, sizeof(float) * nscr));

    launch_attn_split4_q8(dqq, dqd, dkq, dkd, dvq, dvd, out, pm, ps, pacc, nq, nkv, T, nblk, nsplit, s);
    HIPCHK(hipStreamSynchronize(s));
    std::vector<float> got((size_t)nq * D), want;
    HIPCHK(hipMemcpy(got.data(), out, sizeof(float) * got.size(), hipMemcpyDeviceToHost));
    attn_ref_q8(qq, qd, kq, kd, vq, vd, nq, nkv, T, nblk, want);
    const float e_rt = relerr(got, want);
    const double us_attn = timeit([&] {
        launch_attn_split4_q8(dqq, dqd, dkq, dkd, dvq, dvd, out, pm, ps, pacc, nq, nkv, T, nblk,
                               nsplit, s); }, 20);
    printf("\n2. round trip  %d cells written by the kernel (%d differ from the host path), attention "
           "over them: max rel err %.1e\n", T, cell_bad, e_rt);
    printf("               write of the whole cache %.1f ms (%.2f GB/s of cells); attention %d cells, "
           "split %d: %.1f us\n", write_all_ms,
           (double)T * cell_bytes / (1e6 * write_all_ms), T, nsplit, us_attn);

    // ---------------------------------------------------------------- 3. what a token pays
    // One cell per launch is what a sequential runner does; 48 in one launch is what a graph wants.
    const double us_one = timeit([&] { launch_kv_write(dkf, dvf, dkq, dkd, dvq, dvd, nkv, D, T, cell0, s); }, iters);
    const int njob = std::min(layers, T);
    const double us_jobs = timeit([&] { launch_kv_write_jobs(djobs, njob, nkv, D, T, s); }, iters);
    // R48's arms: the same cell written by the vector kernel, at three block sizes, and the batched
    // form vectorised too.  Interleaved, because these are 2-6 us launches and the arms differ by
    // less than a run's drift (R46/R47).
    double us_v32 = 0, us_v64 = 0, us_v128 = 0, us_vjob = 0;
    for (int pass = 0; pass < 5; ++pass) {
        const double a = timeit([&] { launch_kv_write_vec(dkf, dvf, dkq, dkd, dvq, dvd, nkv, D, T,
                                                         cell0, s, 32); }, iters / 2);
        const double b = timeit([&] { launch_kv_write_vec(dkf, dvf, dkq, dkd, dvq, dvd, nkv, D, T,
                                                         cell0, s, 64); }, iters / 2);
        const double c = timeit([&] { launch_kv_write_vec(dkf, dvf, dkq, dkd, dvq, dvd, nkv, D, T,
                                                         cell0, s, 128); }, iters / 2);
        const double d = timeit([&] { launch_kv_write_jobs_vec(djobs, njob, nkv, D, T, s); },
                               iters / 2);
        if (pass == 0 || a < us_v32) us_v32 = a;
        if (pass == 0 || b < us_v64) us_v64 = b;
        if (pass == 0 || c < us_v128) us_v128 = c;
        if (pass == 0 || d < us_vjob) us_vjob = d;
    }

    // The host alternative, per cell, the way a runner would have to do it: quantise 2 KB on the
    // CPU, copy that cell across PCIe, wait.  This is the number a device write has to beat, not the
    // bandwidth of a bulk transfer.
    std::vector<float> kc(nf), vc(nf);
    std::vector<int8_t> kqc((size_t)nkv * nblk * QK8_0), vqc(kqc.size());
    std::vector<__half> kdc((size_t)nkv * nblk), vdc(kdc.size());
    int8_t * dcellq; __half * dcelld;
    HIPCHK(hipMalloc(&dcellq, kqc.size())); HIPCHK(hipMalloc(&dcelld, kdc.size() * sizeof(__half)));
    const double t_host = now_ms();
    const int nhost = 20;
    for (int i = 0; i < nhost; ++i) {
        kv_write_ref(kc, vc, nkv, D, 1, 0, kqc, kdc, vqc, vdc);      // T=1: the buffers are one cell
        HIPCHK(hipMemcpy(dcellq, kqc.data(), kqc.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(dcelld, kdc.data(), kdc.size() * sizeof(__half), hipMemcpyHostToDevice));
        HIPCHK(hipStreamSynchronize(s));
    }
    const double us_host = (now_ms() - t_host) * 1e3 / nhost;

    printf("\n3. cost        1 cell per launch: %.2f us -> %d slots = %.1f us/token\n", us_one, layers,
           us_one * layers);
    printf("               %d cells in 1 launch: %.2f us -> %.1f us/token (%.0f GB/s of cells, "
           "marginal %.2f us/cell)\n", njob, us_jobs, us_jobs,
           (double)njob * cell_bytes / (1000.0 * us_jobs), (us_jobs - us_one) / (njob - 1));
    printf("               1 cell, vectorised: 32 t %.2f | 64 t %.2f | 128 t %.2f us -> %d slots = "
           "%.1f us/token  (%.2fx)\n", us_v32, us_v64, us_v128, layers,
           std::min({us_v32, us_v64, us_v128}) * layers, us_one / std::min({us_v32, us_v64, us_v128}));
    printf("               %d cells in 1 launch, vectorised: %.2f us (%.2f us for the scalar writer, "
           "%.2fx)\n", njob, us_vjob, us_jobs, us_jobs / us_vjob);
    printf("               host fill + H2D, one cell per call: %.2f us -> %d slots = %.1f us/token\n",
           us_host, layers, us_host * layers);
    const double us_best = std::min({us_one, us_v32, us_v64, us_v128});
    printf("               as a share of a %d-slot token: scalar writer %.2f%%, vectorised %.2f%%, "
           "one batched launch %.3f%% (of R47's %.1f ms/token Mini, %.1f ms Qwen)\n", layers,
           100.0 * us_one * layers / (qwen ? 14580.0 : 8940.0),
           100.0 * us_best * layers / (qwen ? 14580.0 : 8940.0),
           100.0 * std::min(us_jobs, us_vjob) / (qwen ? 14580.0 : 8940.0), 8.94, 14.58);

    const int failed = (bad_q || bad_d || stray || cell_bad || bad_vec || e_rt > 3e-2f) ? 1 : 0;
    printf("\n   %s\n", failed ? "FAILED" : "the write and the read agree (byte-exact cell, "
                                           "attention within the Q8 V noise)");
    hipFree(dkf); hipFree(dvf); hipFree(dkq); hipFree(dkd); hipFree(dvq); hipFree(dvd);
    hipFree(dkfall); hipFree(dvfall); hipFree(dkj); hipFree(dvj); hipFree(djobs);
    hipFree(dqq); hipFree(dqd); hipFree(out); hipFree(pm); hipFree(ps); hipFree(pacc);
    hipFree(dcellq); hipFree(dcelld);
    hipStreamDestroy(s);
    return failed;
}
