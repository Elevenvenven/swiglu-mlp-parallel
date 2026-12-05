// Parallel SwiGLU variants (issues #6 and #7).
//
//   swiglu_omp        #6  OpenMP over weight rows, tokens in the inner loop
//   swiglu_omp_simd   #7A + 8 independent accumulators per dot product (SIMD)
//   swiglu_omp_block  #7B + 4 tokens share every weight load (register blocking)
//
// All three build without -fopenmp too: the pragmas are then ignored and the
// code runs on one thread, so `g++ -O3 -std=c++17 code/*.cpp` keeps working.
#include "swiglu.h"

#include <cmath>

namespace swiglu {
namespace {

inline float silu_mul(float g, float u) { return (g / (1.f + std::exp(-g))) * u; }

// ---------------------------------------------------------------------------
// The two phases every variant shares.
//
// Phase 1: h[t][i] = SiLU(W_gate[i] . x[t]) * (W_up[i] . x[t])   (rows i of d_ff)
// Phase 2: out[t][r] = W_down[r] . h[t]                            (rows r of d_model)
//
// Phase 2 needs the whole h of a token, so there is a barrier in between. The
// fused serial code avoided storing h; here it is a [T][d_ff] buffer (360 KB at
// T=16), which is the price of splitting rows across threads.
//
// Loop order is the point of #6: the outer, parallel loop is over weight ROWS,
// and the token loop sits inside it. A row is 8 KB (2048 floats) or 22 KB (5632),
// so it stays in L1/L2 while all T tokens use it: each weight leaves DRAM once
// per call instead of once per token.
// ---------------------------------------------------------------------------

// ----- #6: plain loops, same summation order as swiglu_serial ---------------

void gateup_plain(const float* wg, const float* wu, const float* xt, int H,
                  float& g, float& u) {
  g = 0.f;
  u = 0.f;
  for (int k = 0; k < H; ++k) {
    g += wg[k] * xt[k];
    u += wu[k] * xt[k];
  }
}

float dot_plain(const float* w, const float* v, int n) {
  float acc = 0.f;
  for (int i = 0; i < n; ++i) acc += w[i] * v[i];
  return acc;
}

// ----- #7A / #7B: L lanes x TB tokens of independent accumulators -----------
//
// L = 8 lanes: the sum is split into 8 interleaved partial sums
//   lane j adds elements j, j+8, j+16, ...
// The 8 chains do not depend on each other, so the compiler turns the j-loop
// into vector FMAs (2 x 128-bit on Grace, 1 x 256-bit with AVX2) and the
// 4-cycle FMA latency no longer serialises the loop. This changes the FP
// addition order, so results differ from serial in the last bits; the FP64
// self-check is what decides correctness.
//
// TB tokens: every weight vector loaded for lanes [k, k+L) is used for TB
// tokens before the next one is loaded. TB = 1 is plan A, TB = 4 is plan B.
constexpr int L = 8;

template <int TB>
void gateup_lanes(const float* wg, const float* wu, const float* const* xr,
                  int H, float* g_out, float* u_out) {
  float g[TB][L] = {};
  float u[TB][L] = {};
  int k = 0;
  for (; k + L <= H; k += L) {
    for (int tb = 0; tb < TB; ++tb) {
      const float* xk = xr[tb] + k;
      for (int j = 0; j < L; ++j) {
        g[tb][j] += wg[k + j] * xk[j];
        u[tb][j] += wu[k + j] * xk[j];
      }
    }
  }
  for (int tb = 0; tb < TB; ++tb) {
    float gs = 0.f, us = 0.f;
    for (int j = 0; j < L; ++j) {
      gs += g[tb][j];
      us += u[tb][j];
    }
    for (int kk = k; kk < H; ++kk) {  // tail when H is not a multiple of L
      gs += wg[kk] * xr[tb][kk];
      us += wu[kk] * xr[tb][kk];
    }
    g_out[tb] = gs;
    u_out[tb] = us;
  }
}

template <int TB>
void dot_lanes(const float* w, const float* const* vr, int n, float* out) {
  float acc[TB][L] = {};
  int i = 0;
  for (; i + L <= n; i += L) {
    for (int tb = 0; tb < TB; ++tb) {
      const float* vi = vr[tb] + i;
      for (int j = 0; j < L; ++j) acc[tb][j] += w[i + j] * vi[j];
    }
  }
  for (int tb = 0; tb < TB; ++tb) {
    float s = 0.f;
    for (int j = 0; j < L; ++j) s += acc[tb][j];
    for (int ii = i; ii < n; ++ii) s += w[ii] * vr[tb][ii];
    out[tb] = s;
  }
}

// Runs one row for all T tokens: TB at a time, then one at a time for the rest.
template <int TB>
void gateup_row(const float* wg, const float* wu, const MatrixF32& x,
                MatrixF32& h, int i) {
  const int T = x.rows, H = x.cols;
  int t = 0;
  for (; t + TB <= T; t += TB) {
    const float* xr[TB];
    for (int tb = 0; tb < TB; ++tb) xr[tb] = x.row(t + tb);
    float g[TB], u[TB];
    gateup_lanes<TB>(wg, wu, xr, H, g, u);
    for (int tb = 0; tb < TB; ++tb) h.at(t + tb, i) = silu_mul(g[tb], u[tb]);
  }
  for (; t < T; ++t) {
    const float* xr[1] = {x.row(t)};
    float g, u;
    gateup_lanes<1>(wg, wu, xr, H, &g, &u);
    h.at(t, i) = silu_mul(g, u);
  }
}

template <int TB>
void down_row(const float* wd, const MatrixF32& h, MatrixF32& out, int r) {
  const int T = h.rows, I = h.cols;
  int t = 0;
  for (; t + TB <= T; t += TB) {
    const float* hr[TB];
    for (int tb = 0; tb < TB; ++tb) hr[tb] = h.row(t + tb);
    float o[TB];
    dot_lanes<TB>(wd, hr, I, o);
    for (int tb = 0; tb < TB; ++tb) out.at(t + tb, r) = o[tb];
  }
  for (; t < T; ++t) {
    const float* hr[1] = {h.row(t)};
    dot_lanes<1>(wd, hr, I, &out.at(t, r));
  }
}

// Kind: 0 = #6 plain, 1 = #7A lanes, 4 = #7B lanes + 4-token blocking.
template <int Kind>
void swiglu_parallel(const MatrixF32& x, const Weights& w, MatrixF32& out) {
  const int T = x.rows;
  const int H = x.cols;
  const int I = static_cast<int>(w.gate.size() / std::size_t(H));

  out = MatrixF32(T, H);
  MatrixF32 h(T, I);

#pragma omp parallel
  {
    // Phase 1: d_ff = 5632 rows split across threads (~78 rows each on 72 cores).
#pragma omp for schedule(static)
    for (int i = 0; i < I; ++i) {
      const float* wg = w.gate.data() + std::size_t(i) * H;
      const float* wu = w.up.data() + std::size_t(i) * H;
      if constexpr (Kind == 0) {
        for (int t = 0; t < T; ++t) {
          float g, u;
          gateup_plain(wg, wu, x.row(t), H, g, u);
          h.at(t, i) = silu_mul(g, u);
        }
      } else {
        gateup_row<Kind>(wg, wu, x, h, i);
      }
    }
    // Implicit barrier here: phase 2 reads every h[t][*].

    // Phase 2: d_model = 2048 rows split across threads (~28 rows each).
#pragma omp for schedule(static)
    for (int r = 0; r < H; ++r) {
      const float* wd = w.down.data() + std::size_t(r) * I;
      if constexpr (Kind == 0) {
        for (int t = 0; t < T; ++t) out.at(t, r) = dot_plain(wd, h.row(t), I);
      } else {
        down_row<Kind>(wd, h, out, r);
      }
    }
  }
}

}  // namespace

void swiglu_omp(const MatrixF32& x, const Weights& w, MatrixF32& out) {
  swiglu_parallel<0>(x, w, out);
}
void swiglu_omp_simd(const MatrixF32& x, const Weights& w, MatrixF32& out) {
  swiglu_parallel<1>(x, w, out);
}
void swiglu_omp_block(const MatrixF32& x, const Weights& w, MatrixF32& out) {
  swiglu_parallel<4>(x, w, out);
}

}  // namespace swiglu
