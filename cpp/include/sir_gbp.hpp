#pragma once
#include "common.hpp"
#include "graph.hpp"
#include "sir.hpp"

namespace sir {

struct GBPParams {
    int max_iters = 3000;
    ld tol = 1e-10L;
    ld damping = 0.5L;
};

struct GBPResult {
    vector<vld> P_t;   // P_t[i][tau], tau=0..T, indice T+1 = t_i>T
    vld P_seed;
    vld P_S, P_I, P_R;
    bool converged = false;
    int iters = 0;
    ld residual = 0.0L;
};

// GBP/PTC sobre el grafo ingenuo con regiones de arista (tarea01.tex, nivel R1).
// Mantiene s y g explicitos y NO introduce t' = t+s.
GBPResult gbp(const Graph& G, const Params& p, const Observation& obs,
              const GBPParams& gp = GBPParams{});

} // namespace sir
