#pragma once
#include "common.hpp"
#include "graph.hpp"
#include "sir.hpp"

namespace sir {

struct BPParams {
    int max_iters = 3000;
    ld tol = 1e-10L;
    ld damping = 0.5L; // 0 = sin damping, ->1 = muy conservador

    // Energia libre de Bethe (opcional). El coste de la creencia de nodo crece
    // como D^grado; se limita el grado para no explotar.
    bool compute_free_energy = false;
    int fe_max_degree = 2;
};

struct BPResult {
    vector<vld> P_t;   // P_t[i][tau], tau=0..T, indice T+1 = t_i>T
    vld P_seed;        // P(t_i = 0)
    vld P_S, P_I, P_R; // P(estado en T)
    bool converged = false;
    int iters = 0;
    ld residual = 0.0L;

    // Aproximacion de -ln Z por la energia libre de Bethe.
    ld logZ = 0.0L;
    bool fe_computed = false;
};

// BP en el modelo efectivo de Altarelli et al. (factor graph desenredado).
// Es el nivel R1: exacto en arboles, aproximado en redes con ciclos.
BPResult bp(const Graph& G, const Params& p, const Observation& obs,
            const BPParams& bp_par = BPParams{});

} // namespace sir
