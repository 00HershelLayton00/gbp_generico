#pragma once
#include "common.hpp"
#include "graph.hpp"
#include "sir.hpp"

namespace sir {

// Parametros del motor GBP/PTC "real": mensajes de 6 componentes sobre el
// bloque B_ij = {t_i,t_j,g_i,g_j,s_ij,s_ji}, SIN replicar variables ni pasar al
// modelo efectivo. Es una implementacion de referencia (lenta): el coste crece
// como (T+2)^6 por mensaje y la marginalizacion de R_i es exponencial en el
// grado, por lo que solo es practica para T y redes pequenas.
struct GBPRealParams {
    int max_iters = 3000;
    ld tol = 1e-10L;
    ld damping = 0.5L;

    // Si es true, tras converger comprueba numericamente que el mensaje de 6
    // componentes depende solo del triplete (t_i, t_j+s_ji, g_i), es decir,
    // que es constante sobre las fibras (independiente de s_ij, g_j).
    bool check_support = true;
};

struct GBPRealResult {
    vector<vld> P_t;     // P_t[i][tau], tau=0..T, indice T+1 = t_i>T
    vld P_seed;          // P(t_i = 0)
    vld P_S, P_I, P_R;   // P(estado en T)
    bool converged = false;
    int iters = 0;
    ld residual = 0.0L;

    // Diagnostico del lema de soporte.
    bool support_ok = false;
    ld support_max_dev = 0.0L; // max desviacion relativa sobre una fibra
};

// GBP/PTC sobre las regiones originales R_i (nodo) y B_ij (arista), con
// variables explicitas t, g, s y sin introducir t' = t+s.
GBPRealResult gbp_real(const Graph& G, const Params& p, const Observation& obs,
                       const GBPRealParams& gp = GBPRealParams{});

} // namespace sir
