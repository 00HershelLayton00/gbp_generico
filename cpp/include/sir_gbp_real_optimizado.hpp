#pragma once
#include "common.hpp"
#include "graph.hpp"
#include "sir.hpp"

namespace sir {

// Parametros del motor GBP/PTC optimizado. La interfaz es analoga a la de
// sir_gbp_real.hpp para poder comparar ambos motores.
struct GBPRealOptParams {
    int max_iters = 3000;
    ld tol = 1e-10L;
    ld damping = 0.5L;

    // El motor compacto impone el soporte del lema por construccion. El flag se
    // conserva por compatibilidad; cuando es true se reporta soporte exacto.
    bool check_support = true;
};

struct GBPRealOptResult {
    vector<vld> P_t;     // P_t[i][tau], tau=0..T, indice T+1 = t_i>T
    vld P_seed;
    vld P_S, P_I, P_R;
    bool converged = false;
    int iters = 0;
    ld residual = 0.0L;
    bool support_ok = false;
    ld support_max_dev = 0.0L;
};

// GBP/PTC sobre las regiones reales R_i y B_ij, con mensajes de seis
// componentes H_{i->j}(t_i,t_j,g_i,g_j,s_ij,s_ji), pero almacenados en la forma
// compacta que resulta del lema de soporte:
//   H_{i->j} depende solo de (t_i, a_{j->i}=t_j+s_ji, g_i),
// y como funcion de la llegada a_{j->i} tiene estructura escalonada (cero /
// valor en t_i-1 / valor para >= t_i).
//
// No se construye el modelo efectivo: se siguen usando las regiones R_i,B_ij y
// los factores Omega_{ij} de la posterior original, agrupados en kernels de
// llegada. Coste por iteracion O(m (T+2)^3) y memoria O(m (T+2)^3), frente a
// O(m (T+2)^6) del motor de seis componentes explicito.
GBPRealOptResult gbp_real_optimizado(const Graph& G, const Params& p,
                                     const Observation& obs,
                                     const GBPRealOptParams& gp = GBPRealOptParams{});

} // namespace sir
