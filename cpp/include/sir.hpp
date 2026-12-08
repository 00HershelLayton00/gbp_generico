#pragma once
#include "common.hpp"
#include "graph.hpp"

namespace sir {

// Estados observados en el tiempo T.
enum Obs : int { S = 0, I = 1, R = 2, UNKNOWN = -1 };

// Parametros del modelo SIR en tiempo discreto (Altarelli et al.).
//   lambda : prob. de transmision por paso y por arista (homogenea por defecto)
//   mu     : prob. de recuperacion por paso (homogenea por defecto)
//   gamma  : prob. a priori de que un nodo sea semilla
//   T      : tiempo de observacion
// Los vectores lam / mu_i / gamma_i permiten heterogeneidad; si estan vacios
// se usan los valores homogeneos.
struct Params {
    ld lambda = 0.5L;
    ld mu = 0.5L;
    ld gamma = 0.05L;
    int T = 5;

    vvld lam;    // lam[u][v]; si vacio, homogeneo
    vld mu_i;    // mu_i[i];    si vacio, homogeneo
    vld gamma_i; // gamma_i[i]; si vacio, homogeneo

    ld lam_of(int u, int v) const;
    ld mu_of(int i) const;
    ld gamma_of(int i) const;
};

// Una realizacion del modelo: tiempos de infeccion t_i, duraciones de
// recuperacion g_i, semillas, retardos s_{u->v} y estados observados en T.
struct Trajectory {
    vll t;        // t_i; INF_TIME si el nodo nunca se infecta
    vll g;        // g_i; INF_TIME si nunca se recupera
    vll seed;     // 1 si x_i^0 = I
    vll stateT;   // Obs en el tiempo T
    vvll s;       // s[u][v] = retardo de u a v; INF_TIME si no transmite
};

struct Observation {
    vector<int> state; // Obs por nodo; UNKNOWN permitido
};

// Simula una realizacion exacta del modelo basado en retardos:
//   1) semillas ~ Bernoulli(gamma_i);
//   2) g_i ~ Geometrica(mu_i);
//   3) s_{u->v} ~ omega(.|g_u);
//   4) t_i = distancia minima desde las semillas con pesos s_{u->v}+1.
// forced_seed >= 0 fuerza una unica semilla en ese nodo (escenario del articulo).
Trajectory simulate(const Graph& G, const Params& p, mt19937_64& rng,
                    int forced_seed = -1);

// Posterior exacta sobre tiempos de infeccion y recuperacion para grafos
// pequenos. El espacio de estados se trunca a t_i in {0..T} U {>T} y
// g_i in {0..T} U {>T}, que es exacto para todo lo observable en T.
struct Posterior {
    ld logZ = 0;
    vector<vld> P_t;    // P_t[i][tau], tau=0..T, indice T+1 = t_i>T
    vector<vld> P_g;    // P_g[i][g],  g=0..T, indice T+1 = g_i>T
                        // (condicionada a que el nodo este infectado)
    vector<vvld> P_tg;  // P_tg[i][tau][g]
    vld P_seed;         // P(t_i = 0)
    vld P_S, P_I, P_R;  // P(estado en T)
};

Posterior exact_posterior(const Graph& G, const Params& p, const Observation& obs);

// Peso no normalizado de una configuracion completa (expuesto para tests).
ld weight_of_config(const Graph& G, const Params& p, const Observation& obs,
                    const vll& t, const vll& g);

// Densidad del retardo truncada a {0..T} U {>T}; s=T+1 significa >T.
ld omega_trunc(ll s, ll g, ld lambda, int T);

// Densidades compartidas con el motor de BP (misma truncacion que la exacta).
ld recovery_pmf(ld mu, ll g, int T);
ld observation_zeta(ll ti, ll gi, int o, int T);

} // namespace sir
