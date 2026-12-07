#pragma once
// Tipos y utilidades comunes del proyecto (SIR / BP / GBP).
// Pensado para crecer: aqui solo viven alias y helpers, no logica de modelos.

#include <bits/stdc++.h>

using namespace std;

using ll  = long long;
using ld  = long double;
using vll = vector<ll>;
using vvll = vector<vll>;
using pll = pair<ll, ll>;
using vld = vector<ld>;
using vvld = vector<vld>;
using vvvld = vector<vvld>;

#define para(i, a, b) for (ll i = (ll)(a); i < (ll)(b); ++i)
#define all(v) (v).begin(), (v).end()

// Tiempo "infinito" seguro para sumar sin desbordar ll.
constexpr ll INF_TIME = (ll)1e18;

// Un generador reproducible a partir de una semilla.
inline mt19937_64 make_rng(uint64_t seed) { return mt19937_64(seed); }
