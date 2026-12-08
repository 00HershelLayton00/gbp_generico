#pragma once
#include "common.hpp"

// Red de contactos no dirigida y simple (sin lazos ni multiaristas).
// Los vertices se numeran 0..n-1.
struct Graph {
    int n = 0;
    vector<pair<int, int>> edges;
    vector<vector<int>> adj;

    Graph() = default;
    explicit Graph(int n_) : n(n_), adj(n_) {}

    void add_edge(int u, int v) {
        edges.push_back({u, v});
        adj[u].push_back(v);
        adj[v].push_back(u);
    }

    int m() const { return (int)edges.size(); }
    int deg(int i) const { return (int)adj[i].size(); }
    bool is_tree() const;

    // Constructores de redes de prueba.
    static Graph path(int n);
    static Graph cycle(int n);
    static Graph erdos_renyi(int n, ld p, uint64_t seed);
    static Graph random_regular(int n, int k, uint64_t seed);

    // Arbol etiquetado uniforme (decodificacion de Pruefer).
    static Graph random_tree(int n, uint64_t seed);
    // Arbol aleatorio + 'extra' aristas nuevas: conexo y con ciclos.
    static Graph random_cyclic(int n, int extra, uint64_t seed);
};
