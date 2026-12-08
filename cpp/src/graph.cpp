#include "graph.hpp"

Graph Graph::path(int n) {
    Graph g(n);
    for (int i = 0; i + 1 < n; ++i) g.add_edge(i, i + 1);
    return g;
}

Graph Graph::cycle(int n) {
    Graph g = path(n);
    if (n > 2) g.add_edge(0, n - 1);
    return g;
}

Graph Graph::erdos_renyi(int n, ld p, uint64_t seed) {
    mt19937_64 rng(seed);
    uniform_real_distribution<ld> U(0.0L, 1.0L);
    Graph g(n);
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (U(rng) < p) g.add_edge(i, j);
    return g;
}

Graph Graph::random_regular(int n, int k, uint64_t seed) {
    if ((n * k) % 2 != 0) throw runtime_error("random_regular: n*k debe ser par");
    if (k < 0 || k >= n) throw runtime_error("random_regular: k fuera de rango");
    mt19937_64 rng(seed);
    for (int attempt = 0; attempt < 5000; ++attempt) {
        vector<int> stubs;
        stubs.reserve((size_t)n * k);
        for (int i = 0; i < n; ++i)
            for (int d = 0; d < k; ++d) stubs.push_back(i);
        shuffle(stubs.begin(), stubs.end(), rng);

        Graph g(n);
        bool ok = true;
        for (size_t idx = 0; idx + 1 < stubs.size(); idx += 2) {
            int u = stubs[idx], v = stubs[idx + 1];
            if (u == v) { ok = false; break; }
            if (find(g.adj[u].begin(), g.adj[u].end(), v) != g.adj[u].end()) {
                ok = false;
                break;
            }
            g.add_edge(u, v);
        }
        if (ok) return g;
    }
    throw runtime_error("random_regular: no se encontro configuracion simple");
}

Graph Graph::random_tree(int n, uint64_t seed) {
    Graph g(n);
    if (n <= 1) return g;
    mt19937_64 rng(seed);
    vector<int> prufer(n - 2);
    for (int& x : prufer) x = (int)(rng() % (uint64_t)n);

    vector<int> deg(n, 1);
    for (int x : prufer) ++deg[x];

    priority_queue<int, vector<int>, greater<int>> leaves;
    for (int i = 0; i < n; ++i)
        if (deg[i] == 1) leaves.push(i);

    for (int x : prufer) {
        int leaf = leaves.top();
        leaves.pop();
        g.add_edge(leaf, x);
        if (--deg[x] == 1) leaves.push(x);
        --deg[leaf];
    }
    int u = -1, v = -1;
    for (int i = 0; i < n; ++i)
        if (deg[i] == 1) {
            if (u == -1) u = i;
            else v = i;
        }
    g.add_edge(u, v);
    return g;
}

Graph Graph::random_cyclic(int n, int extra, uint64_t seed) {
    Graph g = random_tree(n, seed);
    if (n < 3) return g;
    mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);
    int max_edges = n * (n - 1) / 2;
    int target = min((int)g.edges.size() + extra, max_edges);
    while ((int)g.edges.size() < target) {
        int u = (int)(rng() % (uint64_t)n);
        int v = (int)(rng() % (uint64_t)n);
        if (u == v) continue;
        if (find(g.adj[u].begin(), g.adj[u].end(), v) != g.adj[u].end()) continue;
        g.add_edge(u, v);
    }
    return g;
}

bool Graph::is_tree() const {
    if (n == 0) return true;
    vector<int> seen(n, 0);
    vector<int> st{0};
    seen[0] = 1;
    int cnt = 0;
    while (!st.empty()) {
        int u = st.back();
        st.pop_back();
        ++cnt;
        for (int v : adj[u])
            if (!seen[v]) { seen[v] = 1; st.push_back(v); }
    }
    return cnt == n && (int)edges.size() == n - 1;
}
