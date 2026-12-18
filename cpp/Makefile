CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++20 -Wall -Wextra -Iinclude
SRC      := src/graph.cpp src/sir.cpp src/sir_bp.cpp src/sir_gbp.cpp src/sir_gbp_real.cpp src/sir_gbp_real_optimizado.cpp
OMPFLAGS ?= -fopenmp

all: bin/test_sir bin/test_bp bin/test_gbp bin/test_gbp_real bin/test_gbp_real_optimizado bin/demo_sir bin/demo_bp bin/gbp_real_equality bin/sweep bin/equality bin/patient_zero_fig2

bin:
	mkdir -p bin

bin/test_sir: tests/test_sir.cpp $(SRC) | bin
	$(CXX) $(CXXFLAGS) $^ -o $@

bin/test_bp: tests/test_bp.cpp $(SRC) | bin
	$(CXX) $(CXXFLAGS) $^ -o $@

bin/test_gbp: tests/test_gbp.cpp $(SRC) | bin
	$(CXX) $(CXXFLAGS) $^ -o $@

bin/test_gbp_real: tests/test_gbp_real.cpp $(SRC) | bin
	$(CXX) $(CXXFLAGS) $^ -o $@

bin/test_gbp_real_optimizado: tests/test_gbp_real_optimizado.cpp $(SRC) | bin
	$(CXX) $(CXXFLAGS) $^ -o $@

bin/gbp_real_equality: examples/gbp_real_equality.cpp $(SRC) | bin
	$(CXX) $(CXXFLAGS) $^ -o $@

bin/demo_sir: examples/demo_sir.cpp $(SRC) | bin
	$(CXX) $(CXXFLAGS) $^ -o $@

bin/demo_bp: examples/demo_bp.cpp $(SRC) | bin
	$(CXX) $(CXXFLAGS) $^ -o $@

bin/sweep: examples/sweep.cpp $(SRC) | bin
	$(CXX) $(CXXFLAGS) $^ -o $@

bin/equality: examples/equality.cpp $(SRC) | bin
	$(CXX) $(CXXFLAGS) $^ -o $@

bin/patient_zero_fig2: examples/patient_zero_fig2.cpp $(SRC) | bin
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $^ -o $@

bin/runtime_scaling: examples/runtime_scaling.cpp $(SRC) | bin
	$(CXX) $(CXXFLAGS) $^ -o $@

bin/patient_zero_resumable: examples/patient_zero_resumable.cpp $(SRC) | bin
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $^ -o $@

test: bin/test_sir bin/test_bp bin/test_gbp bin/test_gbp_real bin/test_gbp_real_optimizado
	./bin/test_sir
	./bin/test_bp
	./bin/test_gbp
	./bin/test_gbp_real
	./bin/test_gbp_real_optimizado

real: bin/gbp_real_equality
	./bin/gbp_real_equality

demo: bin/demo_sir bin/demo_bp
	./bin/demo_sir
	./bin/demo_bp

sweep: bin/sweep
	./bin/sweep

equality: bin/equality
	./bin/equality

plot: sweep_results.csv
	.venv/bin/python examples/plot_sweep.py sweep_results.csv figs

fig2: bin/patient_zero_fig2
	./bin/patient_zero_fig2

plot_fig2: patient_zero_fig2.csv
	.venv/bin/python examples/plot_patient_zero.py patient_zero_fig2.csv figs

runtime: bin/runtime_scaling
	./bin/runtime_scaling

plot_runtime: runtime_vs_N.csv
	.venv/bin/python examples/plot_runtime_vs_N.py runtime_vs_N.csv figs

clean:
	rm -rf bin

.PHONY: all test demo sweep equality fig2 plot_fig2 plot real runtime plot_runtime clean
