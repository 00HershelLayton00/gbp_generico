CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++20 -Wall -Wextra -Iinclude
SRC      := src/graph.cpp src/sir.cpp src/sir_bp.cpp

all: bin/test_sir bin/test_bp bin/demo_sir bin/demo_bp

bin:
	mkdir -p bin

bin/test_sir: tests/test_sir.cpp $(SRC) | bin
	$(CXX) $(CXXFLAGS) $^ -o $@

bin/test_bp: tests/test_bp.cpp $(SRC) | bin
	$(CXX) $(CXXFLAGS) $^ -o $@

bin/demo_sir: examples/demo_sir.cpp $(SRC) | bin
	$(CXX) $(CXXFLAGS) $^ -o $@

bin/demo_bp: examples/demo_bp.cpp $(SRC) | bin
	$(CXX) $(CXXFLAGS) $^ -o $@

test: bin/test_sir bin/test_bp
	./bin/test_sir
	./bin/test_bp

demo: bin/demo_sir bin/demo_bp
	./bin/demo_sir
	./bin/demo_bp

clean:
	rm -rf bin

.PHONY: all test demo clean
