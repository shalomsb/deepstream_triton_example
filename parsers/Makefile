# Build the det6 bbox parser against the DeepStream + TensorRT headers in the container.
#   make -C parsers            (inside the container)   or   ./docker/launch.sh -m parsers
#   make -C parsers test       host unit test, no GPU needed (uses stub TensorRT headers)

DS_INC   ?= /opt/nvidia/deepstream/deepstream/sources/includes
CUDA_INC ?= /usr/local/cuda/include
CXX      ?= g++
CXXFLAGS := -O2 -Wall -std=c++17 -fPIC

LIB := libnvds_det6_parser.so
SRC := nvdsparsebbox_det6.cpp

all: $(LIB)

$(LIB): $(SRC)
	$(CXX) $(CXXFLAGS) -shared -I$(DS_INC) -I$(CUDA_INC) -o $@ $<
	@nm -D $@ | grep -q NvDsInferParseDet6 && echo "built $@ (exports NvDsInferParseDet6)"

# Unit test: compiles the SAME source with stub TensorRT headers and feeds it fake layers.
test: test/test_det6.cpp $(SRC)
	$(CXX) $(CXXFLAGS) -I$(DS_INC) -Itest/stub_include -o test/test_det6 test/test_det6.cpp $(SRC)
	./test/test_det6

clean:
	rm -f $(LIB) test/test_det6

.PHONY: all test clean
