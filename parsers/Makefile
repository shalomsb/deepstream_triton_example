# Build the det6 bbox parser against the DeepStream + TensorRT headers in the container.
#   make -C parsers            (inside the container)   or   ./docker/launch.sh -m parsers
#   make -C parsers test       host unit test, no GPU needed (uses stub TensorRT headers)

DS_INC   ?= /opt/nvidia/deepstream/deepstream/sources/includes
CUDA_INC ?= /usr/local/cuda/include
CXX      ?= g++
CXXFLAGS := -O2 -Wall -std=c++17 -fPIC

LIB := libnvds_det6_parser.so
SRC := nvdsparsebbox_det6.cpp
SAM2_LIB := libnvds_sam2_boxes.so
SAM2_SRC := nvdsinferserver_sam2_boxes.cpp
GLIB_CFLAGS := $(shell pkg-config --cflags glib-2.0)

all: $(LIB) $(SAM2_LIB)

# lessons 05-07: bbox parser for nvinfer / nvinferserver
$(LIB): $(SRC)
	$(CXX) $(CXXFLAGS) -shared -I$(DS_INC) -I$(CUDA_INC) -o $@ $<
	@nm -D $@ | grep -q NvDsInferParseDet6 && echo "built $@ (exports NvDsInferParseDet6)"

# lesson 10: nvinferserver custom processor that feeds detector boxes to SAM2
$(SAM2_LIB): $(SAM2_SRC)
	$(CXX) $(CXXFLAGS) -shared -I$(DS_INC) -I$(DS_INC)/nvdsinferserver -I$(CUDA_INC) $(GLIB_CFLAGS) -o $@ $<
	@nm -D $@ | grep -q CreateInferServerCustomProcess && echo "built $@ (exports CreateInferServerCustomProcess)"

# Unit test: compiles the SAME source with stub TensorRT headers and feeds it fake layers.
test: test/test_det6.cpp $(SRC)
	$(CXX) $(CXXFLAGS) -I$(DS_INC) -Itest/stub_include -o test/test_det6 test/test_det6.cpp $(SRC)
	./test/test_det6

clean:
	rm -f $(LIB) $(SAM2_LIB) test/test_det6

.PHONY: all test clean
