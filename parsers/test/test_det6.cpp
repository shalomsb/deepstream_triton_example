// Host unit test for the det6 parser — no GPU, no DeepStream runtime.
//   make -C parsers test DS_INC=<path to DeepStream sources/includes>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

#include "nvdsinfer_custom_impl.h"

extern "C" bool NvDsInferParseDet6(std::vector<NvDsInferLayerInfo> const &,
                                   NvDsInferNetworkInfo const &,
                                   NvDsInferParseDetectionParams const &,
                                   std::vector<NvDsInferObjectDetectionInfo> &);

static NvDsInferLayerInfo layer(const char *name, float *buf, int n, int c, NvDsInferDataType t = FLOAT)
{
    NvDsInferLayerInfo l{};
    l.dataType = t;
    l.inferDims.numDims = 2;
    l.inferDims.d[0] = n;
    l.inferDims.d[1] = c;
    l.inferDims.numElements = n * c;
    l.layerName = name;
    l.buffer = buf;
    l.isInput = 0;
    return l;
}

int main()
{
    NvDsInferNetworkInfo net{640, 640, 3};
    NvDsInferParseDetectionParams params;
    params.numClassesConfigured = 80;
    params.perClassPreclusterThreshold.assign(80, 0.25f);

    float det[5 * 6] = {
        //  x1     y1     x2     y2   score  cls
        100.f, 120.f, 300.f, 400.f, 0.90f, 0.f,   // kept
        -20.f,  10.f, 700.f, 650.f, 0.80f, 2.f,   // kept, clipped to 0..640
         50.f,  50.f,  60.f,  60.f, 0.10f, 5.f,   // below threshold
         10.f,  10.f,  20.f,  20.f, 0.95f, 85.f,  // class >= num classes -> dropped
          0.f,   0.f,   0.f,   0.f, 0.00f, 0.f,   // padding row
    };
    float other[2 * 4] = {0};

    // other layers first: the parser must find det6 by SHAPE, not by position/name
    std::vector<NvDsInferLayerInfo> layers = {layer("boxes", other, 2, 4), layer("output0", det, 5, 6)};
    std::vector<NvDsInferObjectDetectionInfo> out;
    assert(NvDsInferParseDet6(layers, net, params, out));
    assert(out.size() == 2);
    assert(out[0].classId == 0 && std::fabs(out[0].left - 100.f) < 1e-4 && std::fabs(out[0].width - 200.f) < 1e-4);
    assert(out[1].classId == 2 && out[1].left == 0.f && out[1].top == 10.f);
    assert(std::fabs(out[1].left + out[1].width - 640.f) < 1e-4);
    assert(std::fabs(out[1].top + out[1].height - 640.f) < 1e-4);

    // no det6 layer -> returns false (and prints the layers it saw)
    std::vector<NvDsInferLayerInfo> wrong = {layer("boxes", other, 2, 4)};
    out.clear();
    assert(!NvDsInferParseDet6(wrong, net, params, out));

    std::printf("det6 parser: all tests passed\n");
    return 0;
}
