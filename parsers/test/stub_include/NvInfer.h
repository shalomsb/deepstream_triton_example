// TEST-ONLY stub: just enough of TensorRT for nvdsinfer_custom_impl.h to compile
// on a machine without TensorRT. Never used for the real build (see ../../Makefile).
#pragma once
#include <cstdint>
namespace nvinfer1 {
class IBuilder; class IBuilderConfig; class ICudaEngine; class INetworkDefinition; class IPluginFactory;
enum class DataType : int32_t { kFLOAT = 0, kHALF = 1, kINT8 = 2, kINT32 = 3 };
}
