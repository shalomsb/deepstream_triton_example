// SPDX-License-Identifier: Apache-2.0
//
// nvdsparsebbox_det6.cpp — ONE bounding-box parser for every detector in the academy.
//
// ─────────────────────────────────────────────────────────────────────────────
// THE CONTRACT ("det6")
//   The model (or its Triton ensemble) outputs ONE tensor per frame:
//
//       [N, 6]  float32   rows = (x1, y1, x2, y2, score, class_id)
//
//   * x1..y2 are in NETWORK-INPUT pixels (e.g. 0..640 for a 640x640 model),
//     already decoded, already NMS'ed / top-k'ed. Rows with score 0 are padding.
//   * YOLO26 exported with nms=False produces exactly this ("end2end" head).
//   * RF-DETR produces it after the Triton postprocess step (lesson 07).
//
//   Because every detector speaks det6, nvinfer and nvinferserver, YOLO26 and
//   RF-DETR all share this file. Adding a new detector = make it output det6.
//
// WHY A C++ PARSER AT ALL (and not a Python probe)?
//   When nvinfer/nvinferserver create the objects through a detection parser,
//   they also set frame_meta->bInferDone = TRUE. nvtracker only associates
//   detections on frames where that flag is set. pyservicemaker cannot set it
//   from Python, so Python-created objects never get tracked (lesson 04).
//
// WHAT DEEPSTREAM DOES AFTER US
//   We return boxes in network space. DeepStream then undoes the preprocessing
//   scale AND the letterbox padding (maintain-aspect-ratio / symmetric-padding)
//   and maps the boxes to the original frame. We never need frame sizes here.
//
// Build: ./docker/launch.sh -m parsers   (or: make -C parsers inside the container)
// ─────────────────────────────────────────────────────────────────────────────

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include "nvdsinfer_custom_impl.h"

extern "C" bool NvDsInferParseDet6(
    std::vector<NvDsInferLayerInfo> const &outputLayersInfo,
    NvDsInferNetworkInfo const &networkInfo,
    NvDsInferParseDetectionParams const &detectionParams,
    std::vector<NvDsInferObjectDetectionInfo> &objectList);

// Pick the det6 tensor: a float layer whose last dimension is 6.
// (Name-independent on purpose: YOLO calls it "output0", our ensembles "det6".)
static const NvDsInferLayerInfo *findDet6Layer(std::vector<NvDsInferLayerInfo> const &layers)
{
    for (auto const &l : layers) {
        const unsigned int nd = l.inferDims.numDims;
        if (nd >= 2 && l.inferDims.d[nd - 1] == 6 && l.dataType == FLOAT && l.buffer)
            return &l;
    }
    return nullptr;
}

extern "C" bool NvDsInferParseDet6(
    std::vector<NvDsInferLayerInfo> const &outputLayersInfo,
    NvDsInferNetworkInfo const &networkInfo,
    NvDsInferParseDetectionParams const &detectionParams,
    std::vector<NvDsInferObjectDetectionInfo> &objectList)
{
    const NvDsInferLayerInfo *layer = findDet6Layer(outputLayersInfo);
    if (!layer) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "[det6] no float output layer of shape [N,6]. Layers seen:\n");
            for (auto const &l : outputLayersInfo) {
                std::fprintf(stderr, "  - %s dims=", l.layerName ? l.layerName : "?");
                for (unsigned int i = 0; i < l.inferDims.numDims; ++i)
                    std::fprintf(stderr, "%d%s", l.inferDims.d[i], i + 1 < l.inferDims.numDims ? "x" : "");
                std::fprintf(stderr, " dtype=%d\n", static_cast<int>(l.dataType));
            }
        }
        return false;
    }

    // Number of rows = product of all dims except the last (6).
    int rows = 1;
    for (unsigned int i = 0; i + 1 < layer->inferDims.numDims; ++i)
        rows *= layer->inferDims.d[i];

    const float *det = static_cast<const float *>(layer->buffer);
    const float maxX = static_cast<float>(networkInfo.width);
    const float maxY = static_cast<float>(networkInfo.height);
    const unsigned int numClasses = detectionParams.numClassesConfigured;
    const auto &thresholds = detectionParams.perClassPreclusterThreshold;

    for (int r = 0; r < rows; ++r, det += 6) {
        const float score = det[4];
        if (!(score > 0.0f))                      // padding rows (and NaN) out first
            continue;
        const int cls = static_cast<int>(det[5] + 0.5f);
        // A class id >= num-detected-classes would index past DeepStream's
        // per-class arrays -> drop it (and fix num-detected-classes in the config).
        if (cls < 0 || (numClasses && static_cast<unsigned int>(cls) >= numClasses))
            continue;
        const float thr = static_cast<size_t>(cls) < thresholds.size() ? thresholds[cls] : 0.0f;
        if (score < thr)
            continue;

        // clip to the network canvas; drop degenerate boxes
        const float x1 = std::clamp(det[0], 0.0f, maxX);
        const float y1 = std::clamp(det[1], 0.0f, maxY);
        const float x2 = std::clamp(det[2], 0.0f, maxX);
        const float y2 = std::clamp(det[3], 0.0f, maxY);
        if (x2 - x1 < 1.0f || y2 - y1 < 1.0f)
            continue;

        NvDsInferObjectDetectionInfo obj{};       // zero-init: fields differ across DS versions
        obj.classId = static_cast<unsigned int>(cls);
        obj.left = x1;
        obj.top = y1;
        obj.width = x2 - x1;
        obj.height = y2 - y1;
        obj.detectionConfidence = score;
        objectList.push_back(obj);
    }
    return true;
}

// Compile-time check that our function matches NvDsInferParseCustomFunc.
CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseDet6);
