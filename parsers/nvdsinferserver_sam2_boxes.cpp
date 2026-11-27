// SPDX-License-Identifier: Apache-2.0
//
// nvdsinferserver_sam2_boxes.cpp — feed the PRIMARY detector's boxes to SAM2 (lesson 10).
// Ported from the ds-yolo-sam2 project.
//
// ─────────────────────────────────────────────────────────────────────────────
// THE PROBLEM
//   SAM2 is a promptable segmenter: image + box -> mask. In DeepStream the image
//   comes from the frame, but the boxes live in METADATA (NvDsObjectMeta created
//   by RF-DETR + nvtracker). nvinferserver only knows how to turn a frame into
//   the primary input tensor.
//
// THE MECHANISM: IInferCustomProcessor
//   nvinferserver can call a C++ hook right before each inference request:
//     extraInputProcess(primaryInputs, extraInputs, options)
//   `primaryInputs` = the preprocessed frame (already done by nvinferserver)
//   `extraInputs`   = every OTHER model input; we must fill them
//   `options`       = DeepStream context: NvDsBatchMeta, frame metas, stream ids...
//   We read the frame's objects and pack them into the extra input `input_box`:
//
//       input_box [MAX_DETS, 6] float32   rows = (x1, y1, x2, y2, object_id, class_id)
//                                         in streammux pixels; unused rows = -1
//
//   The Triton ensemble then encodes the frame ONCE and decodes one mask per box.
//
// FILTERS (environment variables, read once):
//   SAM2_CLASS_IDS   "1,3"  only these class ids (empty = all)       (COCO-91 for RF-DETR)
//   SAM2_MIN_SIZE    "16"   skip boxes smaller than this (pixels, min side)
//   SAM2_GIE_ID      "1"    only objects created by this gie / unique id (0 = any)
//
// nvinferserver config:
//   custom_lib { path: ".../libnvds_sam2_boxes.so" }
//   extra { custom_process_funcion: "CreateInferServerCustomProcess" }   <- NVIDIA's spelling
// ─────────────────────────────────────────────────────────────────────────────

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "infer_custom_process.h"
#include "nvdsmeta.h"

namespace dsis = nvdsinferserver;

static constexpr int MAX_DETS = 256;   // rows of input_box (the ensemble keeps at most 64)
static constexpr int N_FIELDS = 6;
static constexpr float PAD = -1.0f;

extern "C" dsis::IInferCustomProcessor *CreateInferServerCustomProcess(const char *config, uint32_t configLen);

namespace {

std::set<int> parseIds(const char *s)
{
    std::set<int> ids;
    if (!s) return ids;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ','))
        if (!tok.empty()) ids.insert(std::atoi(tok.c_str()));
    return ids;
}

float envFloat(const char *name, float dflt)
{
    const char *v = std::getenv(name);
    return v && *v ? static_cast<float>(std::atof(v)) : dflt;
}

class Sam2BoxPacker : public dsis::IInferCustomProcessor {
public:
    Sam2BoxPacker()
        : classIds_(parseIds(std::getenv("SAM2_CLASS_IDS"))),
          minSize_(envFloat("SAM2_MIN_SIZE", 16.0f)),
          gieId_(static_cast<int>(envFloat("SAM2_GIE_ID", 1.0f))) {}

    // We write the extra input on the CPU; nvinferserver copies it where Triton needs it.
    void supportInputMemType(dsis::InferMemType &type) override { type = dsis::InferMemType::kCpu; }
    bool requireInferLoop() const override { return false; }

    NvDsInferStatus extraInputProcess(const std::vector<dsis::IBatchBuffer *> &primaryInputs,
                                      std::vector<dsis::IBatchBuffer *> &extraInputs,
                                      const dsis::IOptions *options) override
    {
        if (extraInputs.size() != 1 || !options) {
            std::fprintf(stderr, "[sam2_boxes] expected exactly one extra input (input_box)\n");
            return NVDSINFER_CUSTOM_LIB_FAILED;
        }
        auto desc = extraInputs[0]->getBufDesc();
        if (desc.dataType != dsis::InferDataType::kFp32) {
            std::fprintf(stderr, "[sam2_boxes] input_box must be FP32\n");
            return NVDSINFER_CUSTOM_LIB_FAILED;
        }
        float *dst = static_cast<float *>(extraInputs[0]->getBufPtr(0));
        std::fill(dst, dst + MAX_DETS * N_FIELDS, PAD);

        std::vector<NvDsFrameMeta *> frames;
        if (options->hasValue(OPTION_NVDS_FRAME_META_LIST))
            options->getValueArray(OPTION_NVDS_FRAME_META_LIST, frames);
        if (frames.empty() || !frames[0])
            return NVDSINFER_SUCCESS;                       // no frame meta -> no boxes

        // max_batch_size is 1 for SAM2, so there is exactly one frame per request.
        int row = 0;
        for (NvDsMetaList *l = frames[0]->obj_meta_list; l && row < MAX_DETS; l = l->next) {
            auto *obj = static_cast<NvDsObjectMeta *>(l->data);
            if (!obj) continue;
            if (gieId_ > 0 && obj->unique_component_id != gieId_) continue;
            if (!classIds_.empty() && !classIds_.count(obj->class_id)) continue;
            const auto &r = obj->rect_params;
            if (std::min(r.width, r.height) < minSize_) continue;
            float *d = dst + row * N_FIELDS;
            d[0] = r.left;
            d[1] = r.top;
            d[2] = r.left + r.width;
            d[3] = r.top + r.height;
            d[4] = static_cast<float>(obj->object_id);      // tracker id (UNTRACKED -> huge value)
            d[5] = static_cast<float>(obj->class_id);
            ++row;
        }
        return NVDSINFER_SUCCESS;
    }

    // Outputs are attached as tensor meta (output_tensor_meta: true) and painted in Python.
    NvDsInferStatus inferenceDone(const dsis::IBatchArray *, const dsis::IOptions *) override
    {
        return NVDSINFER_SUCCESS;
    }

    void notifyError(NvDsInferStatus s) override
    {
        std::fprintf(stderr, "[sam2_boxes] nvinferserver error %d\n", static_cast<int>(s));
    }

private:
    std::set<int> classIds_;
    float minSize_;
    int gieId_;
};

}  // namespace

extern "C" dsis::IInferCustomProcessor *CreateInferServerCustomProcess(const char *, uint32_t)
{
    return new Sam2BoxPacker();
}
