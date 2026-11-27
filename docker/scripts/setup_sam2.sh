#!/usr/bin/env bash
# =============================================================================
#  SAM2.1  .pt -> ONNX -> TensorRT, every size          (lesson 10, ported from ds-yolo-sam2)
# =============================================================================
#   models/sam2/<size>/image_encoder.plan   Hiera encoder, 1x3x1024x1024 (static)
#   models/sam2/<size>/mask_decoder.plan    prompt decoder, 1..64 boxes per call
#
#   SAM2_SIZES="tiny small base_plus large"   (default: all four)      FORCE=1 to rebuild
#
#  Lesson 10 picks a size at run time (--sam2 large) by pointing
#  triton/model_repo/sam2_{image_encoder,mask_decoder}/1/model.plan at these files.
#
#  Exporter: NVIDIA-AI-IOT/deepstream_tools/sam2-onnx-tensorrt (Apache-2.0), pinned below,
#  with two tweaks:
#   * mask_decoder.py: repeat_interleave -> tile   (TensorRT-friendly with a dynamic box count)
#   * sam2_export.py:  forces torch.onnx.export(dynamo=False) — torch >= 2.9 defaults to the
#                      dynamo exporter, which ignores the decoder's dynamic_axes.
#  Weights: SAM 2.1 checkpoints from Meta (Apache-2.0).
# =============================================================================
source "$(dirname "$0")/_common.sh"

DSTOOLS_COMMIT=695c3e8afbb88b21dc6c6ab5814c8c56b7ea49b8
SIZES="${SAM2_SIZES:-tiny small base_plus large}"
CKPT_URL=https://dl.fbaipublicfiles.com/segment_anything_2/092824
EXPORTER="${WORK}/deepstream_tools/sam2-onnx-tensorrt"

todo=()
for size in ${SIZES}; do
    [[ "${size}" =~ ^(tiny|small|base_plus|large)$ ]] || die "SAM2_SIZES: tiny small base_plus large (got '${size}')"
    if [[ -f "${MODELS}/sam2/${size}/image_encoder.plan" && -f "${MODELS}/sam2/${size}/mask_decoder.plan" \
          && "${FORCE:-0}" != "1" ]]; then
        log "up to date: models/sam2/${size}   (FORCE=1 to rebuild)"
    else
        todo+=("${size}")
    fi
done
[[ ${#todo[@]} -eq 0 ]] && exit 0

if [[ ! -d "${EXPORTER}" ]]; then
    log "fetching NVIDIA deepstream_tools/sam2-onnx-tensorrt @ ${DSTOOLS_COMMIT:0:7}"
    git clone -q --filter=blob:none --sparse https://github.com/NVIDIA-AI-IOT/deepstream_tools.git "${WORK}/deepstream_tools"
    git -C "${WORK}/deepstream_tools" sparse-checkout set sam2-onnx-tensorrt
    git -C "${WORK}/deepstream_tools" checkout -q "${DSTOOLS_COMMIT}"
    sed -i \
        -e 's/src = torch.repeat_interleave(image_embeddings, tokens.shape\[0\], dim=0)/src = torch.tile(image_embeddings, (tokens.shape[0], 1, 1, 1))/' \
        -e 's/pos_src = torch.repeat_interleave(image_pe, tokens.shape\[0\], dim=0)/pos_src = torch.tile(image_pe, (tokens.shape[0], 1, 1, 1))/' \
        "${EXPORTER}/sam2/modeling/sam/mask_decoder.py"
    grep -q "torch.tile(image_pe" "${EXPORTER}/sam2/modeling/sam/mask_decoder.py" || die "decoder patch did not apply"
fi
log "installing export tools — only inside this throw-away container"
pip3 install --quiet "hydra-core>=1.3.2" "iopath>=0.1.10" onnxscript tqdm

for size in "${todo[@]}"; do
    out="${MODELS}/sam2/${size}"
    mkdir -p "${out}" "${EXPORTER}/checkpoints/${size}"
    ckpt="${EXPORTER}/checkpoints/sam2.1_hiera_${size}.pt"
    [[ -f "${ckpt}" ]] || { log "[${size}] downloading checkpoint"; wget -q -O "${ckpt}" "${CKPT_URL}/sam2.1_hiera_${size}.pt"; }

    log "[${size}] exporting ONNX (CPU)"
    ( cd "${EXPORTER}" && PYTHONPATH=. python3 "$(dirname "$(readlink -f "$0")")/sam2_export.py" "${size}" \
          > "${WORK}/sam2_export_${size}.log" 2>&1 ) \
        || { tail -20 "${WORK}/sam2_export_${size}.log"; die "export failed"; }

    log "[${size}] trtexec image encoder (FP16)"
    trtexec --onnx="${EXPORTER}/checkpoints/${size}/image_encoder.onnx" --saveEngine="${out}/image_encoder.plan" \
        --fp16 > "${WORK}/trtexec_sam2_enc_${size}.log" 2>&1 \
        || { tail -20 "${WORK}/trtexec_sam2_enc_${size}.log"; die "encoder build failed"; }

    log "[${size}] trtexec mask decoder (FP16, 1..64 boxes)"
    S="image_embed:%dx256x64x64,high_res_feats_0:1x32x256x256,high_res_feats_1:1x64x128x128"
    shapes() { printf "point_coords:%dx2x2,point_labels:%dx2,${S}" "$1" "$1" "$1"; }
    trtexec --onnx="${EXPORTER}/checkpoints/${size}/mask_decoder.onnx" --saveEngine="${out}/mask_decoder.plan" --fp16 \
        --minShapes="$(shapes 1)" --optShapes="$(shapes 16)" --maxShapes="$(shapes 64)" \
        > "${WORK}/trtexec_sam2_dec_${size}.log" 2>&1 \
        || { tail -20 "${WORK}/trtexec_sam2_dec_${size}.log"; die "decoder build failed"; }
    log "[${size}] done: models/sam2/${size}/"
done
log "run:  ./docker/launch.sh -r apps/10_rfdetr_sam2/app.py --sam2 large"
