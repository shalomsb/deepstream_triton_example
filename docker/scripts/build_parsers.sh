#!/usr/bin/env bash
# Build the C++ bbox parser(s) in parsers/ against the DeepStream headers.
source "$(dirname "$0")/_common.sh"

log "building parsers/libnvds_det6_parser.so"
make -C "${ROOT}/parsers" clean all
log "unit test (fake tensors, checks thresholds / clipping / padding rows)"
make -C "${ROOT}/parsers" test
