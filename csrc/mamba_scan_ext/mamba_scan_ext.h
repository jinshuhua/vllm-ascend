/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef VLLM_ASCEND_MAMBA_SCAN_EXT_H
#define VLLM_ASCEND_MAMBA_SCAN_EXT_H

#include <ATen/ATen.h>

namespace vllm_ascend {

void mamba_scan_prefill(
    at::Tensor& out,
    const at::Tensor& sp,
    const at::Tensor& x,
    const at::Tensor& bvec,
    const at::Tensor& cvec,
    const at::Tensor& a_t,
    const at::Tensor& d,
    const at::Tensor& gate,
    at::Tensor& state);

at::Tensor causal_conv1d_fused(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& bias,
    at::Tensor& state,
    const at::Tensor& state_indices,
    int64_t pad_slot_id);

}  // namespace vllm_ascend

#endif  // VLLM_ASCEND_MAMBA_SCAN_EXT_H
