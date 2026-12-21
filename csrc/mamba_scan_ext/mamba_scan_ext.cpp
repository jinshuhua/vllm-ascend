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

#include "mamba_scan_ext.h"

#include <torch/extension.h>

#include <cstdint>
#include <unordered_map>

#ifdef VLLM_ASCEND_ENABLE_MAMBA_SCAN
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include "acl/acl.h"
#include "aclrtlaunch_mamba_scan_prefill_float.h"
#include "aclrtlaunch_causal_conv1d_fused_float.h"
#endif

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
    at::Tensor& state) {
#ifdef VLLM_ASCEND_ENABLE_MAMBA_SCAN
  TORCH_CHECK(x.dim() == 3, "mamba_scan_prefill: x must be 3-D");
  TORCH_CHECK(sp.dim() == 3, "mamba_scan_prefill: sp must be 3-D");
  TORCH_CHECK(gate.dim() == 3, "mamba_scan_prefill: gate must be 3-D");
  TORCH_CHECK(a_t.dim() == 2, "mamba_scan_prefill: a_t must be 2-D");
  TORCH_CHECK(state.dim() == 3, "mamba_scan_prefill: state must be 3-D");
  TORCH_CHECK(out.sizes() == x.sizes(), "mamba_scan_prefill: out/x shape mismatch");
  TORCH_CHECK(sp.sizes() == x.sizes(), "mamba_scan_prefill: sp/x shape mismatch");
  TORCH_CHECK(gate.size(0) == x.size(0) && gate.size(2) == x.size(2),
              "mamba_scan_prefill: gate shape mismatch");

  const int64_t batch = x.size(0);
  const int64_t tokens = x.size(1);
  const int64_t channels = x.size(2);
  const int64_t states = a_t.size(0);
  constexpr int64_t kChannelTile = 512;
  const int64_t channel_tiles = (channels + kChannelTile - 1) / kChannelTile;
  const uint32_t grid = static_cast<uint32_t>(batch * channel_tiles);
  aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

  const uint32_t rc = aclrtlaunch_mamba_scan_prefill_float(
      grid,
      stream,
      out.data_ptr(),
      sp.data_ptr(),
      x.data_ptr(),
      bvec.data_ptr(),
      cvec.data_ptr(),
      a_t.data_ptr(),
      d.data_ptr(),
      gate.data_ptr(),
      state.data_ptr(),
      static_cast<size_t>(batch),
      static_cast<size_t>(channels),
      static_cast<size_t>(states),
      static_cast<size_t>(tokens),
      static_cast<size_t>(kChannelTile),
      grid,
      static_cast<size_t>(gate.stride(0)),
      static_cast<size_t>(gate.stride(1)));
  TORCH_CHECK(rc == 0, "mamba_scan_prefill_float launch failed, rc=", rc);
#else
  TORCH_CHECK(false,
              "vllm-ascend was built without the InfiniOps Mamba prefill scan "
              "bridge; set INFINI_OPS_ROOT when building");
#endif
}

at::Tensor causal_conv1d_fused(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& bias,
    at::Tensor& state,
    const at::Tensor& state_indices,
    int64_t pad_slot_id) {
#ifdef VLLM_ASCEND_ENABLE_MAMBA_SCAN
  TORCH_CHECK(x.dim() == 2, "causal_conv1d_fused: x must be 2-D");
  TORCH_CHECK(weight.dim() == 2, "causal_conv1d_fused: weight must be 2-D");
  TORCH_CHECK(bias.dim() == 1, "causal_conv1d_fused: bias must be 1-D");
  TORCH_CHECK(state.dim() == 3, "causal_conv1d_fused: state must be 3-D");
  const int64_t batch = x.size(0);
  const int64_t channels = x.size(1);
  const int64_t kernel = weight.size(1);
  TORCH_CHECK(x.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat &&
                  bias.scalar_type() == at::kFloat && state.scalar_type() == at::kFloat,
              "causal_conv1d_fused: only float32 is supported");
  TORCH_CHECK(x.stride(1) == 1, "causal_conv1d_fused: x channel stride must be 1");
  TORCH_CHECK(weight.is_contiguous(), "causal_conv1d_fused: weight must be contiguous");
  TORCH_CHECK(bias.is_contiguous(), "causal_conv1d_fused: bias must be contiguous");
  TORCH_CHECK(state.is_contiguous(), "causal_conv1d_fused: state must be contiguous");
  TORCH_CHECK(weight.size(0) == channels, "causal_conv1d_fused: weight channels mismatch");
  TORCH_CHECK(bias.size(0) == channels, "causal_conv1d_fused: bias channels mismatch");
  TORCH_CHECK(state.size(1) == kernel - 1 && state.size(2) == channels,
              "causal_conv1d_fused: state shape mismatch");
  TORCH_CHECK(state_indices.numel() >= batch, "causal_conv1d_fused: state_indices too short");
  TORCH_CHECK(state_indices.scalar_type() == at::kInt || state_indices.scalar_type() == at::kLong,
              "causal_conv1d_fused: state_indices must be int32 or int64");
  int64_t idx_stride = 1;
  if (state_indices.dim() == 1) {
    idx_stride = state_indices.stride(0);
  } else if (state_indices.dim() == 2) {
    if (state_indices.size(0) == 1) {
      idx_stride = state_indices.stride(1);
    } else if (state_indices.size(1) == 1) {
      idx_stride = state_indices.stride(0);
    } else {
      TORCH_CHECK(false, "causal_conv1d_fused: unsupported state_indices shape");
    }
  } else {
    TORCH_CHECK(false, "causal_conv1d_fused: unsupported state_indices rank");
  }

  // The mixer creates a fresh view of its [C, K] weight every forward.  Cache
  // the [K, C] layout by storage address so eager decode pays no transpose.
  static thread_local std::unordered_map<uintptr_t, at::Tensor> weight_t_cache;
  const uintptr_t weight_key = reinterpret_cast<uintptr_t>(weight.data_ptr());
  at::Tensor weight_t;
  auto it = weight_t_cache.find(weight_key);
  if (it != weight_t_cache.end() && it->second.size(0) == kernel &&
      it->second.size(1) == channels && it->second.device() == weight.device()) {
    weight_t = it->second;
  } else {
    weight_t = weight.transpose(0, 1).contiguous();
    if (weight_t_cache.size() >= 256) {
      weight_t_cache.clear();
    }
    weight_t_cache[weight_key] = weight_t;
  }

  at::Tensor out = at::empty({batch, channels}, x.options());
  constexpr int64_t kChannelTile = 512;
  const int64_t channel_tiles = (channels + kChannelTile - 1) / kChannelTile;
  const uint32_t grid = static_cast<uint32_t>(batch * channel_tiles);
  aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
  const uint32_t rc = aclrtlaunch_causal_conv1d_fused_float(
      grid,
      stream,
      out.data_ptr(),
      x.data_ptr(),
      weight_t.data_ptr(),
      bias.data_ptr(),
      state.data_ptr(),
      state_indices.data_ptr(),
      static_cast<size_t>(batch),
      static_cast<size_t>(channels),
      static_cast<size_t>(kernel),
      static_cast<size_t>(kChannelTile),
      grid,
      static_cast<size_t>(x.stride(0)),
      static_cast<size_t>(idx_stride),
      static_cast<size_t>(state_indices.scalar_type() == at::kLong ? 1 : 0),
      pad_slot_id);
  TORCH_CHECK(rc == 0, "causal_conv1d_fused_float launch failed, rc=", rc);
  return out;
#else
  TORCH_CHECK(false,
              "vllm-ascend was built without the InfiniOps Mamba conv bridge");
#endif
}

}  // namespace vllm_ascend
