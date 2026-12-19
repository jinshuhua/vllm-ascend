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

#ifdef VLLM_ASCEND_ENABLE_MAMBA_SCAN
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include "acl/acl.h"
#include "aclrtlaunch_mamba_scan_prefill_float.h"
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

}  // namespace vllm_ascend
