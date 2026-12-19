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

// Adapted from InfiniOps' mamba_scan_prefill AscendC kernel (Apache-2.0).
// Mamba-1 selective scan for PREFILL (seq_len > 1), float32.
//
// State layout [B, N, C], A_T = -exp(A_log).T [N, C] (prepared/persistent on
// host). Each AI-core job handles (batch b, channel tile), keeps that tile's
// state [N, cur] in UB across the whole time loop, and streams sp/x per step.
// Output written is `dot + x*D`; host applies `* silu(gate)` once afterwards.
#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr int32_t CTILE = 512;

class MambaScanPrefillKernel {
 public:
  __aicore__ inline void init(GM_ADDR out, GM_ADDR sp, GM_ADDR x, GM_ADDR bvec,
                              GM_ADDR cvec, GM_ADDR a_t, GM_ADDR d,
                              GM_ADDR gate, GM_ADDR state, size_t batch,
                              size_t channels, size_t states, size_t tokens,
                              size_t c_tile, size_t grid, size_t g_b_stride,
                              size_t g_row_stride) {
    out_.SetGlobalBuffer((__gm__ float *)out);
    sp_.SetGlobalBuffer((__gm__ float *)sp);
    x_.SetGlobalBuffer((__gm__ float *)x);
    b_.SetGlobalBuffer((__gm__ float *)bvec);
    c_.SetGlobalBuffer((__gm__ float *)cvec);
    a_.SetGlobalBuffer((__gm__ float *)a_t);
    d_.SetGlobalBuffer((__gm__ float *)d);
    g_.SetGlobalBuffer((__gm__ float *)gate);
    st_.SetGlobalBuffer((__gm__ float *)state);
    batch_ = batch;
    channels_ = channels;
    states_ = states;
    tokens_ = tokens;
    c_tile_ = c_tile;
    grid_ = grid;
    g_b_stride_ = g_b_stride;
    g_row_stride_ = g_row_stride;
    pipe_.InitBuffer(aBuf_, CTILE * 32 * sizeof(float));  // N*CTILE (N<=32)
    pipe_.InitBuffer(sBuf_, CTILE * 32 * sizeof(float));
    pipe_.InitBuffer(spBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(xBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(dBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(decBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(uBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(dotBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(gBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(bNBuf_, 32 * sizeof(float));
    pipe_.InitBuffer(cNBuf_, 32 * sizeof(float));
  }

  __aicore__ inline void process() {
    const size_t ntiles = (channels_ + c_tile_ - 1) / c_tile_;
    const size_t total = batch_ * ntiles;
    const size_t bid = static_cast<size_t>(GetBlockIdx());
    const size_t nblk = static_cast<size_t>(GetBlockNum());
    for (size_t job = bid; job < total; job += nblk) {
      const size_t b = job / ntiles;
      const size_t tile = job % ntiles;
      const size_t c0 = tile * c_tile_;
      const int32_t cur = static_cast<int32_t>(
          (c0 + c_tile_ <= channels_) ? c_tile_ : (channels_ - c0));
      const int32_t n = static_cast<int32_t>(states_);

      LocalTensor<float> AT = aBuf_.Get<float>();
      LocalTensor<float> ST = sBuf_.Get<float>();
      LocalTensor<float> spL = spBuf_.Get<float>();
      LocalTensor<float> xL = xBuf_.Get<float>();
      LocalTensor<float> dL = dBuf_.Get<float>();
      LocalTensor<float> decL = decBuf_.Get<float>();
      LocalTensor<float> uL = uBuf_.Get<float>();
      LocalTensor<float> dotL = dotBuf_.Get<float>();
      LocalTensor<float> bNL = bNBuf_.Get<float>();
      LocalTensor<float> cNL = cNBuf_.Get<float>();

      DataCopyExtParams pl{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
      DataCopyExtParams pn{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
      DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};

      // Load A_T tile and state tile (N rows each).
      for (int32_t k = 0; k < n; ++k) {
        DataCopyPad(AT[static_cast<int32_t>(k) * cur],
                    a_[static_cast<size_t>(k) * channels_ + c0], pl, pad);
        DataCopyPad(ST[static_cast<int32_t>(k) * cur],
                    st_[(b * states_ + static_cast<size_t>(k)) * channels_ + c0],
                    pl, pad);
      }
      DataCopyPad(dL, d_[c0], pl, pad);
      PipeBarrier<PIPE_ALL>();

      for (size_t t = 0; t < tokens_; ++t) {
        const size_t base = (b * tokens_ + t) * channels_ + c0;
        DataCopyPad(spL, sp_[base], pl, pad);
        DataCopyPad(xL, x_[base], pl, pad);
        DataCopyPad(bNL, b_[(b * tokens_ + t) * states_], pn, pad);
        DataCopyPad(cNL, c_[(b * tokens_ + t) * states_], pn, pad);
        // MTE2 (loads) -> V/scalar; consecutive V ops are in-order, no barrier.
        PipeBarrier<PIPE_ALL>();

        Muls(dotL, xL, 0.0f, cur);
        for (int32_t k = 0; k < n; ++k) {
          const int32_t off = static_cast<int32_t>(k) * cur;
          const float bk = bNL.GetValue(k);
          const float ck = cNL.GetValue(k);
          Mul(decL, AT[off], spL, cur);
          Exp(decL, decL, cur);
          Mul(uL, spL, xL, cur);
          Muls(uL, uL, bk, cur);
          Mul(ST[off], ST[off], decL, cur);
          Add(ST[off], ST[off], uL, cur);
          Muls(uL, ST[off], ck, cur);
          Add(dotL, dotL, uL, cur);
        }
        Mul(uL, xL, dL, cur);
        Add(dotL, dotL, uL, cur);
        // out = (dot + x*D) * silu(gate); gate read with row stride.
        LocalTensor<float> gL = gBuf_.Get<float>();
        DataCopyPad(gL, g_[b * g_b_stride_ + t * g_row_stride_ + c0], pl, pad);
        PipeBarrier<PIPE_ALL>();
        Muls(uL, gL, -1.0f, cur);
        Exp(uL, uL, cur);
        Adds(uL, uL, 1.0f, cur);
        Div(uL, gL, uL, cur);
        Mul(dotL, dotL, uL, cur);
        // V -> MTE3 (store) and before next t overwrites sp/x/dot buffers.
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams po{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
        DataCopyPad(out_[base], dotL, po);
        PipeBarrier<PIPE_ALL>();
      }

      // Store final state tile rows back.
      for (int32_t k = 0; k < n; ++k) {
        DataCopyExtParams po{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
        DataCopyPad(st_[(b * states_ + static_cast<size_t>(k)) * channels_ + c0],
                    ST[static_cast<int32_t>(k) * cur], po);
      }
      PipeBarrier<PIPE_ALL>();
    }
  }

 private:
  GlobalTensor<float> out_, sp_, x_, b_, c_, a_, d_, g_, st_;
  size_t batch_ = 0, channels_ = 0, states_ = 0, tokens_ = 0, c_tile_ = 0,
         grid_ = 1, g_b_stride_ = 0, g_row_stride_ = 0;
  TPipe pipe_;
  TBuf<TPosition::VECCALC> aBuf_, sBuf_, spBuf_, xBuf_, dBuf_, decBuf_, uBuf_,
      dotBuf_, bNBuf_, cNBuf_, gBuf_;
};

}  // namespace

extern "C" __global__ __aicore__ void mamba_scan_prefill_float(
    GM_ADDR out, GM_ADDR sp, GM_ADDR x, GM_ADDR bvec, GM_ADDR cvec, GM_ADDR a_t,
    GM_ADDR d, GM_ADDR gate, GM_ADDR state, size_t batch, size_t channels,
    size_t states, size_t tokens, size_t c_tile, size_t grid, size_t g_b_stride,
    size_t g_row_stride) {
  MambaScanPrefillKernel op;
  op.init(out, sp, x, bvec, cvec, a_t, d, gate, state, batch, channels, states,
          tokens, c_tile, grid, g_b_stride, g_row_stride);
  op.process();
}
