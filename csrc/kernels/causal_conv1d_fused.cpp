// Fused depthwise causal conv update (Mamba-1 decode), float32.
//
// The cache is indexed directly in the kernel: state_indices[b] selects the
// [K-1, C] state row in the full SD cache, so no host-side gather/scatter is
// needed and no device scalar is copied back to the host.
#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr int32_t CTILE = 512;
constexpr int32_t KMAX = 8;

class CausalConv1dFusedKernel {
 public:
  __aicore__ inline void init(GM_ADDR out, GM_ADDR x, GM_ADDR wt, GM_ADDR bias,
                              GM_ADDR state, GM_ADDR state_indices, size_t batch,
                              size_t channels, size_t kernel, size_t c_tile,
                              size_t grid, size_t x_b_stride, size_t idx_stride,
                              size_t idx_is_int64, int64_t pad_slot_id) {
    out_.SetGlobalBuffer((__gm__ float *)out);
    x_.SetGlobalBuffer((__gm__ float *)x);
    w_.SetGlobalBuffer((__gm__ float *)wt);
    b_.SetGlobalBuffer((__gm__ float *)bias);
    st_.SetGlobalBuffer((__gm__ float *)state);
    idx32_.SetGlobalBuffer((__gm__ int32_t *)state_indices);
    idx64_.SetGlobalBuffer((__gm__ int64_t *)state_indices);
    batch_ = batch;
    channels_ = channels;
    kernel_ = kernel;
    c_tile_ = c_tile;
    grid_ = grid;
    x_b_stride_ = x_b_stride;
    idx_stride_ = idx_stride;
    idx_is_int64_ = idx_is_int64 != 0;
    pad_slot_id_ = pad_slot_id;
    pipe_.InitBuffer(wBuf_, KMAX * CTILE * sizeof(float));
    pipe_.InitBuffer(sBuf_, KMAX * CTILE * sizeof(float));
    pipe_.InitBuffer(xBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(bBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(accBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(tBuf_, CTILE * sizeof(float));
    pipe_.InitBuffer(idxBuf_, 32);
  }

  __aicore__ inline void process() {
    const int32_t k = static_cast<int32_t>(kernel_);
    const int32_t hist = k - 1;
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

      LocalTensor<float> WT = wBuf_.Get<float>();
      LocalTensor<float> ST = sBuf_.Get<float>();
      LocalTensor<float> xL = xBuf_.Get<float>();
      LocalTensor<float> bL = bBuf_.Get<float>();
      LocalTensor<float> accL = accBuf_.Get<float>();
      LocalTensor<float> tL = tBuf_.Get<float>();

      DataCopyExtParams pl{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
      DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};

      int32_t slot = 0;
      if (idx_is_int64_) {
        LocalTensor<int64_t> iL = idxBuf_.Get<int64_t>();
        DataCopyExtParams pi{1, 8, 0, 0, 0};
        DataCopyPadExtParams<int64_t> pad64{false, 0, 0, 0};
        DataCopyPad(iL, idx64_[b * idx_stride_], pi, pad64);
        PipeBarrier<PIPE_ALL>();
        slot = static_cast<int32_t>(iL.GetValue(0));
      } else {
        LocalTensor<int32_t> iL = idxBuf_.Get<int32_t>();
        DataCopyExtParams pi{1, 4, 0, 0, 0};
        DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
        DataCopyPad(iL, idx32_[b * idx_stride_], pi, pad32);
        PipeBarrier<PIPE_ALL>();
        slot = iL.GetValue(0);
      }
      if (slot < 0 || static_cast<int64_t>(slot) == pad_slot_id_) {
        // Matches the reference: padding slots return x and do not touch state.
        DataCopyPad(xL, x_[b * x_b_stride_ + c0], pl, pad);
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams po{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
        DataCopyPad(out_[b * channels_ + c0], xL, po);
        PipeBarrier<PIPE_ALL>();
        continue;
      }

      for (int32_t j = 0; j < k; ++j) {
        DataCopyPad(WT[static_cast<int32_t>(j) * cur],
                    w_[static_cast<size_t>(j) * channels_ + c0], pl, pad);
      }
      for (int32_t j = 0; j < hist; ++j) {
        DataCopyPad(ST[static_cast<int32_t>(j) * cur],
                    st_[(static_cast<size_t>(slot) * static_cast<size_t>(hist) +
                         static_cast<size_t>(j)) *
                            channels_ +
                        c0],
                    pl, pad);
      }
      DataCopyPad(bL, b_[c0], pl, pad);
      DataCopyPad(xL, x_[b * x_b_stride_ + c0], pl, pad);
      PipeBarrier<PIPE_ALL>();

      Adds(accL, bL, 0.0f, cur);
      for (int32_t j = 0; j < hist; ++j) {
        Mul(tL, WT[static_cast<int32_t>(j) * cur],
            ST[static_cast<int32_t>(j) * cur], cur);
        Add(accL, accL, tL, cur);
      }
      Mul(tL, WT[static_cast<int32_t>(hist) * cur], xL, cur);
      Add(accL, accL, tL, cur);
      Muls(tL, accL, -1.0f, cur);
      Exp(tL, tL, cur);
      Adds(tL, tL, 1.0f, cur);
      Div(accL, accL, tL, cur);
      PipeBarrier<PIPE_ALL>();
      DataCopyExtParams po{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
      DataCopyPad(out_[b * channels_ + c0], accL, po);

      for (int32_t j = 0; j + 1 < hist; ++j) {
        Muls(ST[static_cast<int32_t>(j) * cur],
             ST[static_cast<int32_t>(j + 1) * cur], 1.0f, cur);
      }
      if (hist > 0) {
        Muls(ST[static_cast<int32_t>(hist - 1) * cur], xL, 1.0f, cur);
      }
      PipeBarrier<PIPE_ALL>();
      for (int32_t j = 0; j < hist; ++j) {
        DataCopyPad(
            st_[(static_cast<size_t>(slot) * static_cast<size_t>(hist) +
                 static_cast<size_t>(j)) *
                    channels_ +
                c0],
            ST[static_cast<int32_t>(j) * cur], po);
      }
      PipeBarrier<PIPE_ALL>();
    }
  }

 private:
  GlobalTensor<float> out_, x_, w_, b_, st_;
  GlobalTensor<int32_t> idx32_;
  GlobalTensor<int64_t> idx64_;
  size_t batch_ = 0, channels_ = 0, kernel_ = 0, c_tile_ = 0, grid_ = 1,
         x_b_stride_ = 0, idx_stride_ = 1;
  int64_t pad_slot_id_ = -1;
  bool idx_is_int64_ = false;
  TPipe pipe_;
  TBuf<TPosition::VECCALC> wBuf_, sBuf_, xBuf_, bBuf_, accBuf_, tBuf_, idxBuf_;
};

}  // namespace

extern "C" __global__ __aicore__ void causal_conv1d_fused_float(
    GM_ADDR out, GM_ADDR x, GM_ADDR wt, GM_ADDR bias, GM_ADDR state,
    GM_ADDR state_indices, size_t batch, size_t channels, size_t kernel,
    size_t c_tile, size_t grid, size_t x_b_stride, size_t idx_stride,
    size_t idx_is_int64, int64_t pad_slot_id) {
  CausalConv1dFusedKernel op;
  op.init(out, x, wt, bias, state, state_indices, batch, channels, kernel,
          c_tile, grid, x_b_stride, idx_stride, idx_is_int64, pad_slot_id);
  op.process();
}
