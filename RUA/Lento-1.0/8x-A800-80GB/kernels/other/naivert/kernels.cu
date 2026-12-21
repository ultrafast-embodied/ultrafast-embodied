/*
*  Copyright 2026 The RUAInfer Authors.
*
*  Licensed under the Apache License, Version 2.0 (the "License");
*  you may not use this file except in compliance with the License.
*  You may obtain a copy of the License at
*
*      https://www.apache.org/licenses/LICENSE-2.0
*
*  Unless required by applicable law or agreed to in writing, software
*  distributed under the License is distributed on an "AS IS" BASIS,
*  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
*  See the License for the specific language governing permissions and
*  limitations under the License.

*/
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

// FastSAM-x, retina_masks, 512x512 RGB, 640 detector input, SigLIP 224.
constexpr int W = 512, P = W * W, D = 640, A = 8400, K = 100, S = 224;
using byte = unsigned char;
struct Box {
  float x, y, r, b, score;
};
struct Row {
  int area, count, left, top, right, bottom, mx, my, vl, vt, vr, vb;
};
struct State {
  int n[2], total, offset, launches, error, done, batch;
  int ids[2 * K], chosen, proposals;
  unsigned long long started, detected;
};
static_assert(sizeof(State) == 856);
struct Query {
  double threshold;
  int position;  // -3 for device map, -2 for text, -1 for host masks, >=0 for pixel.
  int use_depth;
  byte hits[240];
};
struct Match {
  double margin;
  int top[3];
  float cos[3], negative;
  int rejected, category, pad;
};
static_assert(sizeof(Query) == 256 && sizeof(Match) == 48);
struct Args {
  byte* input;
  half* im;
  float* coeff;
  Box* boxes;
  State* state;
  byte* masks;
  Row* rows;
  int* rowstats;
  half* pixels;
  int* host;
  byte* packed;
  Match* scores;
  Match* ranked;
  cudaGraphExec_t* next;
  const float* table;
  int minpixels, labels;
  float conf;
  int positive, margin_policy;
  double margin;
  int maxpixels, drop_unknown, cap, bf16;
  float mask_iou;
  // Non-null for the new A800 pipeline. The historical microbenchmark
  // replays its own fixed masks and leaves the extension fields zero.
  unsigned* mask_bits;
  __device__ const Query& query() const { return *reinterpret_cast<const Query*>(input); }
  __device__ const byte* rgb(int f) const { return input + 256 + f * 3 * P; }
  __device__ bool valid(int f, int pos) const {
    return !query().use_depth || input[256 + (state->batch * 3 + f) * P + pos];
  }
};

extern "C" int abi_size() { return sizeof(Args); }

// The host profiler may omit device-launched graphs. Return timestamps for
// the complete nested request alongside the completion record.
__device__ unsigned long long now_ns() {
  unsigned long long value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
  return value;
}
__global__ void resize512(Args a) {
  int frame = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (!frame && !i) a.state->started = now_ns();
  // The current frontend captures FP16 letterboxing in the detector graph.
  if (a.mask_bits) return;
  int x = i % D, y = i / D;
  // OpenCV linear uint8 uses 11-bit coefficients and two-stage rounding.
  float xf = (float)((x + .5) * .8 - .5), yf = (float)((y + .5) * .8 - .5);
  int x0 = __float2int_rd(xf), y0 = __float2int_rd(yf);
  int u = (x0 < 0 || x0 >= W - 1) ? 0 : __float2int_rn((xf - x0) * 2048);
  int v = __float2int_rn((yf - y0) * 2048);
  int x1 = min(W - 1, x0 + 1), y1 = min(W - 1, y0 + 1);
  x0 = max(0, x0);
  y0 = max(0, y0);
  const byte* src = a.rgb(frame);
#pragma unroll
  for (int c = 0; c < 3; c++) {
    int r0 = src[(y0 * W + x0) * 3 + c] * (2048 - u) + src[(y0 * W + x1) * 3 + c] * u;
    int r1 = src[(y1 * W + x0) * 3 + c] * (2048 - u) + src[(y1 * W + x1) * 3 + c] * u;
    int p = ((((r0 >> 4) * (2048 - v)) >> 16) + (((r1 >> 4) * v) >> 16) + 2) >> 2;
    a.im[(frame * 3 + c) * D * D + i] = __float2half(p / 255.f);
  }
}

__device__ Box read_box(const half* p, int j) {
  half dx = __hmul(p[j + 2 * A], __float2half(.5f)),
       dy = __hmul(p[j + 3 * A], __float2half(.5f));
  return {__half2float(__hsub(p[j], dx)), __half2float(__hsub(p[j + A], dy)),
          __half2float(__hadd(p[j], dx)), __half2float(__hadd(p[j + A], dy)),
          __half2float(p[j + 4 * A])};
}
__device__ bool overlaps(Box a, Box b) {
  float w = fmaxf(0.f, fminf(a.r, b.r) - fmaxf(a.x, b.x));
  float h = fmaxf(0.f, fminf(a.b, b.b) - fmaxf(a.y, b.y));
  float inter = w * h;
  float aa = (a.r - a.x) * (a.b - a.y), bb = (b.r - b.x) * (b.b - b.y);
  return inter / (aa + bb - inter) > .9f;
}
// Keep the greedy order, but keep each candidate live in a separate lane.
// The lowest live bit is the next winner. Only winners suppress other boxes.
constexpr int TILE = 512;
__global__ void select_boxes(Args a, const half* raw, const int64_t* order) {
  int f = blockIdx.x, t = threadIdx.x, warp = t / 32, lane = t % 32;
  const half* p = raw + f * 37 * A;
  __shared__ Box boxes[K], candidates[TILE];
  __shared__ int indices[K], src[TILE], winner, end;
  __shared__ unsigned live[TILE / 32];
  float limit = __half2float(__float2half(a.conf));
  int n = 0;
  for (int base = 0; base < A && n < K; base += TILE) {
    if (!t) end = min(TILE, A - base);
    int j = base + t < A ? int(order[f * A + base + t]) : 0;
    Box b = read_box(p, j);
    src[t] = j;
    candidates[t] = b;
    __syncthreads();
    if (base + t < A && b.score <= limit) atomicMin(&end, t);
    __syncthreads();
    bool keep = t < end;
    for (int i = 0; i < n && keep; ++i) keep = !overlaps(b, boxes[i]);
    while (n < K) {
      unsigned bits = __ballot_sync(0xffffffff, keep);
      if (!lane) live[warp] = bits;
      __syncthreads();
      if (!warp) {
        unsigned word = t < TILE / 32 ? live[t] : 0;
        int idx = __reduce_min_sync(0xffffffff, word ? 32 * t + __ffs(word) - 1 : TILE);
        if (!t) {
          winner = idx;
          if (idx < TILE) {
            boxes[n] = candidates[idx];
            indices[n] = src[idx];
          }
        }
      }
      __syncthreads();
      int w = winner;
      if (w == TILE) break;
      keep = keep && t > w && !overlaps(b, boxes[n]);
      ++n;
    }
    if (end != TILE) break;
    __syncthreads();
  }
  if (!t) {
    a.state->n[f] = n;
    if (!f) a.state->batch = gridDim.x;
  }
  for (int i = warp; i < K; i += TILE / 32) {
    int id = f * K + i;
    a.coeff[id * 32 + lane] = i < n ? __half2float(p[indices[i] + (5 + lane) * A]) : 0.f;
    if (!lane && i < n) {
      Box b = boxes[i];
      b.x *= .8f;
      b.y *= .8f;
      b.r *= .8f;
      b.b *= .8f;
      a.boxes[id] = b;
    }
  }
}
// One warp per row. Most rows miss the box, so clear them with vector
// stores instead of launching a thread for each of 52 million possible pixels.
constexpr int ROWS = 8;
__global__ void mask_rows(Args a, const float* logits) {
  int id = blockIdx.y, f = id / K;
  if (id % K >= a.state->n[f]) return;
  int lane = threadIdx.x % 32, y = blockIdx.x * ROWS + threadIdx.x / 32;
  Box b = a.boxes[id];
  byte* dst = a.masks + id * P + y * W;
  int* stats = a.rowstats + (id * W + y) * 32;
  if (!(y >= b.y && y < b.b)) {
    reinterpret_cast<uint4*>(dst)[lane] = make_uint4(0, 0, 0, 0);
    stats[lane] = 0;
    return;
  }
  float py = fmaxf(0.f, (y + .5f) * .3125f - .5f);
  int t = int(py), dy = (t < 159) * 160;
  float v = py - t;
  bool depth = a.query().use_depth;
  const byte* valid = a.input + 256 + (a.state->batch * 3 + f) * P + y * W;
  int value = 0;
  for (int i = 0; i < W; i += 32) {
    int x = i + lane;
    bool hit = false, good = false;
    if (x >= b.x && x < b.r) {
      float px = fmaxf(0.f, (x + .5f) * .3125f - .5f);
      int l = int(px), dx = (l < 159);
      float u = px - l;
      auto p = logits + id * 25600 + t * 160 + l;
      hit = ((1 - v) * ((1 - u) * p[0] + u * p[dx]) + v * ((1 - u) * p[dy] + u * p[dy + dx])) >
            0.f;
      good = (!depth || valid[x]) && hit;
    }
    dst[x] = hit;
    unsigned bits = __ballot_sync(0xffffffff, hit);
    unsigned kept = __ballot_sync(0xffffffff, good);
    if (lane / 2 == i / 32) value = lane % 2 ? int(kept) : __popc(bits);
  }
  stats[lane] = value;
}

__device__ int prefix(int x) {
  int lane = threadIdx.x % 32;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    int prev = __shfl_up_sync(0xffffffff, x, d);
    if (lane >= d) x += prev;
  }
  return x;
}

// Match _dedup_masks_gpu: 128x128 nearest samples of raw masks, not
// depth-clipped masks. A packed sample is 512 words per proposal.
constexpr int WORDS = 128 * 128 / 32;
__device__ bool candidate(Args a, int id) {
  Row r = a.rows[id];
  return r.area && r.count >= a.minpixels && (!a.mask_bits || r.area <= a.maxpixels);
}
// Four words per proposal record which earlier proposals would suppress it.
// The scratch buffer already has room for K words per proposal after the masks.
constexpr int GROUPS = (K + 31) / 32;
static_assert(GROUPS == 4);
__device__ unsigned* blockers(Args a, int id) {
  return a.mask_bits + 2 * K * WORDS + id * GROUPS;
}

// The crop buffer is idle until compact and the first tail launch. Reuse
// 8 KiB per possible proposal for column counts without extending the ABI.
constexpr int TILES = 8, HEIGHT = W / TILES;
static_assert(HEIGHT <= 128 && HEIGHT % 4 == 0);
static_assert(TILES * W * sizeof(ushort) <= 3 * S * S * sizeof(half));
__device__ ushort* columns(Args a, int id, int tile) {
  return reinterpret_cast<ushort*>(a.pixels) + (id * TILES + tile) * W;
}

// Read each raw mask once for both column histograms and 128x128 IoU.
// One warp processes 128 columns, so each ballot emits one packed word.
// Four byte counters per register cannot overflow in a 64-row tile.
__global__ void sample_masks(Args a) {
  int id = blockIdx.y, f = id / K, tile = blockIdx.x, t = threadIdx.x;
  if (id % K >= a.state->n[f]) return;
  if (!tile && t < GROUPS) blockers(a, id)[t] = 0;
  Box b = a.boxes[id];
  // Each warp covers 128 columns by HEIGHT rows. Clear empty tiles
  // with coalesced stores instead of reading all 64 rows.
  int left = (t / 32) * 128, top = tile * HEIGHT;
  auto out = reinterpret_cast<uint2*>(columns(a, id, tile));
  if (left + 127 < b.x || left >= b.r || top + HEIGHT - 1 < b.y || top >= b.b) {
    out[t] = make_uint2(0, 0);
    if (t % 32 < HEIGHT / 4)
      a.mask_bits[id * WORDS + top + (t % 32) * 4 + t / 32] = 0;
    return;
  }
  bool depth = a.query().use_depth;
  auto mask = reinterpret_cast<const unsigned*>(a.masks + id * P);
  auto valid = reinterpret_cast<const unsigned*>(a.input + 256 + (a.state->batch * 3 + f) * P);
  unsigned raw = 0, good = 0;
#pragma unroll 8
  for (int j = 0; j < HEIGHT; ++j) {
    int y = tile * HEIGHT + j;
    int pos = y * (W / 4) + t;
    unsigned hit = mask[pos];
    raw += hit;
    good += depth ? hit & __vcmpne4(valid[pos], 0) : hit;
    if (j % 4 == 0) {
      unsigned word = __ballot_sync(0xffffffff, hit & 1u);
      if (!(t % 32)) a.mask_bits[id * WORDS + y + t / 32] = word;
    }
  }
  // Interleave the four (raw, valid) byte pairs as four little-endian ushorts.
  out[t] = make_uint2(__byte_perm(raw, good, 0x5140), __byte_perm(raw, good, 0x7362));
}

__global__ void summarize(Args a) {
  int id = blockIdx.x, f = id / K, t = threadIdx.x;
  Row* out = a.rows + id;
  if (id % K >= a.state->n[f]) {
    if (t == 0) *out = {};
    return;
  }
  __shared__ int bins[4][W + W / 32];
  Box b = a.boxes[id];
  int nx = 0, ny = 0, vx = 0, vy = 0;
  if (a.mask_bits && a.mask_iou < 1.f) {
#pragma unroll
    for (int tile = 0; tile < TILES; ++tile) {
      unsigned counts = columns(a, id, tile)[t];
      nx += counts & 255;
      vx += counts >> 8;
    }
  } else if (t >= b.x && t < b.r) {
    int top = __float2int_ru(fminf(W, fmaxf(0.f, b.y)));
    int end = __float2int_ru(fminf(W, fmaxf(0.f, b.b)));
    bool depth = a.query().use_depth;
    const byte* valid = a.input + 256 + (a.state->batch * 3 + f) * P;
#pragma unroll 8
    for (int y = top; y < end; y++) {
      int pos = y * W + t;
      int h = a.masks[id * P + pos];
      nx += h;
      vx += depth ? h * int(valid[pos] != 0) : h;
    }
  }
  const auto row = reinterpret_cast<const uint4*>(a.rowstats + (id * W + t) * 32);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    uint4 pair = row[j];
    ny += pair.x + pair.z;
    vy += __popc(pair.y) + __popc(pair.w);
  }
  int pos = t + t / 32;
  bins[0][pos] = nx;
  bins[1][pos] = ny;
  bins[2][pos] = vx;
  bins[3][pos] = vy;
  __syncthreads();
  if (t >= 128) return;
  // Each lane owns 16 consecutive bins, padded every 32 to avoid bank conflicts.
  int axis = t / 32, lane = t % 32, x = lane * 16;
  int counts[16], sum = 0, l = W, r = 0;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    int h = bins[axis][x + x / 32 + j];
    if (h) {
      l = min(l, x + j);
      r = x + j + 1;
    }
    counts[j] = (sum += h);
  }
  l = __reduce_min_sync(0xffffffff, l);
  r = __reduce_max_sync(0xffffffff, r);
  int n = __reduce_add_sync(0xffffffff, sum), med = 0;
  if (axis < 2) {
    int base = prefix(sum) - sum;
    int lo = W, hi = W;
#pragma unroll
    for (int j = 0; j < 16; j++) {
      int k = 2 * (base + counts[j]);
      if (k >= n) lo = min(lo, x + j);
      if (k > n) hi = min(hi, x + j);
    }
    med = __reduce_min_sync(0xffffffff, lo) + __reduce_min_sync(0xffffffff, hi);
  }
  if (!lane) {
    if (axis == 0) {
      out->left = l;
      out->right = r;
      out->area = n;
      out->mx = med;
    }
    if (axis == 1) {
      out->top = l;
      out->bottom = r;
      out->my = med;
    }
    if (axis == 2) {
      out->vl = l;
      out->vr = r;
      out->count = n;
    }
    if (axis == 3) {
      out->vt = l;
      out->vb = r;
    }
  }
}
// A800 torch_backend.perceive_raw sorts again *after* area/depth filtering.
// CUDA argsort on <=32 FP32 values uses a 32-lane bitonic network (ATen
// SortUtils.cuh). It can swap ties, which affects both greedy mask NMS and
// region ids. Longer lists already have the detector's stable score order.
// Stage original detection ids in the existing output buffer until compact.
__global__ void order_masks(Args a) {
  int f = blockIdx.x, t = threadIdx.x, lane = t % 32, warp = t / 32;
  int id = f * K + t;
  bool valid = t < K && candidate(a, id);
  unsigned bits = __ballot_sync(0xffffffff, valid);
  __shared__ int counts[GROUPS], selected[32];
  if (!lane) counts[warp] = __popc(bits);
  __syncthreads();
  int size = 0, rank = __popc(bits & ((1u << lane) - 1));
#pragma unroll
  for (int w = 0; w < GROUPS; ++w) {
    size += counts[w];
    if (w < warp) rank += counts[w];
  }
  int* ordered = a.state->ids + f * K;
  if (size > 32) {
    if (t < K) ordered[t] = valid ? id : -1;
    return;
  }
  if (valid) selected[rank] = id;
  __syncthreads();
  if (!warp) {
    int index = lane < size ? selected[lane] : -1;
    float score = index < 0 ? -1.f : a.boxes[index].score;
    float prev = __shfl_up_sync(0xffffffff, score, 1);
    if (__any_sync(0xffffffff, lane && lane < size && prev == score)) {
#pragma unroll
      for (int span = 2; span <= 32; span *= 2) {
#pragma unroll
        for (int step = span / 2; step; step /= 2) {
          float other = __shfl_xor_sync(0xffffffff, score, step);
          int peer = __shfl_xor_sync(0xffffffff, index, step);
          bool left = !(lane & step);
          bool in_order = left ? (peer < 0 || score > other)
                               : (index < 0 || other > score);
          if (in_order == bool(lane & span)) {
            score = other;
            index = peer;
          }
        }
      }
    }
    ordered[lane] = index;
  } else if (t < K) {
    ordered[t] = -1;
  }
}

// Record actual overlaps only. All previous camera-local ids are < 100.
__global__ void compare_masks(Args a) {
  // Flatten the strict lower triangle so idle warps never fetch rows.
  int pair = blockIdx.x * 8 + threadIdx.x / 32;
  int lane = threadIdx.x % 32, f = blockIdx.y, n = a.state->n[f];
  if (pair >= n * (n - 1) / 2) return;
  // Row j starts at pair j*(j-1)/2. At K=100 all row boundaries
  // have an exactly representable odd integer square root.
  int j = int((1.f + sqrtf(float(1 + 8 * pair))) * .5f);
  int i = pair - j * (j - 1) / 2;
  i += f * K;
  j += f * K;
  // Blocker bits are keyed by sorted position, masks by detector id.
  int left = a.state->ids[i], right = a.state->ids[j];
  if (left < 0 || right < 0) return;
  Row l = a.rows[left], r = a.rows[right];
  if (l.right <= r.left || l.left >= r.right || l.bottom <= r.top || l.top >= r.bottom)
    return;
  int x = 0, y = 0, both = 0;
#pragma unroll
  for (int k = lane; k < WORDS; k += 32) {
    unsigned u = a.mask_bits[left * WORDS + k], v = a.mask_bits[right * WORDS + k];
    x += __popc(u);
    y += __popc(v);
    both += __popc(u & v);
  }
  x = __reduce_add_sync(0xffffffff, x);
  y = __reduce_add_sync(0xffffffff, y);
  both = __reduce_add_sync(0xffffffff, both);
  if (!lane) {
    // The upstream intersection matrix is FP16, its area reductions are FP32.
    float inter = __half2float(__int2half_rn(both));
    float denom = fmaxf(1.f, max(1, x) + max(1, y) - inter);
    if (inter / denom > a.mask_iou)
      atomicOr(blockers(a, j) + (i % K) / 32, 1u << ((i % K) % 32));
  }
}

// One warp per 32 proposals. Most pairs have no overlap. Stage only rows
// with incoming edges, then resolve them in score order per camera.
__global__ void compact(Args a, int batch) {
  __shared__ unsigned live[2 * GROUPS], pending[2 * GROUPS];
  __shared__ uint4 parents[2 * K];
  State& s = *a.state;
  int t = threadIdx.x, lane = t % 32, warp = t / 32;
  int f = warp / GROUPS, i = t % (GROUPS * 32), pos = f * K + i;
  bool active = f < batch && i < K;
  int id = active && a.mask_bits ? s.ids[pos] : pos;
  bool keep = active && (a.mask_bits ? id >= 0 : candidate(a, id));
  bool has_edges = false;
  if (keep && a.mask_bits && a.mask_iou < 1.f) {
    uint4 row = *reinterpret_cast<uint4*>(blockers(a, pos));
    has_edges = row.x | row.y | row.z | row.w;
    if (has_edges) parents[pos] = row;
  }
  unsigned valid = __ballot_sync(0xffffffff, keep);
  unsigned edges = __ballot_sync(0xffffffff, has_edges);
  if (!lane) {
    live[warp] = valid;
    pending[warp] = edges;
  }
  __syncthreads();
  // Each row references earlier ids only. Test the updated winners so a
  // rejected mask cannot suppress another, even across a word boundary.
  if (t < batch) {
    unsigned* winners = live + t * GROUPS;
    for (int g = 0; g < GROUPS; ++g) {
      for (unsigned todo = pending[t * GROUPS + g]; todo; todo &= todo - 1) {
        int k = __ffs(todo) - 1;
        uint4 p = parents[t * K + g * 32 + k];
        if ((p.x & winners[0]) | (p.y & winners[1]) |
            (p.z & winners[2]) | (p.w & winners[3]))
          winners[g] &= ~(1u << k);
      }
    }
  }
  __syncthreads();
  int n = 0, base = 0;
#pragma unroll
  for (int w = 0; w < 2 * GROUPS; ++w) {
    int count = __popc(live[w]);
    if (w < warp) base += count;
    n += count;
  }
  if (live[warp] & (1u << lane))
    s.ids[base + __popc(live[warp] & ((1u << lane) - 1))] = id;
  if (!t) {
    s.chosen = -1;
    s.proposals = s.total = n;
    s.offset = s.launches = s.done = s.error = 0;
    s.batch = batch;
  }
}
__global__ void pack_output(Args a) {
  int k = blockIdx.y;
  if (k >= a.state->total) return;
  if (a.query().position != -1 && k != a.state->chosen) return;
  int id = a.state->ids[k], i = blockIdx.x * blockDim.x + threadIdx.x;
  ((int*)a.packed)[k * P / 32 + i] = a.rowstats[(id * P / 32 + i) * 2 + 1];
  if (!i) {
    Row r = a.rows[id];
    if (a.query().position == -1) a.scores[k] = a.ranked[k];
    int* p = a.host + 8 + 8 * k;
    p[0] = id / K;
    p[1] = __float_as_int(a.boxes[id].score);
    p[2] = r.vl;
    p[3] = r.vt;
    p[4] = r.vr;
    p[5] = r.vb;
    p[6] = r.mx * 3 / (2 * W);
    p[7] = r.my * 3 / (2 * W);
  }
}

// Antialiased bilinear filtering in crop coordinates; the original processor
// rounds the interpolated value to uint8 before normalizing to [-1,1].
struct Span {
  int start, n;
  float w[8];
};
__device__ Span weights(int k, int size, const float* table) {
  const float* p = table + ((size - 1) * S + k) * 9;
  Span span;
  span.start = int(p[0]);
  span.n = min(8, size - span.start);
#pragma unroll
  for (int i = 0; i < 8; i++) span.w[i] = p[i + 1];
  return span;
}
__global__ void crop(Args a) {
  int k = blockIdx.y, n = a.state->offset + k, idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= a.state->total) return;
  int id = a.state->ids[n], f = id / K;
  Row r = a.rows[id];
  int l = max(0, r.left - 8), t = max(0, r.top - 8);
  Span x = weights(idx % S, min(W, r.right + 8) - l, a.table);
  Span y = weights(idx / S, min(W, r.bottom + 8) - t, a.table);
  float acc[3] = {};
  for (int j = 0; j < y.n; j++) {
    if (y.w[j] == 0.f) continue;
    float h[3] = {};
    int pos = (t + y.start + j) * W + l + x.start;
    // Zero taps contribute exactly zero for finite RGB. Keep the FMA order.
#pragma unroll
    for (int i = 0; i < 8; i++) {
      if (i >= x.n || x.w[i] == 0.f) continue;
      bool hit = a.masks[id * P + pos + i];
#pragma unroll
      for (int c = 0; c < 3; c++) {
        int pixel = hit ? a.rgb(f)[(pos + i) * 3 + c] : 127;
        h[c] = fmaf(pixel, x.w[i], h[c]);
      }
    }
#pragma unroll
    for (int c = 0; c < 3; c++) acc[c] = fmaf(h[c], y.w[j], acc[c]);
  }
#pragma unroll
  for (int c = 0; c < 3; c++) {
    int out = (n * 3 + c) * S * S + idx;
    // Match upstream's separate FP32 multiply and subtract. An FMA
    // changes BF16 rounding at the gray padding value (127).
    float px = a.mask_bits ? (__fmul_rn(acc[c], 1.f / 255.f) - .5f) * 2.f
                           : (rintf(acc[c]) - 127.5f) / 127.5f;
    if (a.bf16) reinterpret_cast<__nv_bfloat16*>(a.pixels)[out] = __float2bfloat16(px);
    else a.pixels[out] = __float2half(px);
  }
}

// The graph table uses slot 0 for full tiles and slots 1..200 for exact batches. Empty
// frames finish without dispatching a matcher. Repeated launches reuse the same workspace.
__global__ void advance(Args a, int consumed) {
  State& s = *a.state;
  if (!consumed) s.detected = now_ns();
  // The classifier can discard proposals on the last launch. Track the
  // crop cursor independently of the number of retained regions.
  if (consumed) s.offset = min(s.offset + consumed, s.proposals);
  int left = s.proposals - s.offset;
  if (left > 0) {
    auto graph = a.next[left > 64 ? 0 : s.total];
    s.launches++;
    s.error = graph ? (int)cudaGraphLaunch(graph, cudaStreamGraphTailLaunch) : -1;
    if (!s.error) return;
  }
  s.done = !s.error;
  int* h = a.host;
  auto stamps = reinterpret_cast<unsigned long long*>(h + 8 + 2 * K * 8);
  stamps[0] = s.detected - s.started;
  stamps[1] = now_ns() - s.detected;
  h[0] = s.total;
  h[1] = s.offset;
  h[2] = s.launches;
  h[3] = s.error;
  h[7] = s.chosen;
  h[4] = s.done;
  h[5] = s.n[0];
  h[6] = s.batch == 2 ? s.n[1] : 0;
}
// The A800 preset has eight positive classes and seven negatives.
// Keep the variable-length path for custom vocabularies.
template <int POSITIVE, int LABELS>
__device__ Match rank_region(Args a, const float* scores, int i) {
  int positive = POSITIVE ? POSITIVE : a.positive;
  int labels = LABELS ? LABELS : a.labels;
  Match m = {};
  const float* row = scores + i * labels;
  for (int j = 0; j < 3; j++) m.cos[j] = -CUDART_INF_F;
  for (int j = 0; j < positive; j++) {
    int index = j;
    float v = row[j];
    for (int k = 0; k < 3; k++) {
      if (v > m.cos[k] || (v == m.cos[k] && index < m.top[k])) {
        float prev = m.cos[k];
        m.cos[k] = v;
        v = prev;
        int old = m.top[k];
        m.top[k] = index;
        index = old;
      }
    }
  }
  m.negative = -1;
  for (int j = positive; j < labels; j++) m.negative = fmaxf(m.negative, row[j]);
  m.margin = double(m.cos[0]) - double(fmaxf(m.negative, positive > 1 ? m.cos[1] : -1.f));
  m.rejected = m.negative >= m.cos[0] || m.margin < a.margin;
  m.category =
      (a.margin_policy ? m.rejected : m.negative >= m.cos[0]) ? positive : m.top[0];
  return m;
}

// Both cameras fit in one block. Stage each record in registers before
// compacting in place. Stable detector order is retained up to the cap.
__global__ void commit_scores(Args a, const float* logits, int chunk) {
  State& s = *a.state;
  int t = threadIdx.x, warp = t / 32, lane = t % 32;
  __shared__ unsigned live[2][8];
  __shared__ double margins[2 * K];
  __shared__ float scores[2 * K];
  int id = 0;
  Match m = {};
  bool filter = a.mask_bits && (a.drop_unknown || a.cap);
  bool keep = t < chunk;
  if (keep) {
    id = s.ids[t];
    m = a.positive == 8 && a.labels == 15 ? rank_region<8, 15>(a, logits, t)
                                         : rank_region<0, 0>(a, logits, t);
    if (!filter) a.ranked[t] = m;
    keep = !a.drop_unknown || m.category != a.positive;
    margins[t] = m.margin;
    scores[t] = a.boxes[id].score;
  }
  if (!filter) return;
  int camera = id / K;
  for (int f = 0; f < 2; ++f) {
    unsigned bits = __ballot_sync(0xffffffff, keep && f == camera);
    if (!lane) live[f][warp] = bits;
  }
  __syncthreads();
  int count[2] = {}, rank = 0;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    count[0] += __popc(live[0][w]);
    count[1] += __popc(live[1][w]);
    if (w <= warp)
      rank += __popc(live[camera][w] & (w == warp ? (1u << lane) - 1 : ~0u));
  }
  if (!t) s.total = a.cap ? min(count[0], a.cap) + min(count[1], a.cap)
                          : count[0] + count[1];
  if (!keep) return;
  if (a.cap && count[camera] > a.cap) {
    rank = 0;
    float score = scores[t];
    for (int w = 0; w < 8; ++w) {
      for (unsigned bits = live[camera][w]; bits; bits &= bits - 1) {
        int k = w * 32 + __ffs(bits) - 1;
        double other = margins[k];
        float prob = scores[k];
        rank += other > m.margin ||
                (other == m.margin && (prob > score || (prob == score && k < t)));
      }
    }
    if (rank >= a.cap) return;
  }
  if (camera) rank += a.cap ? min(count[0], a.cap) : count[0];
  s.ids[rank] = id;
  a.ranked[rank] = m;
}
// Only the final body needs to select a response for a single-target request.
__global__ void choose(Args a) {
  State& s = *a.state;
  const Query& q = a.query();
  if (q.position == -1 || q.position == -3) return;
  int best = -1, area = P + 1;
  bool hit = false;
  double quality = -CUDART_INF;
  for (int k = 0; k < s.total; k++) {
    int id = s.ids[k];
    double score = a.boxes[id].score;
    if (score < q.threshold) continue;
    if (q.position >= 0) {
      if (!a.masks[id * P + q.position]) continue;
      int size = a.rows[id].count;
      if (size < area || (size == area && score > quality)) {
        best = k;
        area = size;
        quality = score;
      }
    } else {
      Match m = a.ranked[k];
      bool text = q.hits[m.category];
      double value = double(m.cos[0]) - double(m.negative) + score;
      if ((text || m.cos[0] > m.negative) &&
          (text > hit || (text == hit && value > quality))) {
        best = k;
        hit = text;
        quality = value;
      }
    }
  }
  s.chosen = best;
}
extern "C" int start(Args* a, int batch, cudaStream_t stream) {
  if (a->mask_bits) resize512<<<1, 1, 0, stream>>>(*a);
  else resize512<<<dim3(D * D / 256, batch), 256, 0, stream>>>(*a);
  return cudaGetLastError();
}
extern "C" int nms(Args* a, int batch, cudaStream_t stream, half* raw, int64_t* order) {
  select_boxes<<<batch, TILE, 0, stream>>>(*a, raw, order);
  return cudaGetLastError();
}
extern "C" int regions(Args* a, int batch, cudaStream_t stream, float* logits) {
  mask_rows<<<dim3(W / ROWS, K * batch), ROWS * 32, 0, stream>>>(*a, logits);
  if (a->mask_bits && a->mask_iou < 1.f)
    sample_masks<<<dim3(TILES, K * batch), W / 4, 0, stream>>>(*a);
  summarize<<<K * batch, W, 0, stream>>>(*a);
  if (a->mask_bits) order_masks<<<batch, GROUPS * 32, 0, stream>>>(*a);
  if (a->mask_bits && a->mask_iou < 1.f)
    compare_masks<<<dim3((K * (K - 1) / 2 + 7) / 8, batch), 256, 0, stream>>>(*a);
  compact<<<1, 2 * GROUPS * 32, 0, stream>>>(*a, batch);

  advance<<<1, 1, 0, stream>>>(*a, 0);
  return cudaGetLastError();
}
extern "C" int crops(Args* a, int chunk, cudaStream_t stream) {
  crop<<<dim3(S * S / 256, chunk), 256, 0, stream>>>(*a);
  return cudaGetLastError();
}
// Keep every crop resident until the last tile. The matcher sees the exact
// number of proposals in a single GEMM even for a dual-camera 200-region frame.
extern "C" int tile(Args* a, cudaStream_t stream) {
  crop<<<dim3(S * S / 256, 64), 256, 0, stream>>>(*a);
  advance<<<1, 1, 0, stream>>>(*a, 64);
  return cudaGetLastError();
}
extern "C" int finish(Args* a, int chunk, cudaStream_t stream, float* scores) {
  commit_scores<<<1, 256, 0, stream>>>(*a, scores, chunk);
  choose<<<1, 1, 0, stream>>>(*a);
  // The classifier keeps at most cap regions per camera.
  int rows = a->mask_bits && a->cap ? min(chunk, 2 * a->cap) : chunk;
  pack_output<<<dim3(P / (32 * 256), rows), 256, 0, stream>>>(*a);
  advance<<<1, 1, 0, stream>>>(*a, chunk);
  return cudaGetLastError();
}

#include "geometry.cuh"
