// LIBERO geometry. All launches follow FastSeg's stream. No framework pointers
// cross the ABI except the existing Args and contiguous tensor storage.
namespace geometry {
constexpr int capacity = 64;
struct Camera {
  double fx, fy, cx, cy, world[12];
};
__global__ void project(const float* depth, Camera c, double* xyz) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  double z = depth[i], x = (i % W - c.cx) * z / c.fx, y = (i / W - c.cy) * z / c.fy;
  for (int j = 0; j < 3; ++j) {
    auto m = c.world + 4 * j;
    xyz[3 * i + j] = z > 0 ? ((m[0]*x + m[1]*y) + m[2]*z) + m[3] : CUDART_NAN;
  }
}
__global__ void locate(const double* xyz, int i, double3 offset, double* output) {
  double d[] = {offset.x, offset.y, offset.z};
  for (int j = 0; j < 3; ++j) {
    double x = xyz[3 * i + j];
    output[j] = x;
    output[3 + j] = x + d[j];
  }
}

// The first row is a header (size and next ID). Afterwards come 64 retained
// objects, scratch for new objects, and one descriptor for each candidate.
struct Object {
  double center[3], rgb[3], lo[3], hi[3];
  double id, category, seen, sector[2], near[2], above[2], tie;
};
static_assert(sizeof(Object) == 22 * sizeof(double));
__device__ double quantile(const double* x, int n, double q) {
  double p = q * (n - 1);
  int i = int(p);
  double a = x[i], b = x[min(i + 1, n - 1)], f = p - i;
  return f < .5 ? a + (b - a) * f : b - (b - a) * (1 - f);
}

// One block per mask. The ballot words already exclude invalid depth.
// Prefix counts give the exact flatnonzero()[::ceil(count / 256)] order.
__global__ void describe(Args a, const double* left, const double* right,
                         int minimum, Object* descriptions) {
  int k = blockIdx.x, t = threadIdx.x;
  if (k >= a.state->total) return;
  int id = a.state->ids[k], camera = id / K;
  Row row = a.rows[id];
  Object& out = descriptions[k];
  if (row.count < minimum) {
    if (!t) out.seen = 0;
    return;
  }
  __shared__ int scan[256], selected[256], rgb[3][256];
  __shared__ double point[3][256];
  const int* words = a.rowstats + id * (P / 32) * 2 + 1;
  int count = 0;
  for (int i = 0; i < 32; i++) count += __popc(words[2 * (32*t+i)]);
  scan[t] = count;
  __syncthreads();
  for (int s = 1; s < 256; s *= 2) {
    int add = t >= s ? scan[t - s] : 0;
    __syncthreads();
    scan[t] += add;
    __syncthreads();
  }
  int stride = (row.count + 255) / 256, n = (row.count + stride - 1) / stride;
  int base = scan[t] - count;
  int index = (base + stride - 1) / stride;
  if (index * stride < scan[t]) {
    for (int i = 0; i < 32; i++) {
      unsigned bits = words[2 * (32*t+i)];
      int end = base + __popc(bits);
      while (index * stride < end) {
        unsigned remaining = bits;
        for (int j = 0; j < index * stride - base; j++) remaining &= remaining - 1;
        selected[index++] = t * 1024 + i * 32 + __ffs(remaining) - 1;
      }
      base = end;
    }
  }
  __syncthreads();
  const double* xyz = camera ? right : left;
  for (int j = 0; j < 3; j++) {
    point[j][t] = t < n ? xyz[3*selected[t]+j] : CUDART_INF;
    rgb[j][t] = t < n ? a.rgb(camera)[3*selected[t]+j] : 0;
  }
  __syncthreads();
  for (int size = 2; size <= 256; size *= 2) {
    for (int s = size / 2; s; s /= 2) {
      int other = t ^ s;
      if (other > t) {
        for (int j = 0; j < 3; j++) {
          double l = point[j][t], r = point[j][other];
          if ((l > r) != bool(t & size)) {
            point[j][t] = r;
            point[j][other] = l;
          }
        }
      }
      __syncthreads();
    }
    if (t < 256 / size)
      for (int j = 0; j < 3; j++) rgb[j][t] += rgb[j][t + 256 / size];
    __syncthreads();
  }
  if (t < 3) {
    out.center[t] = quantile(point[t], n, .50);
    out.lo[t] = quantile(point[t], n, .02);
    out.hi[t] = quantile(point[t], n, .98);
    out.rgb[t] = double(rgb[t][0]) / n / 255.;
  }
  if (!t) {
    out.category = a.ranked[k].category;
    out.seen = 1 << camera;
    out.sector[camera] = row.mx * 3 / (2 * W) + 3 * (row.my * 3 / (2 * W));
    out.sector[1-camera] = -1;
  }
}

__device__ double distance(const double* a, const double* b) {
  double x = a[0]-b[0], y = a[1]-b[1], z = a[2]-b[2];
  return sqrt(x*x + y*y + z*z);
}

// Preserve the sequential RPent decisions. Stage only the fields used by the
// greedy search; a slot points at the latest original row or new descriptor.
struct Feature {
  double center[3], rgb[3];
  int category, seen, id, sector[2];
};
__global__ void associate(Args a, Object* storage) {
  int lane = threadIdx.x;
  Object* table = storage + 1;
  Object* input = table + capacity + 2 * K;
  int size = int(storage->center[0]), next = int(storage->center[1]);
  int total = a.state->total;
  __shared__ Feature features[capacity + 2 * K];
  __shared__ int slot[capacity + 2 * K], keep[capacity];
  for (int i = lane; i < capacity + total; i += 32) {
    if (i >= size && i < capacity) continue;
    const Object& src = i < capacity ? table[i] : input[i - capacity];
    Feature& f = features[i];
    f.seen = i < capacity ? 0 : int(src.seen);
    if (i >= capacity && !f.seen) continue;
    for (int j = 0; j < 3; ++j) {
      f.center[j] = src.center[j];
      f.rgb[j] = src.rgb[j];
    }
    f.category = int(src.category);
    f.sector[0] = int(src.sector[0]);
    f.sector[1] = int(src.sector[1]);
    if (i < capacity) {
      f.id = int(src.id);
      slot[i] = i;
    }
  }
  __syncwarp();
  for (int k = capacity; k < capacity + total; k++) {
    Feature& x = features[k];
    int flag = x.seen;
    if (!flag) continue;
    double best = CUDART_INF;
    int idx = -1, key = INT_MAX;
    for (int i = lane; i < size; i += 32) {
      const Feature& y = features[slot[i]];
      if (y.seen & flag) continue;
      if (x.category != y.category && x.category != a.positive && y.category != a.positive)
        continue;
      double d = distance(x.center, y.center), c = distance(x.rgb, y.rgb);
      double score = d + .05 * c;
      if (d < .06 && c < .35 && (score < best || (score == best && y.id < key))) {
        best = score;
        idx = i;
        key = y.id;
      }
    }
    for (int s = 16; s; s /= 2) {
      double v = __shfl_down_sync(0xffffffff, best, s);
      int i = __shfl_down_sync(0xffffffff, idx, s);
      int id = __shfl_down_sync(0xffffffff, key, s);
      if (v < best || (v == best && id < key)) {
        best = v;
        idx = i;
        key = id;
      }
    }
    idx = __shfl_sync(0xffffffff, idx, 0);
    __syncwarp();
    if (!lane) {
      if (idx < 0) {
        x.id = next;
        slot[size] = k;
      } else {
        const Feature& y = features[slot[idx]];
        x.id = y.id;
        x.seen = flag | y.seen;
        x.sector[flag == 1] = y.sector[flag == 1];
        slot[idx] = k;
      }
    }
    if (idx < 0) {
      size++;
      next++;
    }
    __syncwarp();
  }
  // Stable partition by visibility in batches of 32. Read all selected rows
  // before reusing either the history or the description array.
  int n = 0;
  for (int pass = 0; pass < 2; pass++) {
    for (int base = 0; base < size && n < capacity; base += 32) {
      int i = base + lane;
      int j = i < size ? slot[i] : -1;
      bool take = j >= 0 && ((features[j].seen == 0) == pass);
      unsigned mask = __ballot_sync(0xffffffff, take);
      int dst = n + __popc(mask & ((1u << lane) - 1));
      if (take && dst < capacity) keep[dst] = j;
      n = min(capacity, n + __popc(mask));
    }
  }
  __syncwarp();
  Object rows[2];
#pragma unroll
  for (int r = 0; r < 2; r++) {
    int i = lane + 32 * r;
    if (i >= n) continue;
    int j = keep[i];
    rows[r] = j < capacity ? table[j] : input[j - capacity];
    const Feature& f = features[j];
    rows[r].id = f.id;
    rows[r].seen = f.seen;
    rows[r].sector[0] = f.sector[0];
    rows[r].sector[1] = f.sector[1];
  }
  __syncwarp();
#pragma unroll
  for (int r = 0; r < 2; r++) {
    int i = lane + 32 * r;
    if (i < n) table[i] = input[i] = rows[r];
  }
  if (!lane) {
    storage->center[0] = n;
    storage->center[1] = next;
  }
}

__global__ void relations(Object* storage) {
  int i = threadIdx.x, n = int(storage->center[0]);
  Object* table = storage + 1;
  if (i >= n || !table[i].seen) return;
  Object& x = table[i];
  double d0 = .25, d1 = .25;
  int first = -1, second = -1;
  x.tie = 0;
  for (int j = 0; j < n && table[j].seen; j++) {
    if (i == j) continue;
    double d = distance(x.center, table[j].center);
    if (d < .25 && (d == d0 || d == d1)) x.tie = 1;
    if (d < d0) { d1 = d0; second = first; d0 = d; first = j; }
    else if (d < d1) { d1 = d; second = j; }
  }
  for (int k = 0; k < 2; ++k) {
    int j = k ? second : first;
    x.near[k] = j;
    if (j < 0) continue;
    auto y = table[j].center;
    double dx = x.center[0]-y[0], dy = x.center[1]-y[1], dz = x.center[2]-y[2];
    x.above[k] = sqrt(dx*dx+dy*dy) < .08 && fabs(dz) > .03 ? (dz > 0 ? 1 : -1) : 0;
  }
}
}  // namespace geometry

extern "C" int project_depth(cudaStream_t stream, float* depth, double* camera, double* xyz) {
  geometry::Camera c;
  memcpy(&c, camera, sizeof(c));
  geometry::project<<<P/256, 256, 0, stream>>>(depth, c, xyz);
  return cudaGetLastError();
}
extern "C" int locate_target(cudaStream_t stream, double* xyz, int pixel, double x,
                              double y, double z, double* output) {
  if (pixel < 0 || pixel >= P) return cudaErrorInvalidValue;
  geometry::locate<<<1, 1, 0, stream>>>(xyz, pixel, make_double3(x,y,z), output);
  return cudaGetLastError();
}
extern "C" int update_map(Args* a, cudaStream_t stream, double* left, double* right,
                          int minimum, geometry::Object* storage) {
  geometry::describe<<<2*K, 256, 0, stream>>>(*a, left, right, minimum, storage+1+64+2*K);
  geometry::associate<<<1, 32, 0, stream>>>(*a, storage);
  geometry::relations<<<1, 64, 0, stream>>>(storage);
  return cudaGetLastError();
}
