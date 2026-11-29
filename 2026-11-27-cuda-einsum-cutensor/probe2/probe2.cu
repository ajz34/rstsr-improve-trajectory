// probe2.cu -- cuTENSOR fact-finding probe #2: reductions, permutations, contraction semantics.
// Correctness only (no timing).  Every tensor is tiny (extents <= 64); the only exception is
// A8 (1e6-element sum, 8 MB), which the task requests explicitly.
//
// Usage: probe2 [group ...]      groups: A A8 B C D X null   (default: A A8 B C D X)
// Group `null` passes C = nullptr with beta = 0 and is meant to run in its own process.
#include <cuComplex.h>
#include <cuda_runtime.h>
#include <cutensor.h>

#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using cdouble = std::complex<double>;
using cd = cuDoubleComplex;

// ---------------------------------------------------------------------------------------------- reporting
struct Row {
  std::string id, verdict, detail, note;
  bool invalid = false;  // intentionally invalid input probe (its rejection/acceptance is the result)
};
static std::vector<Row> g_rows;
static size_t g_maxAlloc = 0, g_sumAlloc = 0;

static std::string f3(double v) {
  char b[64];
  snprintf(b, sizeof b, "%.3e", v);
  return b;
}
static std::string u64s(uint64_t b) {
  char s[64];
  snprintf(s, sizeof s, "%llu", (unsigned long long)b);
  return s;
}
static void emit(const std::string& id, const std::string& verdict, const std::string& detail,
                 const std::string& note, bool invalid = false) {
  g_rows.push_back({id, verdict, detail, note, invalid});
  std::string line = "[" + id + "] " + verdict;
  if (!detail.empty()) line += "  " + detail;
  if (!note.empty()) line += "  -- " + note;
  printf("%s\n", line.c_str());
  fflush(stdout);
}

// ---------------------------------------------------------------------------------------------- device buffers
struct DevBuf {
  void* p = nullptr;
  size_t bytes = 0;
  DevBuf() = default;
  explicit DevBuf(size_t n) { alloc(n); }
  ~DevBuf() {
    if (p) cudaFree(p);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : p(o.p), bytes(o.bytes) {
    o.p = nullptr;
    o.bytes = 0;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      if (p) cudaFree(p);
      p = o.p;
      bytes = o.bytes;
      o.p = nullptr;
      o.bytes = 0;
    }
    return *this;
  }
  bool alloc(size_t n) {
    bytes = n;
    cudaError_t e = cudaMalloc(&p, std::max<size_t>(n, 256));
    if (e != cudaSuccess) {
      fprintf(stderr, "cudaMalloc(%zu) failed: %s\n", n, cudaGetErrorString(e));
      p = nullptr;
      return false;
    }
    g_maxAlloc = std::max(g_maxAlloc, n);
    g_sumAlloc += n;
    return true;
  }
};

static std::mt19937_64 g_rng(20261127ull);
static std::uniform_real_distribution<double> g_ur(-1.0, 1.0);
static std::vector<cdouble> randc(size_t n, bool cplx) {
  std::vector<cdouble> v(n);
  for (auto& z : v) z = cdouble(g_ur(g_rng), cplx ? g_ur(g_rng) : 0.0);
  return v;
}
static size_t elemBytes(bool cplx) { return cplx ? 16 : 8; }
static bool upload(DevBuf& d, const std::vector<cdouble>& h, bool cplx) {
  if (!d.alloc(h.size() * elemBytes(cplx))) return false;
  if (cplx) return cudaMemcpy(d.p, h.data(), h.size() * 16, cudaMemcpyHostToDevice) == cudaSuccess;
  std::vector<double> r(h.size());
  for (size_t i = 0; i < h.size(); ++i) r[i] = h[i].real();
  return cudaMemcpy(d.p, r.data(), h.size() * 8, cudaMemcpyHostToDevice) == cudaSuccess;
}
static std::vector<cdouble> download(const DevBuf& d, size_t n, bool cplx) {
  std::vector<cdouble> h(n);
  if (cplx) {
    cudaMemcpy(h.data(), d.p, n * 16, cudaMemcpyDeviceToHost);
    return h;
  }
  std::vector<double> r(n);
  cudaMemcpy(r.data(), d.p, n * 8, cudaMemcpyDeviceToHost);
  for (size_t i = 0; i < n; ++i) h[i] = r[i];
  return h;
}

// ---------------------------------------------------------------------------------------------- CPU reference
// Host data is always kept as complex; real tensors simply have zero imaginary parts.
struct HView {
  const cdouble* back = nullptr;  // backing array
  int64_t base = 0;               // element offset of the view inside `back`
  std::vector<int32_t> modes;
  std::vector<int64_t> ext, stride;
  const cdouble& at(int64_t off) const { return back[base + off]; }
};
static size_t numel(const std::vector<int64_t>& e) {
  size_t n = 1;
  for (auto x : e) n *= (size_t)x;
  return n;
}
static int64_t offOf(const HView& v, const int64_t* idx) {
  int64_t o = 0;
  for (size_t d = 0; d < v.modes.size(); ++d) o += idx[v.modes[d]] * v.stride[d];
  return o;
}
static cdouble applyOp(cdouble z, bool conj) { return conj ? std::conj(z) : z; }

// Row-major enumeration of all index tuples of (modes, ext); idx[mode] is updated in place.
template <class F>
static void forEach(const std::vector<int32_t>& modes, const std::vector<int64_t>& ext, int64_t* idx, F&& fn) {
  const int n = (int)modes.size();
  int64_t total = 1;
  for (auto e : ext) total *= e;
  for (int64_t lin = 0; lin < total; ++lin) {
    int64_t t = lin;
    for (int d = n - 1; d >= 0; --d) {
      idx[modes[d]] = t % ext[d];
      t /= ext[d];
    }
    fn(lin);
  }
}
static std::vector<int64_t> denseStrides(const std::vector<int64_t>& ext) {
  std::vector<int64_t> s(ext.size());
  int64_t acc = 1;
  for (int d = (int)ext.size() - 1; d >= 0; --d) {
    s[d] = acc;
    acc *= ext[d];
  }
  return s;
}
static int64_t denseLin(const std::vector<int32_t>& modes, const std::vector<int64_t>& ds, const int64_t* idx) {
  int64_t lin = 0;
  for (size_t d = 0; d < modes.size(); ++d) lin += idx[modes[d]] * ds[d];
  return lin;
}
// Dense image (D's mode order) of beta*C, or zeros.
static std::vector<cdouble> initOut(cdouble beta, const HView* C, const HView& D) {
  std::vector<cdouble> out(numel(D.ext), cdouble(0, 0));
  if (!C || beta == cdouble(0, 0)) return out;
  int64_t idx[256] = {0};
  forEach(D.modes, D.ext, idx, [&](int64_t lin) { out[lin] = beta * C->at(offOf(*C, idx)); });
  return out;
}
static std::vector<cdouble> refReduce(cdouble alpha, const HView& A, bool conjA, const HView& D, cdouble beta,
                                      const HView* C) {
  auto out = initOut(beta, C, D);
  auto ds = denseStrides(D.ext);
  int64_t idx[256] = {0};
  forEach(A.modes, A.ext, idx,
          [&](int64_t) { out[denseLin(D.modes, ds, idx)] += alpha * applyOp(A.at(offOf(A, idx)), conjA); });
  return out;
}
static std::vector<cdouble> refPermute(cdouble alpha, const HView& A, bool conjA, const HView& D) {
  std::vector<cdouble> out(numel(D.ext));
  int64_t idx[256] = {0};
  forEach(D.modes, D.ext, idx,
          [&](int64_t lin) { out[lin] = alpha * applyOp(A.at(offOf(A, idx)), conjA); });
  return out;
}
static std::vector<cdouble> refContract(cdouble alpha, const HView& A, bool conjA, const HView& B, bool conjB,
                                        cdouble beta, const HView* C, const HView& D) {
  auto out = initOut(beta, C, D);
  auto ds = denseStrides(D.ext);
  std::vector<int32_t> um;
  std::vector<int64_t> ue;
  auto add = [&](const HView& v) {
    for (size_t d = 0; d < v.modes.size(); ++d) {
      if (std::find(um.begin(), um.end(), v.modes[d]) == um.end()) {
        um.push_back(v.modes[d]);
        ue.push_back(v.ext[d]);
      }
    }
  };
  add(A);
  add(B);
  add(D);
  int64_t idx[256] = {0};
  forEach(um, ue, idx, [&](int64_t) {
    out[denseLin(D.modes, ds, idx)] +=
        alpha * applyOp(A.at(offOf(A, idx)), conjA) * applyOp(B.at(offOf(B, idx)), conjB);
  });
  return out;
}
static std::vector<cdouble> gather(const std::vector<cdouble>& back, const HView& v) {
  std::vector<cdouble> out(numel(v.ext));
  int64_t idx[256] = {0};
  forEach(v.modes, v.ext, idx, [&](int64_t lin) { out[lin] = back[v.base + offOf(v, idx)]; });
  return out;
}
static double maxAbsDiff(const std::vector<cdouble>& a, const std::vector<cdouble>& b) {
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}
static double maxAbs(const std::vector<cdouble>& a) {
  double m = 0;
  for (auto& z : a) m = std::max(m, std::abs(z));
  return m;
}
static bool sameBits(const cdouble& a, const cdouble& b) {
  uint64_t xa[2], xb[2];
  std::memcpy(xa, &a, 16);
  std::memcpy(xb, &b, 16);
  return xa[0] == xb[0] && xa[1] == xb[1];
}

// ---------------------------------------------------------------------------------------------- cuTENSOR pipeline
static void* g_ws = nullptr;
static const uint64_t g_wsBytes = 4ull << 20;
static cudaStream_t g_stream = nullptr;
static bool g_dummyArrays = false;  // rank-0 descriptors: pass non-null dummy arrays instead of nullptr
static const int64_t g_dummyI64[1] = {0};
static const int32_t g_dummyI32[1] = {0};

static const int64_t* arrOrNull(const std::vector<int64_t>& v) {
  return v.empty() ? (g_dummyArrays ? g_dummyI64 : nullptr) : v.data();
}
static const int32_t* arrOrNull(const std::vector<int32_t>& v) {
  return v.empty() ? (g_dummyArrays ? g_dummyI32 : nullptr) : v.data();
}
static uint32_t ptrAlign(const void* p) {
  uintptr_t a = reinterpret_cast<uintptr_t>(p);
  uint32_t al = 1;
  while (al < 256 && (a & al) == 0) al <<= 1;
  return al;
}

struct Status {
  cutensorStatus_t st = CUTENSOR_STATUS_SUCCESS;
  cudaError_t cu = cudaSuccess;
  const char* step = "";
  bool ok() const { return st == CUTENSOR_STATUS_SUCCESS && cu == cudaSuccess; }
  std::string str() const {
    if (st != CUTENSOR_STATUS_SUCCESS) return std::string(cutensorGetErrorString(st)) + " @" + step;
    if (cu != cudaSuccess) return std::string("CUDA error: ") + cudaGetErrorString(cu) + " @" + step;
    return "SUCCESS";
  }
};
struct TSpec {
  std::vector<int64_t> ext, stride;
  cudaDataType_t dtype;
  uint32_t align;
};
struct OpPlan {
  cutensorTensorDescriptor_t d[4] = {nullptr, nullptr, nullptr, nullptr};  // A, B, C, D
  cutensorOperationDescriptor_t op = nullptr;
  cutensorPlanPreference_t pref = nullptr;
  cutensorPlan_t plan = nullptr;
  uint64_t wsEstimate = 0, wsLimit = 0;
  ~OpPlan() {
    if (plan) cutensorDestroyPlan(plan);
    if (pref) cutensorDestroyPlanPreference(pref);
    if (op) cutensorDestroyOperationDescriptor(op);
    for (auto& x : d)
      if (x) cutensorDestroyTensorDescriptor(x);
  }
};
static cutensorStatus_t mkDesc(cutensorHandle_t h, cutensorTensorDescriptor_t* d, const TSpec& s) {
  return cutensorCreateTensorDescriptor(h, d, (uint32_t)s.ext.size(), arrOrNull(s.ext), arrOrNull(s.stride), s.dtype,
                                        s.align);
}

#define CUT(stmt, stepName)                \
  do {                                     \
    S.st = (stmt);                         \
    if (S.st != CUTENSOR_STATUS_SUCCESS) { \
      S.step = stepName;                   \
      return false;                        \
    }                                      \
  } while (0)
#define CU(stmt, stepName)              \
  do {                                  \
    S.cu = (stmt);                      \
    if (S.cu != cudaSuccess) {          \
      S.step = stepName;                \
      return false;                     \
    }                                   \
  } while (0)

static bool makePlan(cutensorHandle_t h, Status& S, OpPlan& P) {
  CUT(cutensorCreatePlanPreference(h, &P.pref, CUTENSOR_ALGO_DEFAULT, CUTENSOR_JIT_MODE_NONE),
      "cutensorCreatePlanPreference");
  CUT(cutensorEstimateWorkspaceSize(h, P.op, P.pref, CUTENSOR_WORKSPACE_DEFAULT, &P.wsEstimate),
      "cutensorEstimateWorkspaceSize");
  P.wsLimit = std::min<uint64_t>(P.wsEstimate, g_wsBytes);
  CUT(cutensorCreatePlan(h, &P.plan, P.op, P.pref, P.wsLimit), "cutensorCreatePlan");
  return true;
}
struct Scalars {
  double r[2] = {0, 0};
  cd c[2] = {{0, 0}, {0, 0}};
  Scalars(bool cplx, const cdouble& alpha, const cdouble& beta) {
    r[0] = alpha.real();
    r[1] = beta.real();
    c[0] = cd{alpha.real(), alpha.imag()};
    c[1] = cd{beta.real(), beta.imag()};
    (void)cplx;
  }
};

// A (strided) device tensor: backing buffer + host copy + strided view.
struct DTensor {
  DevBuf buf;
  std::vector<cdouble> host;  // backing host data (reference)
  std::vector<int64_t> ext, stride;
  int64_t offset = 0;  // view offset into backing (elements)
  bool cplx = false;
  bool sentinel = false;
  void* ptr() const { return static_cast<char*>(buf.p) + offset * elemBytes(cplx); }
  HView view(std::vector<int32_t> modes) const {
    return HView{host.data(), offset, std::move(modes), ext, stride};
  }
  TSpec spec() const { return TSpec{ext, stride, cplx ? CUDA_C_64F : CUDA_R_64F, ptrAlign(ptr())}; }
};
// sentinelValue: if given, the backing is filled with it (to check what is / is not overwritten).
static bool fill(DTensor& t, std::vector<int64_t> ext, std::vector<int64_t> stride, size_t backing, int64_t offset,
                 bool cplx, const cdouble* sentinelValue = nullptr) {
  t.ext = std::move(ext);
  t.stride = std::move(stride);
  t.offset = offset;
  t.cplx = cplx;
  {  // the view must lie inside the backing buffer (guards the harness itself)
    int64_t last = offset;
    for (size_t d = 0; d < t.ext.size(); ++d) last += (t.ext[d] - 1) * t.stride[d];
    if (last >= 0 && (size_t)last >= backing) {
      fprintf(stderr, "HARNESS BUG: view of %zu elements reaches index %lld (backing %zu)\n", t.ext.size(),
              (long long)last, backing);
      abort();
    }
  }
  if (sentinelValue) {
    t.host.assign(backing, *sentinelValue);
    t.sentinel = true;
  } else {
    t.host = randc(backing, cplx);
  }
  return upload(t.buf, t.host, cplx);
}

// Reduction D = alpha*opReduce(opA(A)) + beta*C.  C == nullptr: C is D (same pointer); nullC: pass C = nullptr.
static bool runReduce(cutensorHandle_t h, Status& S, OpPlan& P, const DTensor& A, const std::vector<int32_t>& modeA,
                      cutensorOperator_t opA, const DTensor& D, const std::vector<int32_t>& modeD,
                      cutensorOperator_t opReduce, cutensorComputeDescriptor_t compute, const cdouble& alpha,
                      const cdouble& beta, const DTensor* C = nullptr, bool nullC = false) {
  CUT(mkDesc(h, &P.d[0], A.spec()), "descA");
  CUT(mkDesc(h, &P.d[2], C ? C->spec() : D.spec()), "descC");
  CUT(mkDesc(h, &P.d[3], D.spec()), "descD");
  CUT(cutensorCreateReduction(h, &P.op, P.d[0], arrOrNull(modeA), opA, P.d[2], arrOrNull(modeD),
                              CUTENSOR_OP_IDENTITY, P.d[3], arrOrNull(modeD), opReduce, compute),
      "cutensorCreateReduction");
  if (!makePlan(h, S, P)) return false;
  Scalars sc(A.cplx, alpha, beta);
  const void* Cptr = nullC ? nullptr : (C ? C->ptr() : D.ptr());
  if (A.cplx)
    CUT(cutensorReduce(h, P.plan, &sc.c[0], A.ptr(), &sc.c[1], Cptr, D.ptr(), g_ws, g_wsBytes, g_stream),
        "cutensorReduce");
  else
    CUT(cutensorReduce(h, P.plan, &sc.r[0], A.ptr(), &sc.r[1], Cptr, D.ptr(), g_ws, g_wsBytes, g_stream),
        "cutensorReduce");
  CU(cudaStreamSynchronize(g_stream), "cudaStreamSynchronize");
  CU(cudaGetLastError(), "cudaGetLastError");
  return true;
}
// Permutation B = alpha*opA(A).
static bool runPermute(cutensorHandle_t h, Status& S, OpPlan& P, const DTensor& A, const std::vector<int32_t>& modeA,
                       cutensorOperator_t opA, const DTensor& D, const std::vector<int32_t>& modeB,
                       cutensorComputeDescriptor_t compute, const cdouble& alpha) {
  CUT(mkDesc(h, &P.d[0], A.spec()), "descA");
  CUT(mkDesc(h, &P.d[1], D.spec()), "descB");
  CUT(cutensorCreatePermutation(h, &P.op, P.d[0], arrOrNull(modeA), opA, P.d[1], arrOrNull(modeB), compute),
      "cutensorCreatePermutation");
  if (!makePlan(h, S, P)) return false;
  Scalars sc(A.cplx, alpha, cdouble(0, 0));
  if (A.cplx)
    CUT(cutensorPermute(h, P.plan, &sc.c[0], A.ptr(), D.ptr(), g_stream), "cutensorPermute");
  else
    CUT(cutensorPermute(h, P.plan, &sc.r[0], A.ptr(), D.ptr(), g_stream), "cutensorPermute");
  CU(cudaStreamSynchronize(g_stream), "cudaStreamSynchronize");
  CU(cudaGetLastError(), "cudaGetLastError");
  return true;
}
// Contraction D = alpha*opA(A)*opB(B) + beta*C.
static bool runContract(cutensorHandle_t h, Status& S, OpPlan& P, const DTensor& A, const std::vector<int32_t>& modeA,
                        cutensorOperator_t opA, const DTensor& B, const std::vector<int32_t>& modeB,
                        cutensorOperator_t opB, const DTensor& C, const std::vector<int32_t>& modeC,
                        const DTensor& D, const std::vector<int32_t>& modeD, cutensorComputeDescriptor_t compute,
                        const cdouble& alpha, const cdouble& beta, bool nullC = false) {
  CUT(mkDesc(h, &P.d[0], A.spec()), "descA");
  CUT(mkDesc(h, &P.d[1], B.spec()), "descB");
  CUT(mkDesc(h, &P.d[2], C.spec()), "descC");
  CUT(mkDesc(h, &P.d[3], D.spec()), "descD");
  CUT(cutensorCreateContraction(h, &P.op, P.d[0], arrOrNull(modeA), opA, P.d[1], arrOrNull(modeB), opB, P.d[2],
                                arrOrNull(modeC), CUTENSOR_OP_IDENTITY, P.d[3], arrOrNull(modeD), compute),
      "cutensorCreateContraction");
  if (!makePlan(h, S, P)) return false;
  Scalars sc(A.cplx, alpha, beta);
  const void* Cptr = nullC ? nullptr : C.ptr();
  if (A.cplx)
    CUT(cutensorContract(h, P.plan, &sc.c[0], A.ptr(), B.ptr(), &sc.c[1], Cptr, D.ptr(), g_ws, g_wsBytes, g_stream),
        "cutensorContract");
  else
    CUT(cutensorContract(h, P.plan, &sc.r[0], A.ptr(), B.ptr(), &sc.r[1], Cptr, D.ptr(), g_ws, g_wsBytes, g_stream),
        "cutensorContract");
  CU(cudaStreamSynchronize(g_stream), "cudaStreamSynchronize");
  CU(cudaGetLastError(), "cudaGetLastError");
  return true;
}

// Compares the device D against the reference (dense in modeD order) and emits one line.
// ref == nullptr: emit "ok" without comparing (status-only checks).
static void report(const std::string& id, const Status& S, const OpPlan& P, const DTensor& D,
                   const std::vector<int32_t>& modeD, const std::vector<cdouble>* ref, const std::string& note) {
  if (!S.ok()) {
    emit(id, "ERR", S.str(), note);
    return;
  }
  std::string ws;
  if (P.wsEstimate || P.wsLimit) ws = " ws=" + u64s(P.wsLimit) + "/" + u64s(P.wsEstimate) + "B";
  auto got = download(D.buf, D.host.size(), D.cplx);
  std::string extra;
  if (D.sentinel) {
    std::vector<char> in(D.host.size(), 0);
    int64_t idx[256] = {0};
    HView dv = D.view(modeD);
    forEach(modeD, D.ext, idx, [&](int64_t) { in[D.offset + offOf(dv, idx)] = 1; });
    size_t changed = 0;
    for (size_t i = 0; i < got.size(); ++i)
      if (!in[i] && !sameBits(got[i], D.host[i])) ++changed;
    extra = changed == 0 ? " untouched_ok=yes" : " untouched_ok=NO(" + std::to_string(changed) + " modified)";
  }
  if (!ref) {
    emit(id, "ok", ws, note + extra);
    return;
  }
  auto img = gather(got, D.view(modeD));
  double err = maxAbsDiff(img, *ref);
  double tol = 1e-12 * std::max(1.0, maxAbs(*ref));
  emit(id, err <= tol ? "ok" : "FAIL", "maxabs=" + f3(err) + ws, note + extra);
}

static const cdouble ONE(1.0, 0.0), ZERO(0.0, 0.0), ALPHA(1.5, 0.0), CALPHA(1.5, -0.5);
static const cdouble NANZ(NAN, NAN);
static const cdouble SENT(-12345.0, 0.0);  // real sentinel: real tensors download with imag = 0
static const cutensorComputeDescriptor_t F64 = CUTENSOR_COMPUTE_DESC_64F;
static const cutensorOperator_t ID = CUTENSOR_OP_IDENTITY;

// ---------------------------------------------------------------------------------------------- A: reductions
static bool g_rank0OK = false;

static void groupA(cutensorHandle_t h) {
  const int64_t m = 7, n = 13;             // 2-D tests: i = m, j = n
  const int64_t i3 = 5, j3 = 7, k3 = 13;   // 3-D tests: ijk = (5, 7, 13)
  const std::vector<int32_t> mI = {'i'}, mJ = {'j'}, mK = {'k'}, mS = {'s'};
  const std::vector<int32_t> mIJ = {'i', 'j'}, mIJK = {'i', 'j', 'k'}, mKI = {'k', 'i'};
  const std::vector<int64_t> e2 = {m, n}, e3 = {i3, j3, k3};
  // every 2nd row (first mode) of a bigger buffer
  const std::vector<int64_t> s2 = {2 * n, 1}, s3 = {2 * j3 * k3, k3, 1};

  {  // A1: ij->j
    DTensor A, D;
    fill(A, e2, s2, 2 * m * n, 0, false);
    fill(D, {n}, {1}, n, 0, false);
    auto ref = refReduce(ONE, A.view(mIJ), false, D.view(mJ), ZERO, nullptr);
    Status S;
    OpPlan P;
    runReduce(h, S, P, A, mIJ, ID, D, mJ, CUTENSOR_OP_ADD, F64, ONE, ZERO);
    report("A1", S, P, D, mJ, &ref, "ij->j; A 7x13 every-2nd-row slice stride (26,1); D contig (13)");
  }
  {  // A2: ij->i
    DTensor A, D;
    fill(A, e2, s2, 2 * m * n, 0, false);
    fill(D, {m}, {1}, m, 0, false);
    auto ref = refReduce(ONE, A.view(mIJ), false, D.view(mI), ZERO, nullptr);
    Status S;
    OpPlan P;
    runReduce(h, S, P, A, mIJ, ID, D, mI, CUTENSOR_OP_ADD, F64, ONE, ZERO);
    report("A2", S, P, D, mI, &ref, "ij->i (trailing mode reduced); A 7x13 slice stride (26,1); D contig (7)");
  }
  {  // A3: ijk->k
    DTensor A, D;
    fill(A, e3, s3, 2 * i3 * j3 * k3, 0, false);
    fill(D, {k3}, {1}, k3, 0, false);
    auto ref = refReduce(ONE, A.view(mIJK), false, D.view(mK), ZERO, nullptr);
    Status S;
    OpPlan P;
    runReduce(h, S, P, A, mIJK, ID, D, mK, CUTENSOR_OP_ADD, F64, ONE, ZERO);
    report("A3", S, P, D, mK, &ref, "ijk->k (two modes reduced); A 5x7x13 slice stride (182,13,1); D contig (13)");
  }
  {  // A4: ijk->ki
    DTensor A, D;
    fill(A, e3, s3, 2 * i3 * j3 * k3, 0, false);
    fill(D, {k3, i3}, {i3, 1}, k3 * i3, 0, false);
    auto ref = refReduce(ONE, A.view(mIJK), false, D.view(mKI), ZERO, nullptr);
    Status S;
    OpPlan P;
    runReduce(h, S, P, A, mIJK, ID, D, mKI, CUTENSOR_OP_ADD, F64, ONE, ZERO);
    report("A4", S, P, D, mKI, &ref, "ijk->ki; D contiguous as (13,5), modeD=[k,i]");
  }
  {  // A5: ij-> (full reduction)
    DTensor A, D;
    fill(A, e2, s2, 2 * m * n, 0, false);
    fill(D, {}, {}, 1, 0, false);
    auto ref = refReduce(ONE, A.view(mIJ), false, D.view({}), ZERO, nullptr);
    {  // (a) rank-0 D with nullptr arrays
      g_dummyArrays = false;
      Status S;
      OpPlan P;
      runReduce(h, S, P, A, mIJ, ID, D, {}, CUTENSOR_OP_ADD, F64, ONE, ZERO);
      report("A5a", S, P, D, {}, &ref,
             "ij-> full reduction; rank-0 D (numModes=0, nullptr extent/stride/mode arrays)");
      g_rank0OK = S.ok();
    }
    if (!g_rank0OK) {  // (b) rank-0 D with non-null dummy arrays
      g_dummyArrays = true;
      Status S;
      OpPlan P;
      runReduce(h, S, P, A, mIJ, ID, D, {}, CUTENSOR_OP_ADD, F64, ONE, ZERO);
      report("A5b", S, P, D, {}, &ref, "same, but non-null dummy arrays passed for the empty extent/stride/mode arrays");
      g_rank0OK = S.ok();
      g_dummyArrays = false;
    }
    if (!g_rank0OK) {  // (c) workaround: D with one mode of extent 1
      DTensor D1;
      fill(D1, {1}, {1}, 1, 0, false);
      Status S;
      OpPlan P;
      runReduce(h, S, P, A, mIJ, ID, D1, mS, CUTENSOR_OP_ADD, F64, ONE, ZERO);
      report("A5c", S, P, D1, mS, &ref, "workaround: D has one mode 's' of extent 1 (label not in A)");
    }
  }
  {  // A6: ij->j, c64, opA = CONJ
    DTensor A, D;
    fill(A, e2, s2, 2 * m * n, 0, true);
    fill(D, {n}, {1}, n, 0, true);
    auto ref = refReduce(ONE, A.view(mIJ), true, D.view(mJ), ZERO, nullptr);
    Status S;
    OpPlan P;
    runReduce(h, S, P, A, mIJ, CUTENSOR_OP_CONJ, D, mJ, CUTENSOR_OP_ADD, F64, ONE, ZERO);
    report("A6", S, P, D, mJ, &ref, "ij->j c64 with opA=CONJ; D = sum_i conj(A[i,j])");
  }
  {  // A7: broadcast operand described with the extent-1 mode omitted
    DTensor A, D;
    fill(A, {n}, {1}, n, 0, false);  // allocated as (1, n), described with modes [j]
    fill(D, {n}, {1}, n, 0, false);
    auto ref = refReduce(ONE, A.view(mJ), false, D.view(mJ), ZERO, nullptr);
    Status S;
    OpPlan P;
    runReduce(h, S, P, A, mJ, ID, D, mJ, CUTENSOR_OP_ADD, F64, ONE, ZERO);
    report("A7", S, P, D, mJ, &ref,
           "A allocated (1,13) described with modes [j] only; reduction is trivial (nothing reduced)");
  }
}

static void groupA8(cutensorHandle_t h) {
  const int64_t N = 1000000;
  DTensor A, D;
  fill(A, {N}, {1}, N, 0, false);
  long double sLD = 0;
  for (auto z : A.host) sLD += (long double)z.real();
  volatile double sSeq = 0;  // plain sequential double sum (volatile: no reassociation)
  for (auto z : A.host) sSeq = sSeq + z.real();
  std::vector<int32_t> modeD;
  if (g_rank0OK) {
    fill(D, {}, {}, 1, 0, false);
  } else {
    fill(D, {1}, {1}, 1, 0, false);
    modeD = {'s'};
  }
  Status S;
  OpPlan P;
  runReduce(h, S, P, A, {'i'}, ID, D, modeD, CUTENSOR_OP_ADD, F64, ONE, ZERO);
  if (!S.ok()) {
    report("A8", S, P, D, modeD, nullptr, "f64 sum of 1e6 values");
    return;
  }
  double g = download(D.buf, 1, false)[0].real();
  long double sumAbs = 0;
  for (auto z : A.host) sumAbs += std::abs((long double)z.real());
  const double ulp = std::nextafter((double)sLD, INFINITY) - (double)sLD;  // ulp at the magnitude of the sum
  auto rel = [](long double a, long double b) { return (double)std::abs(a - b) / (double)std::abs(b); };
  char g1[64], h1[64], l1[64];
  snprintf(g1, sizeof g1, "%.17g", g);
  snprintf(h1, sizeof h1, "%.17g", (double)sSeq);
  snprintf(l1, sizeof l1, "%.21Lg", sLD);
  std::string detail = std::string("rel(gpu,hostSeq)=") + f3(rel(g, (double)sSeq)) + " rel(gpu,hostLD)=" +
                      f3(rel(g, sLD)) + " rel(hostSeq,hostLD)=" + f3(rel((double)sSeq, sLD)) +
                      " abs(gpu-hostLD)/sum|x|=" + f3((double)(std::abs((long double)g - sLD) / sumAbs)) +
                      " abs(hostSeq-hostLD)/sum|x|=" + f3((double)(std::abs((long double)(double)sSeq - sLD) / sumAbs)) +
                      " err_in_ulp(gpu,hostSeq)=" + f3(std::abs(g - (double)sLD) / ulp) + "," +
                      f3(std::abs((double)sSeq - (double)sLD) / ulp);
  emit("A8", "info", detail,
       std::string("f64 sum of 1e6 uniform[-1,1) values; gpu=") + g1 + " hostSeq=" + h1 + " hostLD(long double)=" + l1 +
           "; rank-0 D=" + (g_rank0OK ? "yes" : "no"));
}

// ---------------------------------------------------------------------------------------------- B: permutations
static void groupB(cutensorHandle_t h) {
  const int64_t m = 7, n = 13;             // 2-D tests: i = m, j = n
  const int64_t i3 = 5, j3 = 7, k3 = 13;   // 3-D tests: ijk = (5, 7, 13)
  const std::vector<int32_t> mI = {'i'}, mJ = {'j'};
  const std::vector<int32_t> mIJ = {'i', 'j'}, mIJK = {'i', 'j', 'k'}, mJI = {'j', 'i'}, mKIJ = {'k', 'i', 'j'};
  const std::vector<int64_t> e2 = {m, n}, e3 = {i3, j3, k3};
  const std::vector<int64_t> s2 = {2 * n, 1}, s3 = {2 * j3 * k3, k3, 1};

  {  // B1: ij->ji
    DTensor A, D;
    fill(A, e2, s2, 2 * m * n, 0, false);
    fill(D, {n, m}, {m, 1}, n * m, 0, false);
    auto ref = refPermute(ONE, A.view(mIJ), false, D.view(mJI));
    Status S;
    OpPlan P;
    runPermute(h, S, P, A, mIJ, ID, D, mJI, F64, ONE);
    report("B1", S, P, D, mJI, &ref, "ij->ji; A 7x13 slice stride (26,1); D contig (13,7)");
  }
  {  // B2: ijk->kij
    DTensor A, D;
    fill(A, e3, s3, 2 * i3 * j3 * k3, 0, false);
    fill(D, {k3, i3, j3}, {i3 * j3, j3, 1}, k3 * i3 * j3, 0, false);
    auto ref = refPermute(ONE, A.view(mIJK), false, D.view(mKIJ));
    Status S;
    OpPlan P;
    runPermute(h, S, P, A, mIJK, ID, D, mKIJ, F64, ONE);
    report("B2", S, P, D, mKIJ, &ref,
           "ijk->kij (task wrote 'kia'; read as the 3-way permute); A 5x7x13 slice; D contig (13,5,7)");
  }
  {  // B3: i->ij broadcast by omitted mode
    DTensor A, D;
    fill(A, {m}, {1}, m, 0, false);
    fill(D, {m, n}, {n, 1}, m * n, 0, false);
    auto ref = refPermute(ONE, A.view(mI), false, D.view(mIJ));
    Status S;
    OpPlan P;
    runPermute(h, S, P, A, mI, ID, D, mIJ, F64, ONE);
    report("B3", S, P, D, mIJ, &ref, "i->ij broadcast by omitted mode; D contig (7,13)");
  }
  {  // B4: ij->ij identity
    DTensor A, D;
    fill(A, e2, s2, 2 * m * n, 0, false);
    fill(D, e2, {n, 1}, m * n, 0, false);
    auto ref = refPermute(ONE, A.view(mIJ), false, D.view(mIJ));
    Status S;
    OpPlan P;
    runPermute(h, S, P, A, mIJ, ID, D, mIJ, F64, ONE);
    report("B4", S, P, D, mIJ, &ref, "ij->ij identity permutation (strided copy); allowed?");
  }
  {  // B5: ij->ji c64 with CONJ
    DTensor A, D;
    fill(A, e2, s2, 2 * m * n, 0, true);
    fill(D, {n, m}, {m, 1}, n * m, 0, true);
    auto ref = refPermute(ONE, A.view(mIJ), true, D.view(mJI));
    Status S;
    OpPlan P;
    runPermute(h, S, P, A, mIJ, CUTENSOR_OP_CONJ, D, mJI, F64, ONE);
    report("B5", S, P, D, mJI, &ref, "ij->ji c64 with opA=CONJ; D contig (13,7)");
  }
  {  // B6: ij->ji into a strided D (every 2nd row of a (2m, n) buffer)
    DTensor A, D;
    fill(A, e2, s2, 2 * m * n, 0, false);
    fill(D, {n, m}, {1, 2 * n}, 2 * m * n, 0, false, &SENT);  // buffer (2m, n); modes [j, i], strides (1, 2n)
    auto ref = refPermute(ONE, A.view(mIJ), false, D.view(mJI));
    Status S;
    OpPlan P;
    runPermute(h, S, P, A, mIJ, ID, D, mJI, F64, ONE);
    report("B6", S, P, D, mJI, &ref,
           "ij->ji with D a strided view: every 2nd row of a (14,13) buffer, modeD=[j,i] strides (1,26)");
  }
  {  // B7a: A allocated (1, n), described with modes [j] -> D modes [j]
    DTensor A, D;
    fill(A, {n}, {1}, n, 0, false);
    fill(D, {n}, {1}, n, 0, false);
    auto ref = refPermute(ONE, A.view(mJ), false, D.view(mJ));
    Status S;
    OpPlan P;
    runPermute(h, S, P, A, mJ, ID, D, mJ, F64, ONE);
    report("B7a", S, P, D, mJ, &ref, "A allocated (1,13) described with modes [j]; D modes [j]: trivial copy");
  }
  {  // B7b: A allocated (m, 1), described with modes [i] -> D modes [i, j]  (the real i->ij broadcast)
    DTensor A, D;
    fill(A, {m}, {1}, m, 0, false);
    fill(D, {m, n}, {n, 1}, m * n, 0, false);
    auto ref = refPermute(ONE, A.view(mI), false, D.view(mIJ));
    Status S;
    OpPlan P;
    runPermute(h, S, P, A, mI, ID, D, mIJ, F64, ONE);
    report("B7b", S, P, D, mIJ, &ref, "A allocated (7,1) described with modes [i]; D modes [i,j] (7,13): real broadcast");
  }
}

// Debug dump of B6: what lands in the (2m, n) destination buffer, inside and outside the strided view?
static void groupB6dbg(cutensorHandle_t h) {
  const int64_t m = 7, n = 13;
  DTensor A, D;
  // A is filled with the readable pattern A[i,j] = 1 + 10 i + 100 j (every 2nd row of a (2m, n) buffer)
  std::vector<cdouble> pat(2 * m * n, cdouble(0, 0));
  for (int64_t i = 0; i < m; ++i)
    for (int64_t j = 0; j < n; ++j) pat[i * 2 * n + j] = cdouble(1 + 10 * i + 100 * j, 0);
  A.ext = {m, n};
  A.stride = {2 * n, 1};
  A.offset = 0;
  A.cplx = false;
  A.host = pat;
  upload(A.buf, A.host, false);
  fill(D, {n, m}, {1, 2 * n}, 2 * m * n, 0, false, &SENT);  // modes [j, i], strides (1, 2n)
  Status S;
  OpPlan P;
  runPermute(h, S, P, A, {'i', 'j'}, ID, D, {'j', 'i'}, F64, ONE);
  if (!S.ok()) {
    emit("B6dbg", "ERR", S.str(), "debug dump failed");
    return;
  }
  auto got = download(D.buf, D.host.size(), false);
  printf("[B6dbg] D buffer (14 rows x 13 cols); view = even rows; expected view value D[j,i] = A[i,j]; A[i,j] = 1 + 10 i + 100 j\n");
  for (int64_t row = 0; row < 2 * m; ++row) {
    std::string line = "  row " + std::to_string(row) +
                       (row % 2 == 0 ? " (view, i=" + std::to_string(row / 2) + "):" : " (OUTSIDE view)     :");
    for (int64_t col = 0; col < n; ++col) {
      char b[32];
      cdouble z = got[row * n + col];
      if (sameBits(z, SENT))
        snprintf(b, sizeof b, "     SENT");
      else
        snprintf(b, sizeof b, " %9.4g", z.real());
      line += b;
    }
    printf("%s\n", line.c_str());
  }
  emit("B6dbg", "info", "dump printed", "B6 destination buffer contents (pattern A[i,j] = 1 + 10 i + 100 j)");
}

// B6 follow-ups: strided (non-contiguous) destinations for the other operation kinds.
static void groupB6x(cutensorHandle_t h) {
  const int64_t m = 7, n = 13, k = 5;
  const std::vector<int32_t> mI = {'i'}, mIJ = {'i', 'j'}, mJI = {'j', 'i'}, mJK = {'j', 'k'}, mIK = {'i', 'k'},
                             mKI = {'k', 'i'};
  const std::vector<int64_t> eIJ = {m, n}, eJK = {n, k}, eIK = {m, k};
  {  // B6b: reduction ij->i into every 2nd element of a (14) buffer (stride 2)
    DTensor A, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n, 0, false);
    fill(D, {m}, {2}, 2 * m, 0, false, &SENT);
    auto ref = refReduce(ONE, A.view(mIJ), false, D.view(mI), ZERO, nullptr);
    Status S;
    OpPlan P;
    runReduce(h, S, P, A, mIJ, ID, D, mI, CUTENSOR_OP_ADD, F64, ONE, ZERO);
    report("B6b", S, P, D, mI, &ref, "(extra) reduction ij->i into D with stride 2 (every 2nd element of a 14-buffer)");
  }
  {  // B6c: contraction ij,jk->ik into every 2nd row of a (2m, k) buffer (strides (2k, 1))
    DTensor A, B, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n, 0, false);
    fill(B, eJK, {k, 1}, n * k, 0, false);
    fill(D, eIK, {2 * k, 1}, 2 * m * k, 0, false, &SENT);
    auto ref = refContract(ALPHA, A.view(mIJ), false, B.view(mJK), false, ZERO, nullptr, D.view(mIK));
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIJ, ID, B, mJK, ID, D, mIK, D, mIK, F64, ALPHA, ZERO);
    report("B6c", S, P, D, mIK, &ref, "(extra) contraction into D strides (10,1): every 2nd row of a (14,5) buffer");
  }
  {  // B6d: contraction ij,jk->ki into D modes [k, i] strides (1, 2k) in a (2m, k) buffer (transposed + sliced)
    DTensor A, B, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n, 0, false);
    fill(B, eJK, {k, 1}, n * k, 0, false);
    fill(D, {k, m}, {1, 2 * k}, 2 * m * k, 0, false, &SENT);
    auto ref = refContract(ALPHA, A.view(mIJ), false, B.view(mJK), false, ZERO, nullptr, D.view(mKI));
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIJ, ID, B, mJK, ID, D, mKI, D, mKI, F64, ALPHA, ZERO);
    report("B6d", S, P, D, mKI, &ref, "(extra) contraction ij,jk->ki into D modes [k,i] strides (1,10) in a (14,5) buffer");
  }
  {  // B6e: identity permutation ij->ij into every 2nd row of a (2m, n) buffer (strides (2n, 1))
    DTensor A, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n, 0, false);
    fill(D, eIJ, {2 * n, 1}, 2 * m * n, 0, false, &SENT);
    auto ref = refPermute(ONE, A.view(mIJ), false, D.view(mIJ));
    Status S;
    OpPlan P;
    runPermute(h, S, P, A, mIJ, ID, D, mIJ, F64, ONE);
    report("B6e", S, P, D, mIJ, &ref, "(extra) identity permutation into D strides (26,1): every 2nd row of a (14,13) buffer");
  }
  {  // B6f: permutation ij->ji into a gap-free column-major view: D modes [j, i] strides (m, 1) in an (m, n) buffer
    DTensor A, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n, 0, false);
    fill(D, {n, m}, {m, 1}, m * n, 0, false, &SENT);
    auto ref = refPermute(ONE, A.view(mIJ), false, D.view(mJI));
    Status S;
    OpPlan P;
    runPermute(h, S, P, A, mIJ, ID, D, mJI, F64, ONE);
    report("B6f", S, P, D, mJI, &ref, "(extra) permutation ij->ji into a column-major (interleaved, no gaps) D: strides (7,1)");
  }
}

// ---------------------------------------------------------------------------------------------- C: diagonal views
static void groupC(cutensorHandle_t h) {
  const int64_t n = 13, m = 5, p = 11;
  const std::vector<int32_t> mI = {'i'}, mJ = {'j'}, mIJ = {'i', 'j'}, mJK = {'j', 'k'}, mIK = {'i', 'k'};

  {  // C1: ii->i diagonal copy
    DTensor A, D;
    fill(A, {n}, {n + 1}, n * n, 0, false);  // (n, n) row-major, diagonal stride n+1
    fill(D, {n}, {1}, n, 0, false);
    auto ref = refPermute(ONE, A.view(mI), false, D.view(mI));
    Status S;
    OpPlan P;
    runPermute(h, S, P, A, mI, ID, D, mI, F64, ONE);
    report("C1", S, P, D, mI, &ref, "ii->i diagonal view: A (13,13) row-major, view extent 13 stride 14; D contig (13)");
  }
  {  // C2: iij->j
    DTensor A, D;
    fill(A, {n, m}, {n * m + m, 1}, n * n * m, 0, false);  // (n, n, m) row-major, diag of first two axes
    fill(D, {m}, {1}, m, 0, false);
    auto ref = refReduce(ONE, A.view(mIJ), false, D.view(mJ), ZERO, nullptr);
    Status S;
    OpPlan P;
    runReduce(h, S, P, A, mIJ, ID, D, mJ, CUTENSOR_OP_ADD, F64, ONE, ZERO);
    report("C2", S, P, D, mJ, &ref, "iij->j: diagonal view (13,5) strides (70,1) of a (13,13,5) tensor, reduce i; D (5)");
  }
  {  // C3: iij->ij
    DTensor A, D;
    fill(A, {n, m}, {n * m + m, 1}, n * n * m, 0, false);
    fill(D, {n, m}, {m, 1}, n * m, 0, false);
    auto ref = refPermute(ONE, A.view(mIJ), false, D.view(mIJ));
    Status S;
    OpPlan P;
    runPermute(h, S, P, A, mIJ, ID, D, mIJ, F64, ONE);
    report("C3", S, P, D, mIJ, &ref, "iij->ij: diagonal view (13,5) strides (70,1) copied into contig D (13,5)");
  }
  {  // C4: iij, jk->ik
    DTensor A, B, D;
    fill(A, {n, m}, {n * m + m, 1}, n * n * m, 0, false);
    fill(B, {m, p}, {p, 1}, m * p, 0, false);
    fill(D, {n, p}, {p, 1}, n * p, 0, false);
    auto ref = refContract(ALPHA, A.view(mIJ), false, B.view(mJK), false, ZERO, nullptr, D.view(mIK));
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIJ, ID, B, mJK, ID, D, mIK, D, mIK, F64, ALPHA, ZERO);
    report("C4", S, P, D, mIK, &ref, "iij,jk->ik: diag view (13,5) strides (70,1) x (5,11); D (13,11); alpha=1.5 beta=0");
  }
}

// ---------------------------------------------------------------------------------------------- D: contraction semantics
// Descriptor-level probe of an (invalid) operation: create op -> estimate -> plan; never executes.
// Each step reports its own status, or "skipped" when an earlier step failed.  verdict: ok = rejected at op creation
// with INVALID_VALUE; DIFFERS = rejected elsewhere or with another code; FAIL = accepted all the way to a plan.
static std::string stat(cutensorStatus_t s) {
  return s == CUTENSOR_STATUS_SUCCESS ? "SUCCESS" : std::string(cutensorGetErrorString(s));
}
static void probeCreate(cutensorHandle_t h, const std::string& id, char kind, const DTensor& A,
                        const std::vector<int32_t>& mA, const DTensor& B, const std::vector<int32_t>& mB,
                        const DTensor& D, const std::vector<int32_t>& mD, const std::string& note) {
  OpPlan P;
  std::string sDescS = "SUCCESS", sOpS, sEstS, sPlanS;
  cutensorStatus_t sDesc = mkDesc(h, &P.d[0], A.spec());
  if (sDesc == CUTENSOR_STATUS_SUCCESS && kind != 'R') sDesc = mkDesc(h, &P.d[1], B.spec());
  if (sDesc == CUTENSOR_STATUS_SUCCESS) sDesc = mkDesc(h, &P.d[3], D.spec());
  if (sDesc != CUTENSOR_STATUS_SUCCESS) {
    sDescS = stat(sDesc);
    sOpS = sEstS = sPlanS = "skipped";
  } else {
    cutensorStatus_t sC = (kind == 'P') ? CUTENSOR_STATUS_SUCCESS : mkDesc(h, &P.d[2], D.spec());
    cutensorStatus_t sOp = sC;
    if (sC == CUTENSOR_STATUS_SUCCESS) {
      if (kind == 'C')
        sOp = cutensorCreateContraction(h, &P.op, P.d[0], arrOrNull(mA), ID, P.d[1], arrOrNull(mB), ID, P.d[2],
                                        arrOrNull(mD), ID, P.d[3], arrOrNull(mD), F64);
      else if (kind == 'R')
        sOp = cutensorCreateReduction(h, &P.op, P.d[0], arrOrNull(mA), ID, P.d[2], arrOrNull(mD), ID, P.d[3],
                                      arrOrNull(mD), CUTENSOR_OP_ADD, F64);
      else
        sOp = cutensorCreatePermutation(h, &P.op, P.d[0], arrOrNull(mA), ID, P.d[1], arrOrNull(mB), F64);
    }
    sOpS = stat(sOp);
    if (sOp != CUTENSOR_STATUS_SUCCESS) {
      sEstS = sPlanS = "skipped";
    } else {
      cutensorStatus_t sEst = cutensorCreatePlanPreference(h, &P.pref, CUTENSOR_ALGO_DEFAULT, CUTENSOR_JIT_MODE_NONE);
      if (sEst == CUTENSOR_STATUS_SUCCESS)
        sEst = cutensorEstimateWorkspaceSize(h, P.op, P.pref, CUTENSOR_WORKSPACE_DEFAULT, &P.wsEstimate);
      sEstS = stat(sEst);
      if (sEst != CUTENSOR_STATUS_SUCCESS) {
        sPlanS = "skipped";
      } else {
        sPlanS = stat(cutensorCreatePlan(h, &P.plan, P.op, P.pref, 0));
      }
    }
  }
  std::string det = "create=" + sDescS + "/" + sOpS + " estimate=" + sEstS + " plan=" + sPlanS;
  bool acceptedToPlan = (sDescS == "SUCCESS" && sOpS == "SUCCESS" && sEstS == "SUCCESS" && sPlanS == "SUCCESS");
  std::string verdict = (sOpS == "CUTENSOR_STATUS_INVALID_VALUE" || sDescS == "CUTENSOR_STATUS_INVALID_VALUE")
                            ? "ok"
                            : (acceptedToPlan ? "FAIL" : "DIFFERS");
  emit(id, verdict, det, note, /*invalid=*/true);
}

static void groupD(cutensorHandle_t h) {
  const int64_t m = 7, n = 13, k = 5, p = 11, r = 3;
  const std::vector<int32_t> mI = {'i'}, mK = {'k'};
  const std::vector<int32_t> mIJ = {'i', 'j'}, mJK = {'j', 'k'}, mIK = {'i', 'k'}, mKI = {'k', 'i'};
  const std::vector<int32_t> mKN = {'k', 'n'}, mIN = {'i', 'n'}, mIKJ = {'i', 'k', 'j'};
  const std::vector<int64_t> eIJ = {m, n}, eJK = {n, k}, eIK = {m, k};
  const cdouble BETA_ACC(1.0, 0.0), BETA_MIX(0.3, 0.0);

  {  // D1: beta = 0, C is a NaN-filled buffer separate from D; D also pre-filled with NaN
    DTensor A, B, C, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n, 0, false);
    fill(B, eJK, {k, 1}, n * k, 0, false);
    fill(C, eIK, {k, 1}, m * k, 0, false, &NANZ);
    fill(D, eIK, {k, 1}, m * k, 0, false, &NANZ);
    HView cv = C.view(mIK), dv = D.view(mIK);
    auto ref = refContract(ALPHA, A.view(mIJ), false, B.view(mJK), false, ZERO, &cv, dv);
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIJ, ID, B, mJK, ID, C, mIK, D, mIK, F64, ALPHA, ZERO);
    report("D1", S, P, D, mIK, &ref,
           "ij,jk->ik beta=0; C = separate NaN-filled buffer, D pre-filled NaN: is C read? (alpha=1.5)");
  }
  {  // D1c: beta = 0 with C = D (same NaN-filled buffer)
    DTensor A, B, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n, 0, false);
    fill(B, eJK, {k, 1}, n * k, 0, false);
    fill(D, eIK, {k, 1}, m * k, 0, false, &NANZ);
    auto ref = refContract(ALPHA, A.view(mIJ), false, B.view(mJK), false, ZERO, nullptr, D.view(mIK));
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIJ, ID, B, mJK, ID, D, mIK, D, mIK, F64, ALPHA, ZERO);
    report("D1c", S, P, D, mIK, &ref, "beta=0 with C = D (same NaN-filled buffer): is D-as-C read? (extra)");
  }
  {  // D2: in-place accumulate, D = C, beta = 1
    DTensor A, B, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n, 0, false);
    fill(B, eJK, {k, 1}, n * k, 0, false);
    fill(D, eIK, {k, 1}, m * k, 0, false);
    HView dv = D.view(mIK);
    auto ref = refContract(ALPHA, A.view(mIJ), false, B.view(mJK), false, BETA_ACC, &dv, dv);
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIJ, ID, B, mJK, ID, D, mIK, D, mIK, F64, ALPHA, BETA_ACC);
    report("D2", S, P, D, mIK, &ref, "in-place accumulate D = C (same buffer), beta=1: D += 1.5*A@B");
  }
  {  // D3: ij,jk->k (mode i only in A)
    DTensor A, B, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n, 0, false);
    fill(B, eJK, {k, 1}, n * k, 0, false);
    fill(D, {k}, {1}, k, 0, false);
    auto ref = refContract(ALPHA, A.view(mIJ), false, B.view(mJK), false, ZERO, nullptr, D.view(mK));
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIJ, ID, B, mJK, ID, D, mK, D, mK, F64, ALPHA, ZERO);
    report("D3", S, P, D, mK, &ref, "ij,jk->k: mode i appears only in A (contracted); D (5); alpha=1.5");
  }
  {  // D4a: Hadamard ij,ij->ij
    DTensor A, B, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n, 0, false);
    fill(B, eIJ, {n, 1}, m * n, 0, false);
    fill(D, eIJ, {n, 1}, m * n, 0, false);
    auto ref = refContract(ALPHA, A.view(mIJ), false, B.view(mIJ), false, ZERO, nullptr, D.view(mIJ));
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIJ, ID, B, mIJ, ID, D, mIJ, D, mIJ, F64, ALPHA, ZERO);
    report("D4a", S, P, D, mIJ, &ref, "ij,ij->ij Hadamard (zero contracted modes); alpha=1.5");
  }
  {  // D4b: outer with a free mode ij,k->ikj
    DTensor A, B, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n, 0, false);
    fill(B, {r}, {1}, r, 0, false);
    fill(D, {m, r, n}, {r * n, n, 1}, m * r * n, 0, false);
    auto ref = refContract(ALPHA, A.view(mIJ), false, B.view(mK), false, ZERO, nullptr, D.view(mIKJ));
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIJ, ID, B, mK, ID, D, mIKJ, D, mIKJ, F64, ALPHA, ZERO);
    report("D4b", S, P, D, mIKJ, &ref, "ij,k->ikj outer with a free mode (zero contracted modes); D (7,3,13); alpha=1.5");
  }
  {  // D5a: A allocated (1, k) described with modes [k]; output i n of extent (1, 11)
    DTensor A, B, D;
    fill(A, {k}, {1}, k, 0, false);
    fill(B, {k, p}, {p, 1}, k * p, 0, false);
    fill(D, {1, p}, {p, 1}, p, 0, false);
    auto ref = refContract(ALPHA, A.view(mK), false, B.view(mKN), false, ZERO, nullptr, D.view(mIN));
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mK, ID, B, mKN, ID, D, mIN, D, mIN, F64, ALPHA, ZERO);
    report("D5a", S, P, D, mIN, &ref,
           "ik,kn->in with A allocated (1,5) described with modes [k]; D modes [i,n] extent (1,11): mode i is in NO input (alpha=1.5)");
  }
  {  // D5a1: same, but the extent-1 mode is kept explicitly in A: modes [i, k] extents (1, 5), natural strides (5, 1)
    DTensor A, B, D;
    fill(A, {1, k}, {k, 1}, k, 0, false);
    fill(B, {k, p}, {p, 1}, k * p, 0, false);
    fill(D, {1, p}, {p, 1}, p, 0, false);
    auto ref = refContract(ALPHA, A.view(mIK), false, B.view(mKN), false, ZERO, nullptr, D.view(mIN));
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIK, ID, B, mKN, ID, D, mIN, D, mIN, F64, ALPHA, ZERO);
    report("D5a1", S, P, D, mIN, &ref,
           "(extra) ik,kn->in with A described with the extent-1 mode explicitly: modes [i,k] extents (1,5) strides (5,1)");
  }
  {  // D5a2: explicit extent-1 mode with strides (1, 1)
    DTensor A, B, D;
    fill(A, {1, k}, {1, 1}, k, 0, false);
    fill(B, {k, p}, {p, 1}, k * p, 0, false);
    fill(D, {1, p}, {p, 1}, p, 0, false);
    auto ref = refContract(ALPHA, A.view(mIK), false, B.view(mKN), false, ZERO, nullptr, D.view(mIN));
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIK, ID, B, mKN, ID, D, mIN, D, mIN, F64, ALPHA, ZERO);
    report("D5a2", S, P, D, mIN, &ref, "(extra) as D5a1 but A strides (1,1) for the extent-1 mode");
  }
  {  // D5a3: explicit extent-1 mode with an arbitrary stride (3, 1) inside a larger buffer
    DTensor A, B, D;
    fill(A, {1, k}, {3, 1}, k + 2, 0, false);
    fill(B, {k, p}, {p, 1}, k * p, 0, false);
    fill(D, {1, p}, {p, 1}, p, 0, false);
    auto ref = refContract(ALPHA, A.view(mIK), false, B.view(mKN), false, ZERO, nullptr, D.view(mIN));
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIK, ID, B, mKN, ID, D, mIN, D, mIN, F64, ALPHA, ZERO);
    report("D5a3", S, P, D, mIN, &ref, "(extra) as D5a1 but A strides (3,1) for the extent-1 mode");
  }
  {  // D5b: A allocated (m, 1) described with modes [i]; output m n  (the real broadcast)
    DTensor A, B, D;
    fill(A, {m}, {1}, m, 0, false);
    fill(B, {k, p}, {p, 1}, k * p, 0, false);
    fill(D, {m, p}, {p, 1}, m * p, 0, false);
    auto ref = refContract(ALPHA, A.view(mI), false, B.view(mKN), false, ZERO, nullptr, D.view(mIN));
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mI, ID, B, mKN, ID, D, mIN, D, mIN, F64, ALPHA, ZERO);
    report("D5b", S, P, D, mIN, &ref,
           "mk,kn->mn with A allocated (7,1) described with modes [i]; D (7,11): real broadcast; alpha=1.5");
  }
  {  // D6: ij,jk->ki
    DTensor A, B, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n, 0, false);
    fill(B, eJK, {k, 1}, n * k, 0, false);
    fill(D, {k, m}, {m, 1}, k * m, 0, false);
    HView dv = D.view(mKI);
    auto ref = refContract(ALPHA, A.view(mIJ), false, B.view(mJK), false, BETA_MIX, &dv, dv);
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIJ, ID, B, mJK, ID, D, mKI, D, mKI, F64, ALPHA, BETA_MIX);
    report("D6", S, P, D, mKI, &ref, "ij,jk->ki: D contiguous as (5,7), modeD=[k,i]; alpha=1.5 beta=0.3 (C=D)");
  }
  {  // D7: extent mismatches -- descriptor-level probes, never executed
    DTensor A, B, C, D;
    auto mk = [&](DTensor& t, std::vector<int64_t> ext, std::vector<int64_t> stride, size_t backing) {
      std::vector<cdouble> zeros(backing, cdouble(0, 0));  // no need for random data: never executed
      t.ext = std::move(ext);
      t.stride = std::move(stride);
      t.offset = 0;
      t.cplx = false;
      t.host = zeros;
      upload(t.buf, t.host, false);
    };
    // D7: contracted mode k has extent 3 in A and 4 in B
    mk(A, {m, 3}, {3, 1}, m * 3);
    mk(B, {4, n}, {n, 1}, 4 * n);
    mk(D, {m, n}, {n, 1}, m * n);
    probeCreate(h, "D7", 'C', A, {'i', 'k'}, B, {'k', 'j'}, D, {'i', 'j'},
                "ij,jk->ik with extent(k)=3 in A and 4 in B (contracted mode); expect INVALID_VALUE at op creation");
    // D7c: batched mode j has extent 13 in A and 12 in B
    mk(A, {m, n}, {n, 1}, m * n);
    mk(B, {m, 12}, {12, 1}, m * 12);
    mk(D, {m, n}, {n, 1}, m * n);
    probeCreate(h, "D7c", 'C', A, {'i', 'j'}, B, {'i', 'j'}, D, {'i', 'j'},
                "(extra) ij,ij->ij with extent(j)=13 in A and 12 in B (batched mode); expect INVALID_VALUE");
    // D7d: batched mode i has extent 7 in A and 6 in D
    mk(A, {m, n}, {n, 1}, m * n);
    mk(B, {n, k}, {k, 1}, n * k);
    mk(D, {6, k}, {k, 1}, 6 * k);
    probeCreate(h, "D7d", 'C', A, {'i', 'j'}, B, {'j', 'k'}, D, {'i', 'k'},
                "(extra) ij,jk->ik with extent(i)=7 in A and 6 in D (batched mode vs output); expect INVALID_VALUE");
    // D7e: reduction with D extent 6 vs A extent 7
    mk(D, {6}, {1}, 6);
    probeCreate(h, "D7e", 'R', A, {'i', 'j'}, A, {}, D, {'i'},
                "(extra) reduction ij->i with extent(i)=7 in A and 6 in D; expect INVALID_VALUE");
    // D7f: permutation with D extents (13, 6) vs A (7, 13)
    mk(D, {n, 6}, {6, 1}, n * 6);
    probeCreate(h, "D7f", 'P', A, {'i', 'j'}, D, {'j', 'i'}, D, {'j', 'i'},
                "(extra) permutation ij->ji with extent(i)=7 in A and 6 in D; expect INVALID_VALUE");
    // D7g: the same mode label twice inside one tensor (diagonal written naively)
    mk(A, {n, n}, {n + 1, n + 1}, n * n);
    mk(B, {n, k}, {k, 1}, n * k);
    mk(D, {n, k}, {k, 1}, n * k);
    probeCreate(h, "D7g", 'C', A, {'i', 'i'}, B, {'i', 'k'}, D, {'i', 'k'},
                "(extra) A described with modes [i,i] (duplicate label, both strides 14): rejected? expect INVALID_VALUE");
  }
  {  // D7b: a valid contraction on the same handle afterwards
    DTensor A, B, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n, 0, false);
    fill(B, eJK, {k, 1}, n * k, 0, false);
    fill(D, eIK, {k, 1}, m * k, 0, false);
    auto ref = refContract(ALPHA, A.view(mIJ), false, B.view(mJK), false, ZERO, nullptr, D.view(mIK));
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIJ, ID, B, mJK, ID, D, mIK, D, mIK, F64, ALPHA, ZERO);
    report("D7b", S, P, D, mIK, &ref, "valid ij,jk->ik on the same handle right after the mismatch");
  }
  {  // D9 (extra): c64 contraction with opA = CONJ and complex alpha
    DTensor A, B, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n, 0, true);
    fill(B, eJK, {k, 1}, n * k, 0, true);
    fill(D, eIK, {k, 1}, m * k, 0, true);
    auto ref = refContract(CALPHA, A.view(mIJ), true, B.view(mJK), false, ZERO, nullptr, D.view(mIK));
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIJ, CUTENSOR_OP_CONJ, B, mJK, ID, D, mIK, D, mIK, F64, CALPHA, ZERO);
    report("D9", S, P, D, mIK, &ref, "(extra) c64 ij,jk->ik with opA=CONJ, complex alpha=(1.5,-0.5)");
  }
}

// Group `null`: C = nullptr with beta = 0 (own process: a device-side null dereference would poison the context)
static void groupNull(cutensorHandle_t h) {
  const int64_t m = 7, n = 13, k = 5;
  const std::vector<int32_t> mIJ = {'i', 'j'}, mJ = {'j'}, mJK = {'j', 'k'}, mIK = {'i', 'k'};
  const std::vector<int64_t> eIJ = {m, n}, eJK = {n, k}, eIK = {m, k};
  DTensor A, B, C, D, R;
  fill(A, eIJ, {2 * n, 1}, 2 * m * n, 0, false);
  fill(B, eJK, {k, 1}, n * k, 0, false);
  fill(C, eIK, {k, 1}, m * k, 0, false, &NANZ);
  fill(D, eIK, {k, 1}, m * k, 0, false, &NANZ);
  fill(R, {n}, {1}, n, 0, false, &NANZ);
  auto refC = refContract(ALPHA, A.view(mIJ), false, B.view(mJK), false, ZERO, nullptr, D.view(mIK));
  auto refR = refReduce(ONE, A.view(mIJ), false, R.view(mJ), ZERO, nullptr);
  {  // D1b: contraction with C = nullptr, beta = 0
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIJ, ID, B, mJK, ID, C, mIK, D, mIK, F64, ALPHA, ZERO, /*nullC=*/true);
    report("D1b", S, P, D, mIK, &refC, "ij,jk->ik beta=0 with C = nullptr (own process); alpha=1.5");
  }
  {  // R1null: reduction with C = nullptr, beta = 0
    Status S;
    OpPlan P;
    runReduce(h, S, P, A, mIJ, ID, R, mJ, CUTENSOR_OP_ADD, F64, ONE, ZERO, nullptr, /*nullC=*/true);
    report("R1null", S, P, R, mJ, &refR, "(extra) ij->j reduction beta=0 with C = nullptr (own process)");
  }
  {  // valid cases on the same process afterwards: is the context still healthy?
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIJ, ID, B, mJK, ID, D, mIK, D, mIK, F64, ALPHA, ZERO);
    report("D1b-after", S, P, D, mIK, &refC, "valid contraction after the rejected null-C calls (same process)");
  }
  {
    Status S;
    OpPlan P;
    runReduce(h, S, P, A, mIJ, ID, R, mJ, CUTENSOR_OP_ADD, F64, ONE, ZERO);
    report("R1null-after", S, P, R, mJ, &refR, "valid reduction after the rejected null-C call (same process)");
  }
}

// Group `D7x` (own process): execute the extent-mismatched contraction of D7 (k = 3 in A, 4 in B) through a
// plan created without the workspace estimate, to see what an unvalidated plan computes.
static void groupD7x(cutensorHandle_t h) {
  const int64_t m = 7, n = 13;
  DTensor A, B, D;
  fill(A, {m, 3}, {3, 1}, m * 3 + 1, 0, false);  // (7, 3) plus one padding element (index 21)
  fill(B, {4, n}, {n, 1}, 4 * n, 0, false);
  fill(D, {m, n}, {n, 1}, m * n, 0, false, &SENT);
  HView b = B.view({'k', 'j'}), d = D.view({'i', 'j'});
  HView a3{A.host.data(), 0, {'i', 'k'}, {m, 3}, {3, 1}};  // A with its own extent k = 3
  HView a4{A.host.data(), 0, {'i', 'k'}, {m, 4}, {3, 1}};  // A read with B's extent k = 4 (row-overlapping)
  auto ref3 = refContract(ONE, a3, false, b, false, ZERO, nullptr, d);
  auto ref4 = refContract(ONE, a4, false, b, false, ZERO, nullptr, d);
  Status S;
  OpPlan P;
  std::string note =
      "extent-mismatched contraction (k=3 in A, 4 in B) pushed as far as possible without validation (own process)";
  auto fail = [&](const std::string& det) {
    emit("D7x", "DIFFERS", det + " (not executable)", note, /*invalid=*/true);
  };
  auto body = [&]() -> int {  // 0 = ok, 1 = rejected (invalid input), 2 = CUDA trouble
    CUT(mkDesc(h, &P.d[0], A.spec()), "descA");
    CUT(mkDesc(h, &P.d[1], B.spec()), "descB");
    CUT(mkDesc(h, &P.d[2], D.spec()), "descC");
    CUT(mkDesc(h, &P.d[3], D.spec()), "descD");
    cutensorStatus_t sCreate = cutensorCreateContraction(h, &P.op, P.d[0], a3.modes.data(), ID, P.d[1],
                                                         b.modes.data(), ID, P.d[2], d.modes.data(), ID, P.d[3],
                                                         d.modes.data(), F64);
    if (sCreate != CUTENSOR_STATUS_SUCCESS) {
      fail("create=" + stat(sCreate) + " plan=skipped");
      return 1;
    }
    cutensorStatus_t sPref = cutensorCreatePlanPreference(h, &P.pref, CUTENSOR_ALGO_DEFAULT, CUTENSOR_JIT_MODE_NONE);
    cutensorStatus_t sPlan = CUTENSOR_STATUS_SUCCESS;
    if (sPref == CUTENSOR_STATUS_SUCCESS) sPlan = cutensorCreatePlan(h, &P.plan, P.op, P.pref, 0);
    if (sPref != CUTENSOR_STATUS_SUCCESS || sPlan != CUTENSOR_STATUS_SUCCESS) {
      fail("create=SUCCESS plan=" + (sPref != CUTENSOR_STATUS_SUCCESS ? stat(sPref) : stat(sPlan)));
      return 1;
    }
    double al = 1.0, be = 0.0;
    CUT(cutensorContract(h, P.plan, &al, A.ptr(), B.ptr(), &be, D.ptr(), D.ptr(), g_ws, g_wsBytes, g_stream),
        "cutensorContract");
    CU(cudaStreamSynchronize(g_stream), "cudaStreamSynchronize");
    CU(cudaGetLastError(), "cudaGetLastError");
    return 0;
  };
  int rc = body();
  if (rc == 2) {
    emit("D7x", "ERR", S.str(), note, /*invalid=*/true);
  } else if (rc == 0) {
    auto got = gather(download(D.buf, D.host.size(), false), d);
    double e3 = maxAbsDiff(got, ref3), e4 = maxAbsDiff(got, ref4);
    std::string verdict = (e3 <= 1e-12) ? "ok" : "FAIL";
    emit("D7x", verdict, "create=SUCCESS plan=SUCCESS maxabs_vs_k3=" + f3(e3) + " maxabs_vs_k4=" + f3(e4),
         note + "; executed: ok = matches the k=3 (A's extent) reference, else see whether k=4 (B's extent) matches",
         /*invalid=*/true);
  }
  {  // a valid contraction on the same handle afterwards: is the handle still usable?
    DTensor B3, D2;
    fill(B3, {3, n}, {n, 1}, 3 * n, 0, false);
    fill(D2, {m, n}, {n, 1}, m * n, 0, false);
    HView b3 = B3.view({'k', 'j'}), d2 = D2.view({'i', 'j'});
    auto ref = refContract(ALPHA, a3, false, b3, false, ZERO, nullptr, d2);
    Status S2;
    OpPlan P2;
    runContract(h, S2, P2, A, a3.modes, ID, B3, b3.modes, ID, D2, d2.modes, D2, d2.modes, F64, ALPHA, ZERO);
    report("D7x-after", S2, P2, D2, d2.modes, &ref, "valid ij,jk->ij on the same handle after the rejected plan");
  }
  {  // D7g-exec: what does a plan with a duplicate label (A modes [i,i]) compute?  Own process, strides kept
     // in bounds (7,7): candidates are A[14 i] (true diagonal), A[7 i] (one stride ignored), A[i] (both ignored).
    const int64_t nn = 13;
    DTensor A2, D3;
    fill(A2, {nn, nn}, {7, 7}, nn * nn, 0, false);
    fill(D3, {nn}, {1}, nn, 0, false, &SENT);
    const std::vector<int32_t> ii = {'i', 'i'}, i1 = {'i'};
    Status S3;
    OpPlan P3;
    auto body3 = [&]() -> bool {
      CUT(mkDesc(h, &P3.d[0], A2.spec()), "descA");
      CUT(mkDesc(h, &P3.d[1], D3.spec()), "descB");
      CUT(cutensorCreatePermutation(h, &P3.op, P3.d[0], ii.data(), ID, P3.d[1], i1.data(), F64),
          "cutensorCreatePermutation");
      if (!makePlan(h, S3, P3)) return false;
      double al = 1.0;
      CUT(cutensorPermute(h, P3.plan, &al, A2.ptr(), D3.ptr(), g_stream), "cutensorPermute");
      CU(cudaStreamSynchronize(g_stream), "cudaStreamSynchronize");
      CU(cudaGetLastError(), "cudaGetLastError");
      return true;
    };
    if (!body3()) {
      emit("D7g-exec", "DIFFERS", S3.str(), "permutation with A modes [i,i] (duplicate label), strides (7,7), own process",
           /*invalid=*/true);
      return;
    }
    auto got = download(D3.buf, nn, false);
    double eDiag = 0, eS7 = 0, eId = 0;
    for (int64_t i = 0; i < nn; ++i) {
      eDiag = std::max(eDiag, std::abs(got[i] - A2.host[14 * i]));
      eS7 = std::max(eS7, std::abs(got[i] - A2.host[7 * i]));
      eId = std::max(eId, std::abs(got[i] - A2.host[i]));
    }
    std::string what = (eDiag <= 1e-12) ? "A[14 i] (the true diagonal)" : (eS7 <= 1e-12) ? "A[7 i] (one of the two strides)"
                                       : (eId <= 1e-12) ? "A[i] (both strides ignored)"                                           : "none of the candidates";
    emit("D7g-exec", "info", "maxabs_vs_A[14i]=" + f3(eDiag) + " maxabs_vs_A[7i]=" + f3(eS7) + " maxabs_vs_A[i]=" + f3(eId),
         "executed permutation A modes [i,i] strides (7,7) -> D [i]: result equals " + what + " (own process)");
  }
}

// ---------------------------------------------------------------------------------------------- X: extras
static void groupX(cutensorHandle_t h) {
  const int64_t m = 7, n = 13, k = 5;
  const std::vector<int32_t> mJ = {'j'}, mIJ = {'i', 'j'}, mJI = {'j', 'i'}, mJK = {'j', 'k'}, mIK = {'i', 'k'};
  const std::vector<int64_t> eIJ = {m, n}, eJK = {n, k}, eIK = {m, k};

  {  // X1a: reduce ij->j with A's base pointer 8-byte aligned only (offset 1 element)
    DTensor A, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n + 1, 1, false);
    fill(D, {n}, {1}, n, 0, false);
    auto ref = refReduce(ONE, A.view(mIJ), false, D.view(mJ), ZERO, nullptr);
    Status S;
    OpPlan P;
    runReduce(h, S, P, A, mIJ, ID, D, mJ, CUTENSOR_OP_ADD, F64, ONE, ZERO);
    report("X1a", S, P, D, mJ, &ref, "(extra) ij->j with alignmentRequirement=8 (A base offset by 1 element)");
  }
  {  // X1b: permute ij->ji with A and D base pointers 8-byte aligned only
    DTensor A, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n + 1, 1, false);
    fill(D, {n, m}, {m, 1}, n * m + 1, 1, false);
    auto ref = refPermute(ONE, A.view(mIJ), false, D.view(mJI));
    Status S;
    OpPlan P;
    runPermute(h, S, P, A, mIJ, ID, D, mJI, F64, ONE);
    report("X1b", S, P, D, mJI, &ref, "(extra) ij->ji with alignmentRequirement=8 for both A and D");
  }
  {  // X1c: contraction with A, B, D 8-byte aligned only
    DTensor A, B, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n + 1, 1, false);
    fill(B, eJK, {k, 1}, n * k + 1, 1, false);
    fill(D, eIK, {k, 1}, m * k + 1, 1, false);
    auto ref = refContract(ALPHA, A.view(mIJ), false, B.view(mJK), false, ZERO, nullptr, D.view(mIK));
    Status S;
    OpPlan P;
    runContract(h, S, P, A, mIJ, ID, B, mJK, ID, D, mIK, D, mIK, F64, ALPHA, ZERO);
    report("X1c", S, P, D, mIK, &ref, "(extra) ij,jk->ik with alignmentRequirement=8 for A, B and D; alpha=1.5");
  }
  {  // X2: reduction accumulating in place (beta=1, C=D)
    DTensor A, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n, 0, false);
    fill(D, {n}, {1}, n, 0, false);
    HView dv = D.view(mJ);
    auto ref = refReduce(ONE, A.view(mIJ), false, dv, ONE, &dv);
    Status S;
    OpPlan P;
    runReduce(h, S, P, A, mIJ, ID, D, mJ, CUTENSOR_OP_ADD, F64, ONE, ONE);
    report("X2", S, P, D, mJ, &ref, "(extra) reduction ij->j with beta=1, C=D in place: D += sum_i A");
  }
  {  // X3: reduction with non-trivial alpha and beta and a separate C buffer
    DTensor A, C, D;
    fill(A, eIJ, {2 * n, 1}, 2 * m * n, 0, false);
    fill(C, {n}, {1}, n, 0, false);
    fill(D, {n}, {1}, n, 0, false);
    HView cv = C.view(mJ);
    auto ref = refReduce(cdouble(2.0, 0), A.view(mIJ), false, D.view(mJ), cdouble(0.5, 0), &cv);
    Status S;
    OpPlan P;
    runReduce(h, S, P, A, mIJ, ID, D, mJ, CUTENSOR_OP_ADD, F64, cdouble(2.0, 0), cdouble(0.5, 0), &C);
    report("X3", S, P, D, mJ, &ref, "(extra) reduction D = 2*sum_i A + 0.5*C with C a separate buffer");
  }
}

// ---------------------------------------------------------------------------------------------- main
static void printTable() {
  printf("\n### markdown table\n\n");
  printf("| check | verdict | max abs error / status | note |\n|---|---|---|---|\n");
  auto esc = [](std::string s) {
    for (auto& c : s)
      if (c == '|') c = '/';
    return s;
  };
  for (auto& r : g_rows) printf("| %s | %s | %s | %s |\n", r.id.c_str(), r.verdict.c_str(), esc(r.detail).c_str(), esc(r.note).c_str());
}

int main(int argc, char** argv) {
  std::vector<std::string> groups;
  for (int i = 1; i < argc; ++i) groups.push_back(argv[i]);
  if (groups.empty()) groups = {"A", "A8", "B", "C", "D", "X"};
  auto has = [&](const std::string& g) { return std::find(groups.begin(), groups.end(), g) != groups.end(); };

  cutensorHandle_t h = nullptr;
  cutensorStatus_t st = cutensorCreate(&h);
  if (st != CUTENSOR_STATUS_SUCCESS) {
    fprintf(stderr, "cutensorCreate failed: %s\n", cutensorGetErrorString(st));
    return 1;
  }
  size_t ver = cutensorGetVersion();
  int rt = 0;
  cudaRuntimeGetVersion(&rt);
  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, 0);
  printf("cuTENSOR runtime version %zu (decoded %zu.%zu.%zu); compiled against cudart %zu; cudart now %d\n", ver,
         ver / 10000, (ver / 100) % 100, ver % 100, cutensorGetCudartVersion(), rt);
  printf("GPU: %s, sm_%d%d, %d SMs\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
  cudaMalloc(&g_ws, g_wsBytes);
  g_maxAlloc = std::max(g_maxAlloc, (size_t)g_wsBytes);
  g_sumAlloc += g_wsBytes;
  cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking);
  printf("workspace: %llu B; all extents <= 64 except A8 (1e6)\n", (unsigned long long)g_wsBytes);

  if (has("A")) groupA(h);
  if (has("A8")) groupA8(h);
  if (has("B")) {
    groupB(h);
    groupB6x(h);
  }
  if (has("B6dbg")) groupB6dbg(h);
  if (has("C")) groupC(h);
  if (has("D")) groupD(h);
  if (has("X")) groupX(h);
  if (has("null")) groupNull(h);
  if (has("D7x")) groupD7x(h);

  // E: after every ERR and every intentionally-invalid probe, the next *valid* case must still pass on the same handle
  printf("\n### E robustness\n");
  std::string pending;
  bool allOk = true;
  for (auto& r : g_rows) {
    if (r.verdict == "ERR" || r.invalid) {
      if (!pending.empty()) printf("after %s: next case %s -> %s (itself an error/invalid probe)\n", pending.c_str(), r.id.c_str(), r.verdict.c_str());
      pending = r.verdict + " at " + r.id;
      continue;
    }
    if (r.verdict == "info") continue;
    if (!pending.empty()) {
      bool good = (r.verdict == "ok");
      printf("after %s: next valid case %s -> %s%s\n", pending.c_str(), r.id.c_str(), r.verdict.c_str(),
             good ? "" : "   *** NOT RECOVERED ***");
      allOk = allOk && good;
      pending.clear();
    }
  }
  if (!pending.empty()) printf("after %s: no later valid case\n", pending.c_str());
  printf("E result: %s\n", allOk ? "every valid case that followed an error or an invalid probe passed on the same handle"
                                 : "at least one valid case failed after an error");
  size_t nOk = 0, nFail = 0, nErr = 0, nInfo = 0, nDiff = 0;
  for (auto& r : g_rows) {
    if (r.verdict == "ok") ++nOk;
    else if (r.verdict == "FAIL") ++nFail;
    else if (r.verdict == "ERR") ++nErr;
    else if (r.verdict == "DIFFERS") ++nDiff;
    else ++nInfo;
  }
  printf("summary: %zu ok, %zu FAIL, %zu ERR, %zu DIFFERS, %zu info\n", nOk, nFail, nErr, nDiff, nInfo);
  printf("allocations: max single %zu B, total %zu B (incl. %llu B workspace)\n", g_maxAlloc, g_sumAlloc,
         (unsigned long long)g_wsBytes);
  printTable();
  if (g_ws) cudaFree(g_ws);
  cutensorDestroy(h);
  return 0;
}
