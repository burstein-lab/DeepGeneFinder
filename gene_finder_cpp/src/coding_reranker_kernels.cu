// Coding-potential GBM re-ranker: the device kernels (see coding_reranker.cu
// for the method and coding_reranker_internal.cuh for the declarations).

#include "coding_reranker_internal.cuh"

namespace dgf {
namespace rerank {

namespace {

// A,C,G,T -> 0..3 (upper+lower); everything else -> -1. Matches
// coding_potential._B2I_NP exactly. Computed inline rather than read from a
// __constant__ table: a constant table exists once per device and would need
// initialising on every GPU a pipeline runs on (--devices).
__device__ __forceinline__ int b2i(uint8_t c) {
  switch (c | 0x20) { // fold ASCII upper case onto lower case
  case 'a':
    return 0;
  case 'c':
    return 1;
  case 'g':
    return 2;
  case 't':
    return 3;
  default:
    return -1;
  }
}

} // namespace

// One launch handles many contigs at once: gridDim.y = contig index; per-contig
// data lives in a concatenated buffer addressed by boff[c] (byte offset) +
// nlen[c] (contig length). Per-contig histograms are separate VOCAB-wide
// slices (bg/cod/lr indexed by c*VOCAB).

// Forward + reverse-complement hexamer tracks for every contig, written into
// its own [boff,boff+nlen) slice: the 12-bit hexamer id at each start p, -1 if
// any base in [p, p+6) is non-ACGT. The rc track is built from the forward
// bytes (the rc base at p is complement(fwd[n-1-p]), a 2-bit code's
// complement is 3 - code).
__global__ void track_seg(const uint8_t *__restrict__ bytes,
                          const long *__restrict__ boff,
                          const int *__restrict__ nlen,
                          int32_t *__restrict__ Hf, int32_t *__restrict__ Hr) {
  const int c = blockIdx.y;
  const long base = boff[c], n = nlen[c], m = n - 5;
  for (long p = blockIdx.x * (long)blockDim.x + threadIdx.x; p < m;
       p += (long)gridDim.x * blockDim.x) {
    long idxf = 0, idxr = 0;
    bool okf = true, okr = true;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      int cf = b2i(bytes[base + p + j]);
      if (cf < 0)
        okf = false;
      idxf = (idxf << 2) | (cf < 0 ? 0 : (long)cf);
      int cr = b2i(bytes[base + (n - 1 - p - j)]);
      if (cr < 0)
        okr = false;
      idxr = (idxr << 2) | (cr < 0 ? 0 : (long)(3 - cr));
    }
    Hf[base + p] = okf ? (int)idxf : -1;
    Hr[base + p] = okr ? (int)idxr : -1;
  }
}

// Background histogram per contig (block belongs to contig blockIdx.y; merges
// into bg[c*VOCAB]). Per-block shared-memory sub-histogram (4096 bins = 16 KB)
// merged once to global: a few thousand global atomics instead of millions.
__global__ void bg_hist_seg(const int32_t *__restrict__ H,
                            const long *__restrict__ boff,
                            const int *__restrict__ nlen,
                            unsigned int *__restrict__ bg) {
  const int c = blockIdx.y;
  const long base = boff[c], m = (long)nlen[c] - 5;
  __shared__ unsigned int sh[VOCAB];
  for (int i = threadIdx.x; i < VOCAB; i += blockDim.x)
    sh[i] = 0;
  __syncthreads();
  for (long p = blockIdx.x * (long)blockDim.x + threadIdx.x; p < m;
       p += (long)gridDim.x * blockDim.x) {
    int h = H[base + p];
    if (h >= 0)
      atomicAdd(&sh[h], 1u);
  }
  __syncthreads();
  unsigned int *bgc = bg + (long)c * VOCAB;
  for (int i = threadIdx.x; i < VOCAB; i += blockDim.x)
    if (sh[i])
      atomicAdd(&bgc[i], sh[i]);
}

// Per-survivor re-score across all contigs (survivor i belongs to contig
// sc[i]): one thread computes the coding feature (the in-frame hexamer
// log-ratios summed over the ORF's coding interval [start, stop-3) -- the
// closed form of the Python "mean of per-frame prefix differences"), the
// codon-GC / log-length features, assembles [cl1, coding, gc1, gc2, gc3,
// loglen], descends the GBM forest and writes sigmoid(margin). Bit-exact with
// the Python reference (double margin accumulation; integer GC counts; double
// threshold routing). `bytes` are the FORWARD contig bytes (GC is
// complement-invariant, so the forward array serves both strands, matching
// dgf::codon_gc_features).
__global__ void
rescore_seg(const int32_t *__restrict__ start, const int32_t *__restrict__ stop,
            const int8_t *__restrict__ strand, const int *__restrict__ sc,
            long Ntot, const long *__restrict__ boff,
            const int *__restrict__ nlen, const int32_t *__restrict__ Hf,
            const int32_t *__restrict__ Hr, const float *__restrict__ lr,
            const float *__restrict__ cl1, const uint8_t *__restrict__ bytes,
            const GbmNode *__restrict__ nodes, const int32_t *__restrict__ root,
            int n_trees, double baseline, float *__restrict__ out_prob) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (i >= Ntot)
    return;
  const int c = sc[i];
  const long cbase = boff[c], n = nlen[c], m = n - 5;
  const float *logratio = lr + (long)c * VOCAB;
  const int s = start[i], e = stop[i];
  const int8_t st = strand[i];

  long lo, hi;
  const int32_t *H;
  if (st == 1) {
    lo = s;
    hi = e - 3;
    H = Hf + cbase;
  } else {
    lo = n - e;
    hi = n - s - 3;
    H = Hr + cbase;
  }
  float coding = 0.0f;
  if (lo >= 0 && hi > lo) {
    long last = hi - 6;
    if (last >= lo) {
      double sum = 0.0;
      long cc = 0;
      for (long p = lo; p <= last; p += 3)
        if (p >= 0 && p < m) {
          int h = H[p];
          if (h >= 0) {
            sum += (double)logratio[h];
            ++cc;
          }
        }
      coding = cc > 0 ? (float)(sum / (double)cc) : 0.0f;
    }
  }
  float x[6];
  x[0] = cl1[i];
  x[1] = coding;
  const int len = e - s;
  x[5] = (float)log((double)(len > 1 ? len : 1));
  const int lo2 = s < 0 ? 0 : s, hi2 = e > (int)n ? (int)n : e;
  const uint8_t *cb = bytes + cbase;
  int gc[3] = {0, 0, 0}, cnt[3] = {0, 0, 0};
  if (st >= 0) {
    for (int k = lo2; k < hi2; ++k) {
      int j = ((k - s) % 3 + 3) % 3;
      cnt[j]++;
      char ch = cb[k];
      if (ch == 'C' || ch == 'c' || ch == 'G' || ch == 'g')
        gc[j]++;
    }
  } else {
    for (int k = lo2; k < hi2; ++k) {
      int j = ((e - 1 - k) % 3 + 3) % 3;
      cnt[j]++;
      char ch = cb[k];
      if (ch == 'C' || ch == 'c' || ch == 'G' || ch == 'g')
        gc[j]++;
    }
  }
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    int d = cnt[j] > 1 ? cnt[j] : 1;
    x[2 + j] = (float)gc[j] / (float)d;
  }
  double r = baseline;
  for (int t = 0; t < n_trees; ++t) {
    const GbmNode *nd = &nodes[root[t]];
    while (nd->feat >= 0)
      nd = &nodes[x[nd->feat] <= nd->thr ? nd->left : nd->right];
    r += nd->value;
  }
  out_prob[i] = (float)(1.0 / (1.0 + exp(-r)));
}

// Coding histogram across all contigs' long-ORF in-frame positions. `orf_c`
// maps each ORF to its contig; `lo` is the ORF's LOCAL track offset; `pos_off`
// is the global exclusive prefix of per-ORF hexamer counts. ORF-major with a
// per-block shared-memory sub-histogram: block b takes ORFs [b*per, (b+1)*per)
// and its threads stride over each ORF's in-frame positions. Positions of the
// contig of the block's first ORF count in shared memory, any other contig's
// (a block straddling a contig boundary) go straight to global. Integer
// counts -> the histograms are exact.
__global__ void coding_hist_seg_sm(const long *__restrict__ lo,
                                   const long *__restrict__ pos_off,
                                   const int *__restrict__ orf_c, long nORF,
                                   const int32_t *__restrict__ H,
                                   const long *__restrict__ boff,
                                   const int *__restrict__ nlen,
                                   unsigned int *__restrict__ cod, long per) {
  __shared__ unsigned int sh[VOCAB];
  for (int i = threadIdx.x; i < VOCAB; i += blockDim.x)
    sh[i] = 0;
  const long a0 = blockIdx.x * per;
  const long a1 = min(nORF, a0 + per);
  const int c0 = a0 < nORF ? orf_c[a0] : -1;
  __syncthreads();
  for (long a = a0; a < a1; ++a) {
    const int c = orf_c[a];
    const long npos = pos_off[a + 1] - pos_off[a];
    const long m = (long)nlen[c] - 5, la = lo[a];
    const int32_t *Hc = H + boff[c];
    for (long k = threadIdx.x; k < npos; k += blockDim.x) {
      const long loc = la + 3 * k;
      if (loc >= 0 && loc < m) {
        const int h = Hc[loc];
        if (h >= 0) {
          if (c == c0)
            atomicAdd(&sh[h], 1u);
          else
            atomicAdd(&cod[(long)c * VOCAB + h], 1u);
        }
      }
    }
  }
  __syncthreads();
  if (c0 >= 0) {
    unsigned int *cc = cod + (long)c0 * VOCAB;
    for (int i = threadIdx.x; i < VOCAB; i += blockDim.x)
      if (sh[i])
        atomicAdd(&cc[i], sh[i]);
  }
}

// Optional device log-ratio (one block per contig): same add-one-smoothed
// formula as the host path, but device log() may differ from std::log by ~1
// ulp. Off by default (config.reranker_device_logratio).
__global__ void logratio_seg(const unsigned int *__restrict__ bg,
                             const unsigned int *__restrict__ cod,
                             float *__restrict__ lr) {
  const int c = blockIdx.x;
  const unsigned int *bgc = bg + (long)c * VOCAB;
  const unsigned int *codc = cod + (long)c * VOCAB;
  float *lrc = lr + (long)c * VOCAB;
  __shared__ double red_c[BS], red_b[BS];
  double pc = 0, pb = 0;
  for (int i = threadIdx.x; i < VOCAB; i += blockDim.x) {
    pc += codc[i];
    pb += bgc[i];
  }
  red_c[threadIdx.x] = pc;
  red_b[threadIdx.x] = pb;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      red_c[threadIdx.x] += red_c[threadIdx.x + off];
      red_b[threadIdx.x] += red_b[threadIdx.x + off];
    }
    __syncthreads();
  }
  const double sum_cod = red_c[0], sum_bg = red_b[0];
  for (int i = threadIdx.x; i < VOCAB; i += blockDim.x) {
    if (sum_cod >= 1000.0) {
      double fc = (codc[i] + 1.0) / (sum_cod + VOCAB);
      double fb = (bgc[i] + 1.0) / (sum_bg + VOCAB);
      lrc[i] = (float)log(fc / fb);
    } else {
      lrc[i] = 0.0f;
    }
  }
}

} // namespace rerank
} // namespace dgf
