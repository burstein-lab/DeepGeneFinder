// Coding-potential GBM re-ranker: the batched driver (many contigs per kernel
// launch; each contig's scores depend on its own data only).

#include "coding_reranker_internal.cuh"

namespace dgf {

namespace {
constexpr size_t RR_MAXC = 4096; // contigs per batched chunk
}

void CodingReranker::reserve(size_t chunk_bytes, size_t max_contigs,
                             size_t max_long_orfs, size_t max_survivors) {
  if (!loaded())
    return;
  if (!bscr_)
    bscr_ = std::make_unique<BatchScratch>();
  BatchScratch &b = *bscr_;
  b.ensure_stream();
  const size_t C = std::max<size_t>(1, std::min(max_contigs, RR_MAXC));
  b.ensure_bytes(std::max<size_t>(std::min(chunk_bytes, b.byte_budget), 1));
  b.ensure_c(C);
  b.ensure_cv(C * rerank::VOCAB);
  b.ensure_orf(std::max<size_t>(max_long_orfs, 1));
  b.ensure_surv(std::max<size_t>(max_survivors, 1));
  b.upload_forest(forest_);
  CHECK_CUDA(cudaStreamSynchronize(b.stream));
}

void CodingReranker::prepare(size_t chunk_bytes, size_t max_contigs,
                             size_t max_long_orfs, size_t max_survivors) {
  if (!loaded())
    return;
  if (!bscr_)
    bscr_ = std::make_unique<BatchScratch>();
  BatchScratch &b = *bscr_;
  b.ensure_stream();
  b.prepared = true;
  b.byte_budget = std::max<size_t>(chunk_bytes, 1);
  const size_t C = std::max<size_t>(1, std::min(max_contigs, RR_MAXC));
  const size_t no = std::max<size_t>(max_long_orfs, 1);
  const size_t ns = std::max<size_t>(max_survivors, 1);
  b.ensure_bytes(b.byte_budget);
  b.ensure_c(C);
  b.ensure_cv(C * rerank::VOCAB);
  b.ensure_orf(no);
  b.ensure_surv(ns);
  b.upload_forest(forest_);
  std::vector<uint8_t> u8;
  std::vector<long> l;
  std::vector<int> i;
  std::vector<unsigned int> u;
  std::vector<float> f;
  std::vector<int32_t> i32;
  std::vector<int8_t> i8;
  b.host(b.h_bytes, u8, b.byte_budget);
  b.host(b.h_boff, l, C);
  b.host(b.h_nlen, i, C);
  b.host(b.h_bg, u, C * rerank::VOCAB);
  b.host(b.h_cod, u, C * rerank::VOCAB);
  b.host(b.h_lr, f, C * rerank::VOCAB);
  for (int p = 0; p < 2; ++p) {
    b.host(b.h_lo[p], l, no);
    b.host(b.h_off[p], l, no + 1);
    b.host(b.h_orfc[p], i, no);
  }
  b.host(b.h_ss, i32, ns);
  b.host(b.h_se, i32, ns);
  b.host(b.h_sst, i8, ns);
  b.host(b.h_sc, i, ns);
  b.host(b.h_cl1, f, ns);
  b.host(b.h_prob, f, ns);
  CHECK_CUDA(cudaStreamSynchronize(b.stream));
}

void CodingReranker::free_retired() {
  if (bscr_)
    bscr_->free_retired();
}

struct CodingReranker::ChunkHost {
  std::vector<long> boff, lo[2], off[2];
  std::vector<int> nlen, orfc[2], sc;
  std::vector<unsigned int> bg, cod;
  std::vector<float> lr, cl1, prob;
  std::vector<int32_t> ss, se;
  std::vector<int8_t> sst;
};

// Upload the concatenated contig bytes: contigs >= 1 MB straight from
// their strings, each run of smaller ones through the (pinned when
// prepared) staging buffer at its own offset (same device bytes as
// staging everything; a whole genome skips the host concatenation).
void CodingReranker::upload_chunk_bytes(
    BatchScratch &B, const std::vector<RerankBatchItem> &items,
    const size_t *idx, size_t C, const long *boff, const int *nlen,
    long total) {
  cudaStream_t st = B.stream;
  constexpr size_t kDirect = (size_t)1 << 20;
  std::vector<uint8_t> fb_bytes;
  uint8_t *bytes = nullptr;
  size_t j = 0;
  while (j < C) {
    const std::string &sj = *items[idx[j]].seq;
    if (sj.size() >= kDirect) {
      CHECK_CUDA(cudaMemcpyAsync(B.d_bytes.data() + boff[j], sj.data(),
                                 sj.size(), cudaMemcpyHostToDevice, st));
      ++j;
      continue;
    }
    if (!bytes)
      bytes = B.host(B.h_bytes, fb_bytes, (size_t)total);
    size_t j1 = j;
    while (j1 < C && items[idx[j1]].seq->size() < kDirect)
      ++j1;
    const size_t run = (size_t)(boff[j1 - 1] + nlen[j1 - 1] - boff[j]);
    for (size_t q = j; q < j1; ++q) {
      const std::string &sq = *items[idx[q]].seq;
      std::memcpy(bytes + boff[q], sq.data(), sq.size());
    }
    CHECK_CUDA(cudaMemcpyAsync(B.d_bytes.data() + boff[j], bytes + boff[j], run,
                               cudaMemcpyHostToDevice, st));
    j = j1;
  }
}

// The contig layout upload, both strands' hexamer tracks and the background
// histograms (both strands into d_bg; d_cod zeroed for coding_hist).
void CodingReranker::tracks_and_bg(BatchScratch &B, size_t C, int max_m,
                                   const long *boff, const int *nlen) {
  cudaStream_t st = B.stream;
  CHECK_CUDA(cudaMemcpyAsync(B.d_boff.data(), boff, C * sizeof(long),
                             cudaMemcpyHostToDevice, st));
  CHECK_CUDA(cudaMemcpyAsync(B.d_nlen.data(), nlen, C * sizeof(int),
                             cudaMemcpyHostToDevice, st));
  CHECK_CUDA(cudaMemsetAsync(B.d_bg.data(), 0,
                             C * rerank::VOCAB * sizeof(unsigned int), st));
  CHECK_CUDA(cudaMemsetAsync(B.d_cod.data(), 0,
                             C * rerank::VOCAB * sizeof(unsigned int), st));

  dim3 gtrack((unsigned)rerank::grid(std::max(max_m, 1)), (unsigned)C);
  rerank::track_seg<<<gtrack, rerank::BS, 0, st>>>(
      B.d_bytes.data(), B.d_boff.data(), B.d_nlen.data(), B.d_tf.data(),
      B.d_tr.data());
  CHECK_CUDA(cudaGetLastError());
  dim3 ghist((unsigned)std::min<long>(rerank::grid(std::max(max_m, 1)), 1024),
             (unsigned)C);
  // both strands' bg
  rerank::bg_hist_seg<<<ghist, rerank::BS, 0, st>>>(
      B.d_tf.data(), B.d_boff.data(), B.d_nlen.data(), B.d_bg.data());
  CHECK_CUDA(cudaGetLastError());
  rerank::bg_hist_seg<<<ghist, rerank::BS, 0, st>>>(
      B.d_tr.data(), B.d_boff.data(), B.d_nlen.data(), B.d_bg.data());
  CHECK_CUDA(cudaGetLastError());
}

// Coding-hist ORF position lists of one strand (fwd ORFs on the fwd track, rc
// ORFs on the rc track) and the coding histogram kernel.
void CodingReranker::coding_hist(BatchScratch &B,
                                 const std::vector<RerankBatchItem> &items,
                                 const size_t *idx, size_t C, const int *nlen,
                                 bool forward, int32_t *track, ChunkHost &h) {
  cudaStream_t st = B.stream;
  const int ps = forward ? 0 : 1;
  size_t n = 0;
  for (size_t j = 0; j < C; ++j)
    for (const auto &o : *items[idx[j]].long_orfs)
      if (o.stop - o.start >= rerank::MIN_CODING_LEN &&
          (o.strand == 1) == forward)
        ++n;
  long *lo = B.host(B.h_lo[ps], h.lo[ps], n);
  long *off = B.host(B.h_off[ps], h.off[ps], n + 1);
  int *orfc = B.host(B.h_orfc[ps], h.orfc[ps], n);
  long tp = 0;
  size_t w = 0;
  for (size_t j = 0; j < C; ++j) {
    const auto &orfs = *items[idx[j]].long_orfs;
    const int nc = nlen[j];
    for (const auto &o : orfs) {
      int L = o.stop - o.start;
      if (L < rerank::MIN_CODING_LEN)
        continue;
      if ((o.strand == 1) != forward)
        continue;
      lo[w] = forward ? o.start : (nc - o.stop);
      orfc[w] = (int)j;
      off[w] = tp;
      ++w;
      tp += (L - 9) / 3 + 1;
    }
  }
  off[w] = tp;
  if (tp > 0) {
    B.ensure_orf(std::max(n, (size_t)1));
    CHECK_CUDA(cudaMemcpyAsync(B.d_lo.data(), lo, n * sizeof(long),
                               cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(B.d_off.data(), off, (n + 1) * sizeof(long),
                               cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(B.d_orfc.data(), orfc, n * sizeof(int),
                               cudaMemcpyHostToDevice, st));
    // ~64k positions per block (amortizes the 16 KB shared histogram
    // flush), whole ORFs per block
    const long nO = (long)n;
    const long per = std::max<long>(
        1, std::min<long>(nO, (long)((double)nO * 65536.0 /
                                     (double)std::max<long>(tp, 1))));
    rerank::coding_hist_seg_sm<<<(unsigned)((nO + per - 1) / per), rerank::BS,
                                 0, st>>>(
        B.d_lo.data(), B.d_off.data(), B.d_orfc.data(), nO, track,
        B.d_boff.data(), B.d_nlen.data(), B.d_cod.data(), per);
    CHECK_CUDA(cudaGetLastError());
  }
}

// Per-contig add-one-smoothed log-ratio. Default: host (bit-identical to
// the Python reference). Opt-in (config.reranker_device_logratio):
// on-device kernel - faster (no C*VOCAB round-trip), ~1 ulp risk.
void CodingReranker::logratio(BatchScratch &B, size_t C, bool device_logratio,
                              ChunkHost &h) {
  cudaStream_t st = B.stream;
  if (device_logratio) {
    rerank::logratio_seg<<<(unsigned)C, rerank::BS, 0, st>>>(
        B.d_bg.data(), B.d_cod.data(), B.d_lr.data());
    CHECK_CUDA(cudaGetLastError());
  } else {
    unsigned int *h_bg = B.host(B.h_bg, h.bg, C * rerank::VOCAB);
    unsigned int *h_cod = B.host(B.h_cod, h.cod, C * rerank::VOCAB);
    CHECK_CUDA(cudaMemcpyAsync(h_bg, B.d_bg.data(),
                               C * rerank::VOCAB * sizeof(unsigned int),
                               cudaMemcpyDeviceToHost, st));
    CHECK_CUDA(cudaMemcpyAsync(h_cod, B.d_cod.data(),
                               C * rerank::VOCAB * sizeof(unsigned int),
                               cudaMemcpyDeviceToHost, st));
    CHECK_CUDA(cudaStreamSynchronize(st));
    float *h_lr = B.host(B.h_lr, h.lr, C * rerank::VOCAB);
    std::fill(h_lr, h_lr + C * rerank::VOCAB, 0.0f);
    for (size_t j = 0; j < C; ++j) {
      const unsigned int *bg = h_bg + j * rerank::VOCAB,
                         *cod = h_cod + j * rerank::VOCAB;
      double sum_cod = 0, sum_bg = 0;
      for (int i = 0; i < rerank::VOCAB; ++i) {
        sum_cod += cod[i];
        sum_bg += bg[i];
      }
      if (sum_cod >= 1000.0) {
        float *lr = h_lr + j * rerank::VOCAB;
        for (int i = 0; i < rerank::VOCAB; ++i) {
          double fc = (cod[i] + 1.0) / (sum_cod + rerank::VOCAB);
          double fb = (bg[i] + 1.0) / (sum_bg + rerank::VOCAB);
          lr[i] = (float)std::log(fc / fb);
        }
      }
    }
    CHECK_CUDA(cudaMemcpyAsync(B.d_lr.data(), h_lr,
                               C * rerank::VOCAB * sizeof(float),
                               cudaMemcpyHostToDevice, st));
  }
}

// Survivors across the chunk: upload, GBM rescore kernel, D2H (synchronous)
// into each contig's result.
void CodingReranker::score_survivors(BatchScratch &B,
                                     const std::vector<RerankBatchItem> &items,
                                     const size_t *idx, size_t C, ChunkHost &h,
                                     std::vector<std::vector<float>> &results) {
  cudaStream_t st = B.stream;
  long Ntot = 0;
  for (size_t j = 0; j < C; ++j)
    Ntot += (long)items[idx[j]].survivors->size();
  int32_t *ss = B.host(B.h_ss, h.ss, Ntot);
  int32_t *se = B.host(B.h_se, h.se, Ntot);
  int8_t *sst = B.host(B.h_sst, h.sst, Ntot);
  int *scv = B.host(B.h_sc, h.sc, Ntot);
  float *cl1 = B.host(B.h_cl1, h.cl1, Ntot);
  long w = 0;
  for (size_t j = 0; j < C; ++j) {
    const auto &sv = *items[idx[j]].survivors;
    const auto &c1 = *items[idx[j]].cl1;
    for (size_t k = 0; k < sv.size(); ++k) {
      ss[w] = sv[k].start;
      se[w] = sv[k].stop;
      sst[w] = sv[k].strand;
      scv[w] = (int)j;
      cl1[w] = c1[k];
      ++w;
    }
  }
  B.ensure_surv((size_t)std::max<long>(Ntot, 1));
  CHECK_CUDA(cudaMemcpyAsync(B.d_ss.data(), ss, Ntot * sizeof(int32_t),
                             cudaMemcpyHostToDevice, st));
  CHECK_CUDA(cudaMemcpyAsync(B.d_se.data(), se, Ntot * sizeof(int32_t),
                             cudaMemcpyHostToDevice, st));
  CHECK_CUDA(cudaMemcpyAsync(B.d_sst.data(), sst, Ntot * sizeof(int8_t),
                             cudaMemcpyHostToDevice, st));
  CHECK_CUDA(cudaMemcpyAsync(B.d_sc.data(), scv, Ntot * sizeof(int),
                             cudaMemcpyHostToDevice, st));
  CHECK_CUDA(cudaMemcpyAsync(B.d_cl1.data(), cl1, Ntot * sizeof(float),
                             cudaMemcpyHostToDevice, st));
  B.upload_forest(forest_);
  rerank::rescore_seg<<<static_cast<unsigned>(rerank::grid(Ntot)), rerank::BS,
                        0, st>>>(
      B.d_ss.data(), B.d_se.data(), B.d_sst.data(), B.d_sc.data(), Ntot,
      B.d_boff.data(), B.d_nlen.data(), B.d_tf.data(), B.d_tr.data(),
      B.d_lr.data(), B.d_cl1.data(), B.d_bytes.data(), B.d_nodes.data(),
      B.d_root.data(), (int)forest_.root.size(), forest_.baseline,
      B.d_prob.data());
  CHECK_CUDA(cudaGetLastError());
  float *prob = B.host(B.h_prob, h.prob, Ntot);
  CHECK_CUDA(cudaMemcpyAsync(prob, B.d_prob.data(), Ntot * sizeof(float),
                             cudaMemcpyDeviceToHost, st));
  CHECK_CUDA(cudaStreamSynchronize(st));
  long rd = 0;
  for (size_t j = 0; j < C; ++j) {
    size_t nsv = items[idx[j]].survivors->size();
    results[idx[j]].assign(prob + rd, prob + rd + nsv);
    rd += (long)nsv;
  }
}

namespace {
// The next chunk active[a0, return): contigs in order, bounded by the byte
// budget and RR_MAXC contigs (at least one contig).
size_t next_chunk(const std::vector<RerankBatchItem> &items,
                  const std::vector<size_t> &active, size_t a0,
                  size_t byte_budget) {
  const size_t MAXC = RR_MAXC;
  size_t a1 = a0, cb = 0;
  while (a1 < active.size()) {
    size_t sz = items[active[a1]].seq->size();
    if (a1 > a0 && (cb + sz > byte_budget || (a1 - a0) >= MAXC))
      break;
    cb += sz;
    ++a1;
  }
  return a1;
}
} // namespace

std::vector<std::vector<float>>
CodingReranker::rescore_batch(const std::vector<RerankBatchItem> &items,
                              bool device_logratio) {
  std::vector<std::vector<float>> results(items.size());
  if (!loaded()) {
    for (size_t i = 0; i < items.size(); ++i)
      results[i] = *items[i].cl1;
    return results;
  }
  if (!bscr_)
    bscr_ = std::make_unique<BatchScratch>();
  BatchScratch &B = *bscr_;
  B.ensure_stream();
  // Degenerate contigs (too short / no survivors) keep the network score and
  // don't hit the GPU.
  std::vector<size_t> active;
  for (size_t i = 0; i < items.size(); ++i) {
    if (items[i].seq->size() >= 6 && !items[i].survivors->empty())
      active.push_back(i);
    else
      results[i] = *items[i].cl1;
  }
  // seq bytes per chunk (tracks use 8x this on-device). Chunking only groups
  // whole contigs, and every contig's result depends on its own data only.
  const size_t BYTE_BUDGET = B.byte_budget;

  size_t a0 = 0;
  while (a0 < active.size()) {
    // Assemble a chunk of contigs bounded by byte budget + contig count.
    const size_t a1 = next_chunk(items, active, a0, BYTE_BUDGET);
    const size_t C = a1 - a0;
    const size_t *idx = active.data() + a0;
    ChunkHost h;
    // Host layout: concatenated bytes + per-contig offsets/lengths.
    long *boff = B.host(B.h_boff, h.boff, C);
    int *nlen = B.host(B.h_nlen, h.nlen, C);
    long total = 0;
    int max_m = 0;
    for (size_t j = 0; j < C; ++j) {
      const auto &it = items[idx[j]];
      boff[j] = total;
      nlen[j] = (int)it.seq->size();
      total += nlen[j];
      max_m = std::max(max_m, nlen[j] - 5);
    }
    B.ensure_bytes((size_t)total);
    B.ensure_c(C);
    B.ensure_cv(C * rerank::VOCAB);
    upload_chunk_bytes(B, items, idx, C, boff, nlen, total);
    tracks_and_bg(B, C, max_m, boff, nlen);
    coding_hist(B, items, idx, C, nlen, true, B.d_tf.data(), h);
    coding_hist(B, items, idx, C, nlen, false, B.d_tr.data(), h);
    logratio(B, C, device_logratio, h);
    score_survivors(B, items, idx, C, h, results);
    a0 = a1;
  }
  return results;
}

} // namespace dgf
