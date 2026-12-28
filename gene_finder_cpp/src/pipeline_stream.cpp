// InferencePipeline streamed post-processing: score + per-contig argmax +
// partial genes (score_and_stream_partial) or WIS / length threshold
// (score_and_stream_pp) on a CPU worker while the GPU scores.
#include "candidate_rows.hpp"
#include "pipeline_internal.hpp"

#include <unordered_set>

namespace dgf {

// partial-gene streaming. The single-pass scorer works through units of whole
// (contig, strand) groups in contig order, so after each unit a prefix of the
// batch contigs is fully scored. A worker thread takes each newly finished
// prefix and, for the contigs that are not re-ranked, runs exactly what the
// non-streamed path does for them: the per-stop argmax (first-encounter
// winners, CandidateRows::argmax_winners as in scores_to_predictions), the
// 3'-open per-edge argmax rows, then the partial-gene per-contig work
// (partial::ContigProcessor == apply_partial_genes per contig). Every one of
// these is a function of the contig's own candidates and scores only, and the
// processor keeps the per-contig row order (complete winners, then 3'-open
// rows) and assembles the outputs in contig order, so the result is
// byte-identical. The re-ranked contigs (the GBM re-ranker batches over contigs
// on the GPU) are a tail step after scoring, on this thread.
bool InferencePipeline::Impl::score_and_stream_partial(
    const std::vector<std::string> &sequences,
    const std::vector<int32_t> &seq_indices,
    const std::vector<int64_t> &offsets, const ORFBatch &orfs,
    size_t num_complete) {
  const size_t nseq = sequences.size();
  if (!pgs_prm_.stream || !config_.max_score_per_stop_frame ||
      config_.save_all_orfs || config_.deterministic_output ||
      config_.top_k_per_stop_frame > 0 ||
      !partial::CodonSets::supported(resolved_genetic_code_) ||
      seq_indices.size() != nseq)
    return false;
  // FASTA ids: distinct, non-negative (predict(): 0..n-1)
  int32_t max_id = -1;
  for (int32_t fid : seq_indices) {
    if (fid < 0)
      return false;
    max_id = std::max(max_id, fid);
  }
  const size_t n_ids =
      std::max(static_cast<size_t>(max_id) + 1, later_contigs_.size());
  static const std::string kEmpty;
  std::vector<const std::string *> seq_by_id(n_ids, nullptr);
  for (size_t l = 0; l < nseq; ++l) {
    if (seq_by_id[seq_indices[l]])
      return false;
    seq_by_id[seq_indices[l]] = &sequences[l];
  }
  // candidate ranges per batch-local contig; both parts must be contig-sorted
  // (complete: canonical sort; 3'-open: appended in contig order)
  const bool rerank_on = reranker_ && reranker_->loaded();
  StreamPlan plan;
  if (!plan_stream(
          orfs, nseq, num_complete,
          [&](size_t l) {
            return rerank_on && config_.reranked_contig(sequences[l].size());
          },
          plan))
    return false;
  const std::vector<size_t> &cb = plan.cb, &ob = plan.ob;
  const std::vector<uint8_t> &tail = plan.tail;

  // the whole team: the last prefix and the tail (thread count never changes
  // the output)
  const int all_thr = omp_budget();
  const int want = pgs_prm_.stream_threads > 0 ? pgs_prm_.stream_threads
                                               : std::max(4, all_thr / 2);
  const int nthr = std::min(want, all_thr);
  partial_proc_ = std::make_unique<partial::ContigProcessor>(
      *pgs_bundle_, pgs_prm_, pgs_cfg_, resolved_genetic_code_, n_ids,
      pgs_dump_level_, &sequence_names_, nthr);
  for (size_t ci = 0; ci < n_ids; ++ci)
    if (!seq_by_id[ci])
      seq_by_id[ci] = &kEmpty;

  // the per-stop argmax / 3'-open rows of scores_to_predictions
  // (candidate_rows.hpp)
  const CandidateRows rows_of(orfs, scratch_all_scores_.data(), seq_indices,
                              offsets, config_.effective_score_gate(),
                              config_.save_all_orfs);

  // ---- worker: non-re-ranked contigs, per finished prefix ----------------
  size_t w_rows = 0, w_open3 = 0, w_contigs = 0;
  double w_cpu = 0;
  // re-ranked contigs: the worker also does their per-stop argmax (it does
  // not depend on the re-ranker) as soon as they are scored
  std::vector<std::vector<GenePrediction>> tail_win(nseq);
  // Streamed re-ranking (default; --partial-param stream_rerank=0 or env
  // DGF_PARTIAL_STREAM_RERANK=0 keeps it in the tail): the worker also re-ranks
  // the re-ranked contigs of each finished prefix. The re-ranker works per
  // contig (its batches group whole contigs; a contig's scores depend on its
  // own candidates and scores only) and so does the processor, so the output is
  // byte-identical to the tail path.
  bool rr_stream = rerank_on && pgs_prm_.stream_rerank != 0;
  if (const int t = dgf::env_tristate("DGF_PARTIAL_STREAM_RERANK"); t >= 0)
    rr_stream = rerank_on && t == 1;
  size_t w_rr_contigs = 0;
  double w_rr = 0, rr_prep = 0;
  const int worker_device = config_.device_id;
  const int worker_omp = omp_budget();
  std::vector<GenePrediction> w_preds, rpreds;
  std::vector<int32_t> w_cids;
  auto setup = [&] {
    omp_adopt(worker_omp); // this pipeline's budget, not the process default
    // The current CUDA device is per thread: the re-ranker and the CUDA
    // GBMs of ContigProcessor::process run here on this pipeline's GPU.
    CHECK_CUDA(cudaSetDevice(worker_device));
    if (rr_stream) { // overlaps the first unit's scoring
      const double p0 = now_ms();
      prepare_stream_reranker(sequences, tail, cb, orfs);
      rr_prep = now_ms() - p0;
    }
  };
  auto step = [&](size_t done_l, size_t f) {
    const double t0 = now_ms();
    w_preds.clear();
    w_cids.clear();
    // re-ranked contigs of this prefix: per-stop argmax, then ONE batched
    // re-rank on the re-ranker's own stream (overlaps the network scoring of
    // the next units), the score gate, then their 3'-open rows -- exactly
    // the tail path below, per contig
    if (rr_stream) {
      rpreds.clear();
      const size_t n_t = plan.tail_argmax(rows_of, done_l, f, rpreds);
      if (n_t) {
        const double r0 = now_ms();
        if (!rpreds.empty())
          rerank_and_gate(rpreds, orfs, seq_indices, offsets, sequences, cb[f],
                          cb[done_l]);
        w_rr += now_ms() - r0;
        const size_t n_c = rpreds.size();
        for (size_t l = done_l; l < f; ++l)
          if (tail[l]) {
            rows_of.open3_append(ob[l], ob[l + 1], rpreds);
            w_cids.push_back(seq_indices[l]);
          }
        w_open3 += rpreds.size() - n_c;
        w_rr_contigs += n_t;
        w_preds.insert(w_preds.end(), rpreds.begin(), rpreds.end());
      }
    }
    // runs of consecutive non-tail contigs: one argmax map per run
    plan.for_each_run(
        done_l, f,
        [&](size_t l) {
          if (!rr_stream)
            rows_of.argmax_append(cb[l], cb[l + 1], tail_win[l]);
        },
        [&](size_t l, size_t r) {
          // the run's complete winners, then its 3'-open rows (contig
          // chunks in parallel, concatenated in order: contig_chunks)
          const std::vector<size_t> cut = contig_chunks(cb, l, r, 4 * nthr);
          const size_t K = cut.size() - 1;
          std::vector<std::vector<GenePrediction>> pc(K), po(K);
          for_each_chunk(cut, nthr, [&](size_t k, size_t a, size_t b) {
            rows_of.argmax_append(cb[a], cb[b], pc[k]);
            rows_of.open3_append(ob[a], ob[b], po[k]);
          });
          for (const auto &v : pc)
            w_preds.insert(w_preds.end(), v.begin(), v.end());
          const size_t n_c = w_preds.size();
          for (const auto &v : po)
            w_preds.insert(w_preds.end(), v.begin(), v.end());
          w_open3 += w_preds.size() - n_c;
          for (size_t k = l; k < r; ++k)
            w_cids.push_back(seq_indices[k]);
        });
    // the last prefix (f == nseq) comes after the final unit: scoring is
    // over, so it gets the whole team
    if (!w_cids.empty())
      partial_proc_->process(w_cids, w_preds, seq_by_id,
                             f >= nseq ? all_thr : 0);
    w_rows += w_preds.size();
    w_contigs += w_cids.size();
    w_cpu += now_ms() - t0;
  };
  double t_join = 0;
  try {
    t_join = run_prefix_stream(sequences, offsets, orfs, setup, step);
  } catch (...) {
    partial_proc_.reset();
    throw;
  }
  stats_.partial_stream_join_ms += now_ms() - t_join;

  // ---- tail: re-ranked contigs (+ FASTA ids not in this batch) ------------
  const double t_tail = now_ms();
  std::vector<GenePrediction> preds;
  std::vector<int32_t> cids;
  if (!rr_stream)
    for (size_t l = 0; l < nseq; ++l)
      if (tail[l]) {
        preds.insert(preds.end(), tail_win[l].begin(), tail_win[l].end());
        cids.push_back(seq_indices[l]);
      }
  const double t_rr = now_ms();
  if (!rr_stream && rerank_on && !preds.empty())
    rerank_and_gate(preds, orfs, seq_indices, offsets, sequences, num_complete);
  if (rerank_on) // the job's re-scoring is done
    reranker_->free_retired();
  size_t t_open3 = preds.size();
  if (!rr_stream)
    for (size_t l = 0; l < nseq; ++l)
      if (tail[l])
        rows_of.open3_append(ob[l], ob[l + 1], preds);
  t_open3 = preds.size() - t_open3;
  for (size_t ci = 0; ci < n_ids; ++ci)
    if (seq_by_id[ci] == &kEmpty &&
        !(ci < later_contigs_.size() && later_contigs_[ci]))
      cids.push_back(static_cast<int32_t>(ci));
  const double t_partial = now_ms();
  if (!cids.empty()) // the tail has the CPU to itself: all threads
    partial_proc_->process(cids, preds, seq_by_id, all_thr);
  const double t_end = now_ms();
  stats_.partial_tail_ms += now_ms() - t_tail;
  stats_.partial_stream_cpu_ms += w_cpu;
  stats_.partial_stream_contigs += w_contigs;
  stats_.num_open3_rows += w_open3 + t_open3;
  stats_.num_predictions += w_rows + preds.size();
  if (DGF_ENV_ON_CACHED("DGF_STAGE_PROFILE"))
    std::cerr << "[stage] scores_to_predictions " << (now_ms() - t_join)
              << " ms  (partial-gene stream: join "
              << stats_.partial_stream_join_ms << " ms, tail "
              << stats_.partial_tail_ms << " ms [rerank " << (t_partial - t_rr)
              << ", partial " << (t_end - t_partial) << "], worker " << w_cpu
              << " ms, " << w_contigs << " streamed contigs; streamed rerank "
              << (rr_stream ? "on" : "off") << ": " << w_rr_contigs
              << " contigs, " << w_rr << " ms, prepare " << rr_prep << " ms)\n";
  return true;
}

// streaming without --partial-genes (set_pp_stream). Same scheme as
// score_and_stream_partial: the single-pass scorer works through units of whole
// (contig, strand) groups in contig order, so after each unit a prefix of the
// batch contigs is fully scored. A worker thread takes each newly finished
// prefix and, for the contigs that are not re-ranked, runs the per-stop argmax
// (first-encounter winners, CandidateRows::argmax_winners as in
// scores_to_predictions), then apply_post_processing on those rows. Both are
// exact per contig: the argmax key and WIS group ((sequence, strand)) never
// span contigs, the length threshold is per row and these rows are never
// re-ranked (base bins), and apply_post_processing keeps the row order. The
// unstreamed rows are contig-sorted (the canonical sort), so concatenating the
// per-contig outputs in contig order reproduces apply_post_processing on the
// whole set byte for byte. The re-ranked contigs (the GBM re-ranker batches
// over contigs on the GPU) are a tail step after scoring, on this thread: their
// argmax already ran on the worker; re-rank + score gate + post-processing run
// on the tail set (the same contigs the unstreamed re-ranker would batch).
bool InferencePipeline::Impl::score_and_stream_pp(
    const std::vector<std::string> &sequences,
    const std::vector<int32_t> &seq_indices,
    const std::vector<int64_t> &offsets, const ORFBatch &orfs,
    std::vector<GenePrediction> &out) {
  const size_t nseq = sequences.size();
  const size_t num_orfs = orfs.size();
  if (!config_.max_score_per_stop_frame || config_.save_all_orfs ||
      config_.deterministic_output || config_.top_k_per_stop_frame > 0 ||
      seq_indices.size() != nseq || nseq == 0)
    return false;
  // FASTA ids distinct (tail rows are split back per contig by id)
  {
    std::unordered_set<int32_t> seen;
    seen.reserve(nseq * 2);
    for (int32_t fid : seq_indices)
      if (!seen.insert(fid).second)
        return false;
  }
  // candidate ranges per batch-local contig; must be contig-sorted
  const bool rerank_on = reranker_ && reranker_->loaded();
  StreamPlan plan;
  if (!plan_stream(
          orfs, nseq, num_orfs,
          [&](size_t l) {
            return rerank_on && config_.reranked_contig(sequences[l].size());
          },
          plan))
    return false;
  const std::vector<size_t> &cb = plan.cb;
  const std::vector<uint8_t> &tail = plan.tail;
  const int nthr = std::min(std::max(1, pps_threads_), omp_budget());
  const PostProcessConfig &ppc = pps_cfg_;

  // the per-stop argmax of scores_to_predictions (candidate_rows.hpp)
  const CandidateRows rows_of(orfs, scratch_all_scores_.data(), seq_indices,
                              offsets, config_.effective_score_gate(),
                              config_.save_all_orfs);

  // ---- worker: non-re-ranked contigs, per finished prefix ----------------
  struct Seg {
    size_t l0; // first batch-local contig of this run
    std::vector<GenePrediction> rows;
  };
  std::vector<Seg> segs;
  size_t w_pre = 0, w_contigs = 0;
  double w_cpu = 0;
  std::vector<std::vector<GenePrediction>> tail_win(nseq);
  // Streamed re-ranking (default; DGF_PP_STREAM_RERANK=0 keeps it in the
  // tail): the worker also re-ranks the re-ranked contigs of each finished
  // prefix (on the re-ranker's own stream, overlapping the scoring of later
  // units). The re-ranker works per contig (its batches group whole contigs;
  // a contig's scores depend on its own candidates and scores only), so the
  // rows equal the tail path's, in the same contig order.
  bool rr_stream = rerank_on;
  if (const int t = dgf::env_tristate("DGF_PP_STREAM_RERANK"); t >= 0)
    rr_stream = rerank_on && t == 1;
  // re-ranked tail rows, contig order (streamed: already post-processed)
  std::vector<GenePrediction> tpre;
  double w_rr = 0;
  size_t w_rr_pre = 0;
  const int worker_device = config_.device_id;
  std::vector<GenePrediction> rpreds;
  auto setup = [&] {
    omp_adopt(nthr);
    // The current CUDA device is per thread: the streamed re-ranker runs
    // here on this pipeline's GPU.
    CHECK_CUDA(cudaSetDevice(worker_device));
    if (rr_stream) // overlaps the first unit's scoring
      prepare_stream_reranker(sequences, tail, cb, orfs);
  };
  auto step = [&](size_t done_l, size_t f) {
    const double t0 = now_ms();
    if (rr_stream) {
      // re-ranked contigs of this prefix: per-stop argmax, then ONE batched
      // re-rank and the score gate -- the tail path, per prefix
      rpreds.clear();
      plan.tail_argmax(rows_of, done_l, f, rpreds);
      if (!rpreds.empty()) {
        const double r0 = now_ms();
        rerank_and_gate(rpreds, orfs, seq_indices, offsets, sequences, cb[f],
                        cb[done_l]);
        w_rr_pre += rpreds.size();
        // their post-processing too (per contig, as for the runs below): no
        // raw tail rows are left for the caller
        if (!rpreds.empty()) {
          const std::vector<GenePrediction> kept =
              apply_post_processing(rpreds, ppc);
          tpre.insert(tpre.end(), kept.begin(), kept.end());
        }
        w_rr += now_ms() - r0;
      }
    }
    // runs of consecutive non-tail contigs: one argmax map + one
    // post-processing call per run
    plan.for_each_run(
        done_l, f,
        [&](size_t l) {
          if (!rr_stream)
            rows_of.argmax_append(cb[l], cb[l + 1], tail_win[l]);
        },
        [&](size_t l, size_t r) {
          // contig chunks in parallel (contig_chunks), one segment each
          const std::vector<size_t> cut = contig_chunks(cb, l, r, 4 * nthr);
          const size_t K = cut.size() - 1;
          std::vector<Seg> part(K);
          std::vector<size_t> n_pre(K, 0);
          for_each_chunk(cut, nthr, [&](size_t k, size_t a, size_t b) {
            std::vector<GenePrediction> run;
            rows_of.argmax_append(cb[a], cb[b], run);
            n_pre[k] = run.size();
            if (!run.empty())
              part[k] = {a, apply_post_processing(run, ppc)};
          });
          for (size_t k = 0; k < K; ++k) {
            w_pre += n_pre[k];
            if (n_pre[k])
              segs.push_back(std::move(part[k]));
          }
          w_contigs += r - l;
        });
    w_cpu += now_ms() - t0;
  };
  const double t_join =
      run_prefix_stream(sequences, offsets, orfs, setup, step);
  stats_.pp_stream_join_ms += now_ms() - t_join;

  // ---- tail: re-ranked contigs (unless streamed) ---------------------------
  const double t_tail = now_ms();
  if (!rr_stream)
    for (size_t l = 0; l < nseq; ++l)
      if (tail[l])
        tpre.insert(tpre.end(), tail_win[l].begin(), tail_win[l].end());
  if (!rr_stream && rerank_on && !tpre.empty())
    rerank_and_gate(tpre, orfs, seq_indices, offsets, sequences, num_orfs);
  if (rerank_on) // the job's re-scoring is done
    reranker_->free_retired();

  // ---- assemble in contig order --------------------------------------------
  // The tail rows stay raw (pp_raw_ = 1): their post-processing runs where
  // the unstreamed path runs it (finish_post_processing on the caller's
  // post-processing worker), so it still overlaps the next genome.
  size_t total = tpre.size();
  for (const auto &sg : segs)
    total += sg.rows.size();
  out.clear();
  out.reserve(total);
  pp_raw_.clear();
  const bool tail_raw = !rr_stream && !tpre.empty();
  if (tail_raw)
    pp_raw_.reserve(total);
  size_t si = 0, ti = 0;
  for (size_t l = 0; l < nseq; ++l) {
    if (tail[l]) {
      const int32_t fid = seq_indices[l];
      while (ti < tpre.size() && tpre[ti].sequence_id == fid) {
        out.push_back(tpre[ti++]);
        if (tail_raw)
          pp_raw_.push_back(1);
      }
    } else if (si < segs.size() && segs[si].l0 == l) {
      out.insert(out.end(), segs[si].rows.begin(), segs[si].rows.end());
      if (tail_raw)
        pp_raw_.insert(pp_raw_.end(), segs[si].rows.size(), 0);
      ++si;
    }
  }
  if (si != segs.size() || ti != tpre.size())
    throw std::logic_error("score_and_stream_pp: row assembly mismatch");
  stats_.pp_tail_ms += now_ms() - t_tail;
  stats_.pp_stream_cpu_ms += w_cpu;
  stats_.pp_stream_contigs += w_contigs;
  stats_.num_predictions += w_pre + (rr_stream ? w_rr_pre : tpre.size());
  if (DGF_ENV_ON_CACHED("DGF_STAGE_PROFILE"))
    std::cerr << "[stage] scores_to_predictions " << (now_ms() - t_join)
              << " ms  (pp stream: join " << stats_.pp_stream_join_ms
              << " ms, tail " << stats_.pp_tail_ms << " ms, worker " << w_cpu
              << " ms (re-rank " << w_rr << " ms, "
              << (rr_stream ? "streamed" : "tail") << "), " << w_contigs
              << " streamed contigs, " << tpre.size() << " raw tail rows, "
              << out.size() << " rows)\n";
  return true;
}

double InferencePipeline::Impl::run_prefix_stream(
    const std::vector<std::string> &sequences,
    const std::vector<int64_t> &offsets, const ORFBatch &orfs,
    std::function<void()> setup, std::function<void(size_t, size_t)> step) {
  PrefixWorker worker(std::move(setup), std::move(step));
  std::function<void(size_t)> on_unit = [&](size_t f) { worker.advance(f); };
  const double t_sp = now_ms();
  try {
    score_single_pass(sequences, offsets, orfs, scratch_all_scores_, &on_unit);
    wr_stage("score_single_pass_total", t_sp);
    const double t_join = now_ms();
    worker.finish(sequences.size());
    return t_join;
  } catch (...) {
    worker.abort();
    throw;
  }
}

void InferencePipeline::Impl::prepare_stream_reranker(
    const std::vector<std::string> &sequences, const std::vector<uint8_t> &tail,
    const std::vector<size_t> &cb, const ORFBatch &orfs) {
  // Size the re-ranker's scratch and pinned staging for a streamed batch
  // (chunk = the largest re-ranked contig, or up to 8 MB of them), so that
  // nothing frees or synchronises the device while scoring runs.
  size_t max_len = 0, tot_len = 0, n_t = 0;
  size_t max_long = 0, tot_long = 0, max_cand = 0, tot_cand = 0;
  for (size_t l = 0; l < sequences.size(); ++l)
    if (tail[l]) {
      max_len = std::max(max_len, sequences[l].size());
      tot_len += sequences[l].size();
      ++n_t;
      size_t nl = 0;
      for (size_t i = cb[l]; i < cb[l + 1]; ++i)
        nl += (orfs.stops[i] - orfs.starts[i]) >= 900;
      max_long = std::max(max_long, nl);
      tot_long += nl;
      max_cand = std::max(max_cand, cb[l + 1] - cb[l]);
      tot_cand += cb[l + 1] - cb[l];
    }
  if (n_t)
    reranker_->prepare(std::max(max_len, std::min(tot_len, (size_t)8 << 20)),
                       n_t, std::min(tot_long, 2 * max_long),
                       std::min(tot_cand, 2 * max_cand));
}

} // namespace dgf
