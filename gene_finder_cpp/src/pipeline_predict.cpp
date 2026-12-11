// InferencePipeline entry points: codon-table classification, FASTA input,
// predict() / predict_clean() / predict_streaming().
#include "pipeline_internal.hpp"

#include <system_error>

namespace dgf {

int InferencePipeline::Impl::classify_staged(
    const std::vector<std::string> &clean_seqs, int64_t total_bases) {
  // Upload staging: the N-mask buffers, sized for this genome now (the
  // encoder rewrites them right after classification).
  reserve_n_mask(static_cast<size_t>(total_bases));
  CHECK_CUDA(cudaStreamSynchronize(streams_[0]));
  const dgf::ClassifyStaging staging{
      reinterpret_cast<char *>(h_n_mask_pinned_.data()),
      h_n_mask_pinned_.capacity(), reinterpret_cast<char *>(d_n_mask_.data()),
      d_n_mask_.capacity()};
  return dgf::classify_scan(clean_seqs, dgf::ClassifyBackend::GPU,
                            dgf::kCodonClassifierLongOrfCodons, &staging)
      .best_table;
}

void InferencePipeline::Impl::preclassify(FastaInput &in) {
  // Genome-sized inputs only: on large / many-contig ones (the streamed
  // shape) classifying in setup costs more wall than it takes off the run,
  // so they classify in predict().
  if (config_.genetic_code != 0 || in.clean.empty() || stream_shape(in.clean))
    return;
  CHECK_CUDA(cudaSetDevice(config_.device_id));
  const int best = classify_staged(in.clean, in.total_bases);
  ensure_table(best);
  in.table = best;
}

InferencePipeline::FastaInput
InferencePipeline::load_fasta_input(const std::string &fasta_path) {
  FastaInput in;
  in.path = fasta_path;
  // Read FASTA file
  auto fasta_start = std::chrono::high_resolution_clock::now();
  in.reader = std::make_unique<FastaReader>(fasta_path);
  std::vector<FastaReader::Sequence> &sequences = in.sequences;
  {
    DGF_NVTX_RANGE("fasta_read");
    sequences = in.reader->read_all();
  }
  auto fasta_end = std::chrono::high_resolution_clock::now();
  in.read_ms =
      std::chrono::duration<double, std::milli>(fasta_end - fasta_start)
          .count();

  in.num_records = sequences.size();
  // Store sequence names for output (avoids needing to re-read FASTA)
  in.names.reserve(sequences.size());
  for (const auto &seq : sequences) {
    in.names.emplace_back(seq.id);
  }

  // Clean sequences and collect data (parallelized with OpenMP)
  std::vector<std::string> &clean_seqs = in.clean;
  std::vector<int32_t> &seq_indices = in.indices;
  clean_seqs.resize(sequences.size());
  seq_indices.resize(sequences.size());

  auto stage_clean0 = std::chrono::high_resolution_clock::now();
  {
    DGF_NVTX_RANGE("clean_sequences");
    // Strip whitespace (\n \r space \t) from each contig's raw mmap view.
    // Parallelized WITHIN each contig via a flat chunk decomposition (stream
    // compaction), so a few large contigs still saturate all cores (a
    // per-contig parallel_for is only N-contigs-wide). Bit-identical to
    // fasta_utils::clean_sequence.
    auto is_ws = [](char c) {
      return c == '\n' || c == '\r' || c == ' ' || c == '\t';
    };
    for (size_t i = 0; i < sequences.size(); i++)
      seq_indices[i] = static_cast<int32_t>(sequences[i].index);

    constexpr size_t kCleanChunk = 1 << 16; // 64 KiB
    struct Chunk {
      int contig;
      size_t lo, hi;
    };
    std::vector<Chunk> chunks;
    for (size_t i = 0; i < sequences.size(); i++) {
      const size_t len = sequences[i].data.size();
      for (size_t off = 0; off < len; off += kCleanChunk)
        chunks.push_back(
            {static_cast<int>(i), off, std::min(off + kCleanChunk, len)});
    }
    // Pass 1: count kept (non-whitespace) chars per chunk.
    std::vector<size_t> kept(chunks.size(), 0);
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
    for (size_t k = 0; k < chunks.size(); k++) {
      const char *d = sequences[chunks[k].contig].data.data();
      size_t n = 0;
      for (size_t j = chunks[k].lo; j < chunks[k].hi; j++)
        if (!is_ws(d[j]))
          ++n;
      kept[k] = n;
    }
    // Per-contig prefix sums -> each chunk's output offset (serial, cheap);
    // the output strings are sized in parallel (resize zero-fills and
    // first-touches every page).
    std::vector<size_t> clean_len(sequences.size());
    for (size_t k = 0, i = 0; i < sequences.size(); i++) {
      size_t total = 0;
      for (; k < chunks.size() && chunks[k].contig == static_cast<int>(i);
           k++) {
        // repurpose kept[k] as this chunk's output offset within its contig
        const size_t n = kept[k];
        kept[k] = total;
        total += n;
      }
      clean_len[i] = total;
      in.total_bases += total;
    }
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
    for (size_t i = 0; i < sequences.size(); i++)
      clean_seqs[i].resize(clean_len[i]);
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
    for (size_t k = 0; k < chunks.size(); k++) {
      // Pass 2: compact kept chars into each contig's output at its offset.
      const char *d = sequences[chunks[k].contig].data.data();
      char *o = clean_seqs[chunks[k].contig].data() + kept[k];
      size_t w = 0;
      for (size_t j = chunks[k].lo; j < chunks[k].hi; j++)
        if (!is_ws(d[j]))
          o[w++] = d[j];
    }
  }

  in.clean_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::high_resolution_clock::now() - stage_clean0)
                    .count();
  return in;
}

std::vector<GenePrediction>
InferencePipeline::Impl::predict(const std::string &fasta_path,
                                 bool apply_post_processing) {
  return predict_input(nullptr, fasta_path, apply_post_processing);
}

std::vector<GenePrediction>
InferencePipeline::Impl::predict(FastaInput &&input,
                                 bool apply_post_processing) {
  return predict_input(&input, input.path, apply_post_processing);
}

std::vector<GenePrediction>
InferencePipeline::Impl::predict_input(FastaInput *pre,
                                       const std::string &fasta_path,
                                       bool apply_post_processing) {
  DGF_NVTX_RANGE("predict");
  adopt_cpu_threads();
  auto total_start = std::chrono::high_resolution_clock::now();
  if (retired_clean_.valid())
    retired_clean_.wait(); // the previous input's contigs are freed

  // Reset stats
  stats_ = Stats{};
  sequence_names_.clear();

  // FASTA read + whitespace clean: done here, or ahead of time on another
  // thread (load_fasta_input, e.g. under the engine load; same code).
  FastaInput own;
  FastaInput &in = pre ? *pre : (own = load_fasta_input(fasta_path));
  stats_.fasta_read_time_ms = in.read_ms;
  stats_.num_sequences = in.num_records;
  stats_.total_bases += in.total_bases;
  sequence_names_ = std::move(in.names);
  std::vector<std::string> clean_seqs = std::move(in.clean);
  std::vector<int32_t> seq_indices = std::move(in.indices);
  const bool stage_prof = DGF_ENV_ON_CACHED("DGF_STAGE_PROFILE");
  if (stage_prof)
    detail::prof_line("stage", "clean_sequences", in.clean_ms);

  // Auto-detect translation table when config_.genetic_code == 0: classify the
  // ALREADY-cleaned sequences (no redundant FASTA re-read/clean), then drive
  // ORFFinder with the resolved table's stop set. clean_seqs is the same
  // whitespace-stripped data classify_fasta would build, so the classification
  // is identical.
  if (clean_seqs.empty()) {
    // no records (an empty file, or no header): no genes, as in Python; the
    // table stays as it is (nothing to classify)
  } else if (config_.genetic_code == 0 && pre && pre->table > 0) {
    // classified ahead of the run (preclassify)
    ensure_table(pre->table);
    if (stage_prof)
      std::cerr << "[stage] classify 0 ms (table " << pre->table
                << ", classified in setup)\n";
  } else if (config_.genetic_code == 0) {
    DGF_NVTX_RANGE("classify");
    auto stage_cls0 = std::chrono::high_resolution_clock::now();
    const int best = classify_staged(clean_seqs, stats_.total_bases);
    const bool rebuilt = ensure_table(best);
    if (stage_prof)
      std::cerr << "[stage] classify "
                << std::chrono::duration<double, std::milli>(
                       std::chrono::high_resolution_clock::now() - stage_cls0)
                       .count()
                << " ms (table " << best
                << (rebuilt ? ", ORF finder rebuilt" : "") << ")\n";
  }

  // Process all sequences (set_pp_stream may post-process them in-line)
  pp_applied_ = false;
  pp_raw_.clear();
  // Streamed post-processing (set_pp_stream) pays off only when contigs
  // finish while later ones are still scoring: many contigs, or a large
  // input. On one or a few contigs (a genome) the streamed join sits inside
  // predict() and the plain tail (the caller's post-processing worker) is as
  // fast or faster, so it is used there. DGF_PP_STREAM=1 streams any input;
  // DGF_PP_STREAM_MIN_CONTIGS / DGF_PP_STREAM_MIN_BP set the thresholds.
  // The same rule gates the --partial-genes stream (set_partial_stream): its
  // non-streamed path is the caller's post_process (same output).
  const bool stream_ok = pp_stream_wanted(clean_seqs);
  pps_allow_ = pps_on_ && stream_ok;
  pgs_allow_ = stream_ok;
  std::vector<GenePrediction> predictions;
  try {
    predictions = process_batch(clean_seqs, seq_indices);
  } catch (...) {
    pps_allow_ = false;
    pgs_allow_ = true;
    throw;
  }
  pps_allow_ = false;
  pgs_allow_ = true;

  // --partial-genes / set_keep_clean_sequences: keep the cleaned contigs
  // (indexed by FASTA index) for take_clean_sequences().
  last_clean_seqs_.clear();
  if (config_.partial_enabled || keep_clean_seqs_) {
    int32_t max_idx = -1;
    for (int32_t ix : seq_indices)
      max_idx = std::max(max_idx, ix);
    last_clean_seqs_.resize(static_cast<size_t>(max_idx + 1));
    for (size_t i = 0; i < clean_seqs.size(); i++)
      if (seq_indices[i] >= 0)
        last_clean_seqs_[seq_indices[i]] = std::move(clean_seqs[i]);
  } else if (!clean_seqs.empty()) {
    // Not kept: freed on a helper, off the critical path between the scoring
    // and the caller's output.
    try {
      retired_clean_ =
          std::async(std::launch::async, [v = std::move(clean_seqs)]() mutable {
            std::vector<std::string>().swap(v);
          });
    } catch (const std::system_error &) {
      // no thread to spare: the contigs (moved into the discarded task) are
      // freed here, on this thread
    }
  }

  // Mirror GenePredictionPipeline.predict(): apply configured post-processing
  // (length-conditional thresholds, genome-wide WIS) inline so callers get
  // filtered predictions out. Runtime is folded into total_time_ms below so
  // benchmark wall-clock stays comparable to the Python backend. Callers that
  // want to overlap post-proc(N) with GPU(N+1) - e.g. dgf_infer's multi-genome
  // streaming loop - pass apply_post_processing=false and submit raw preds to
  // a PostProcessWorker themselves.
  if (apply_post_processing && pp_applied_) {
    // streamed (set_pp_stream): finish the raw tail rows
    DGF_NVTX_RANGE("post_processing");
    pp_applied_ = false;
    predictions =
        dgf::finish_post_processing(std::move(predictions), pp_raw_, pps_cfg_);
    pp_raw_.clear();
    stats_.num_predictions = predictions.size();
  } else if (apply_post_processing && config_.post_process.any_enabled()) {
    DGF_NVTX_RANGE("post_processing");
    predictions = dgf::apply_post_processing(predictions, config_.post_process);
    stats_.num_predictions = predictions.size();
  }

  finish_stats(total_start);

  return predictions;
}

int InferencePipeline::Impl::classify_table(
    const std::vector<std::string> &clean_seqs) {
  if (config_.genetic_code != 0)
    return config_.genetic_code;
  return dgf::classify_scan(clean_seqs, dgf::ClassifyBackend::GPU).best_table;
}

std::vector<GenePrediction> InferencePipeline::Impl::predict_clean(
    const std::vector<std::string> &clean_seqs,
    const std::vector<int32_t> &fasta_index, int table) {
  adopt_cpu_threads();
  stats_ = Stats{};
  auto t0 = std::chrono::high_resolution_clock::now();
  ensure_table(table);
  stats_.num_sequences = clean_seqs.size();
  for (const auto &s : clean_seqs)
    stats_.total_bases += s.size();
  auto preds = process_batch(clean_seqs, fasta_index);
  stats_.total_time_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::high_resolution_clock::now() - t0)
                             .count();
  return preds;
}

void InferencePipeline::Impl::predict_streaming(
    const std::string &fasta_path,
    std::function<void(std::vector<GenePrediction> &)> callback,
    size_t sequences_per_batch) {
  // The partial-gene step works on whole genomes (and the stream would hand
  // the internal 3'-open rows to the callback): refused here.
  if (config_.partial_enabled)
    throw std::invalid_argument(
        "predict_streaming does not support partial genes; use predict()");
  adopt_cpu_threads();
  auto total_start = std::chrono::high_resolution_clock::now();
  stats_ = Stats{};
  sequence_names_.clear();

  // genetic_code 0 (auto): classify the whole file first, as predict() does
  // (one table per input; classify_fasta reads and cleans it the same way),
  // then score every batch under that table.
  if (config_.genetic_code == 0) {
    CHECK_CUDA(cudaSetDevice(config_.device_id));
    ensure_table(dgf::classify_fasta(fasta_path).best_table);
  }

  FastaReader reader(fasta_path);

  reader.for_each_batch(
      [&](const std::vector<FastaReader::Sequence> &batch) {
        std::vector<std::string> clean_seqs;
        std::vector<int32_t> seq_indices;

        for (const auto &seq : batch) {
          std::string clean = seq.clean_sequence();
          stats_.total_bases += clean.length();
          clean_seqs.push_back(std::move(clean));
          seq_indices.push_back(static_cast<int32_t>(seq.index));
          sequence_names_.emplace_back(seq.id);
        }

        stats_.num_sequences += batch.size();

        auto predictions = process_batch(clean_seqs, seq_indices);
        if (!predictions.empty()) {
          callback(predictions);
        }
      },
      sequences_per_batch);

  finish_stats(total_start);
}

} // namespace dgf
