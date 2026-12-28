// InferencePipeline entry points: codon-table classification, FASTA input,
// predict() / predict_clean() / predict_streaming().
#include "pipeline_internal.hpp"

#include <numeric>
#include <system_error>

namespace dgf {

TableChoice InferencePipeline::Impl::classify_tables(
    const std::vector<std::string> &clean_seqs,
    const ClassifyStaging *staging) {
  if (config_.genetic_code == kGeneticCodeContig) {
    std::vector<size_t> unclear;
    TableChoice tables =
        dgf::classify_contigs(clean_seqs, dgf::ClassifyBackend::GPU,
                              dgf::kCodonClassifierLongOrfCodons, staging,
                              config_.two_table_scoring ? &unclear : nullptr);
    if (unclear.empty())
      return tables;
    return score_two_tables(clean_seqs, unclear, std::move(tables));
  }
  if (config_.genetic_code == kGeneticCodeFile)
    return {dgf::classify_scan(clean_seqs, dgf::ClassifyBackend::GPU,
                               dgf::kCodonClassifierLongOrfCodons, staging)
                .best_table,
            {}};
  return {config_.genetic_code, {}};
}

TableChoice InferencePipeline::Impl::score_two_tables(
    const std::vector<std::string> &clean_seqs,
    const std::vector<size_t> &unclear, TableChoice tables) {
  DGF_NVTX_RANGE("two_table_scoring");
  std::vector<std::string> seqs;
  std::vector<int32_t> idx;
  for (const size_t i : unclear) {
    seqs.push_back(clean_seqs[i]);
    idx.push_back(static_cast<int32_t>(idx.size()));
  }
  struct Restore { // a trial: the run's settings and counters stay as they were
    Impl &im;
    Stats stats;
    bool partial, pps, pgs;
    ~Restore() {
      im.stats_ = stats;
      im.config_.partial_enabled = partial;
      im.pps_allow_ = pps;
      im.pgs_allow_ = pgs;
    }
  } restore{*this, stats_, config_.partial_enabled, pps_allow_, pgs_allow_};
  config_.partial_enabled = false;
  pps_allow_ = pgs_allow_ = false;
  const auto sums = [&](int table) {
    ensure_table(table);
    std::vector<GenePrediction> genes = process_batch(seqs, idx);
    if (config_.post_process.any_enabled())
      genes = dgf::apply_post_processing(genes, config_.post_process);
    std::vector<double> sum(seqs.size(), 0.0);
    for (const auto &g : genes)
      sum[g.sequence_id] += static_cast<double>(g.score) * (g.stop - g.start);
    return sum;
  };
  const std::vector<double> sum_4 = sums(4), sum_11 = sums(11);
  std::vector<std::uint8_t> own(clean_seqs.size());
  for (size_t i = 0; i < own.size(); ++i)
    own[i] = static_cast<std::uint8_t>(tables.of(i));
  for (size_t k = 0; k < unclear.size(); ++k)
    if (dgf::two_table_switch(sum_11[k], sum_4[k]))
      own[unclear[k]] = 4;
  return dgf::table_choice(tables.table, std::move(own));
}

TableChoice InferencePipeline::Impl::classify_staged(
    const std::vector<std::string> &clean_seqs, int64_t total_bases) {
  // Upload staging: the N-mask buffers, sized for this genome now (the
  // encoder rewrites them right after classification).
  reserve_n_mask(static_cast<size_t>(total_bases));
  CHECK_CUDA(cudaStreamSynchronize(streams_[0]));
  const dgf::ClassifyStaging staging{
      reinterpret_cast<char *>(h_n_mask_pinned_.data()),
      h_n_mask_pinned_.capacity(), reinterpret_cast<char *>(d_n_mask_.data()),
      d_n_mask_.capacity()};
  return classify_tables(clean_seqs, &staging);
}

void InferencePipeline::Impl::preclassify(FastaInput &in) {
  // Genome-sized inputs only: on large / many-contig ones (the streamed
  // shape) classifying in setup costs more wall than it takes off the run,
  // so they classify in predict().
  if (!detects_genetic_code(config_.genetic_code) || in.clean.empty() ||
      stream_shape(in.clean) || config_.two_table_scoring)
    return; // (two-table scoring is part of the run)
  CHECK_CUDA(cudaSetDevice(config_.device_id));
  TableChoice best = classify_staged(in.clean, in.total_bases);
  ensure_table(best.table);
  in.table = best.table;
  in.contig_tables = std::move(best.contig_tables);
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

  // Auto-detect the translation table(s) (genetic_code file / contig): classify
  // the ALREADY-cleaned sequences (no redundant FASTA re-read/clean), then
  // drive ORFFinder with the resolved table's stop set. clean_seqs is the same
  // whitespace-stripped data classify_fasta would build, so the classification
  // is identical.
  const bool detect = detects_genetic_code(config_.genetic_code);
  TableChoice tables{resolved_genetic_code_, {}};
  if (clean_seqs.empty()) {
    // no records (an empty file, or no header): no genes, as in Python; the
    // table stays as it is (nothing to classify)
  } else if (detect && pre && pre->table > 0) {
    // classified ahead of the run (preclassify)
    tables = {pre->table, std::move(pre->contig_tables)};
    ensure_table(tables.table);
    if (stage_prof)
      std::cerr << "[stage] classify 0 ms (table " << pre->table
                << ", classified in setup)\n";
  } else if (detect) {
    DGF_NVTX_RANGE("classify");
    auto stage_cls0 = std::chrono::high_resolution_clock::now();
    tables = classify_staged(clean_seqs, stats_.total_bases);
    const bool rebuilt = ensure_table(tables.table);
    if (stage_prof)
      std::cerr << "[stage] classify "
                << std::chrono::duration<double, std::milli>(
                       std::chrono::high_resolution_clock::now() - stage_cls0)
                       .count()
                << " ms (table " << tables.table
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
    predictions = process_by_table(clean_seqs, seq_indices, tables);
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
  if (!detects_genetic_code(config_.genetic_code))
    return config_.genetic_code;
  return dgf::classify_scan(clean_seqs, dgf::ClassifyBackend::GPU).best_table;
}

std::vector<GenePrediction> InferencePipeline::Impl::process_by_table(
    std::vector<std::string> &sequences,
    const std::vector<int32_t> &seq_indices, const TableChoice &tables) {
  contig_genetic_codes_.clear();
  if (tables.contig_tables.empty()) {
    ensure_table(tables.table);
    return process_batch(sequences, seq_indices);
  }
  const size_t n = sequences.size();
  int32_t max_id = -1;
  for (const int32_t id : seq_indices)
    max_id = std::max(max_id, id);
  const size_t n_ids = static_cast<size_t>(max_id + 1);
  contig_genetic_codes_.assign(n_ids, static_cast<uint8_t>(tables.table));
  // the file's table first: its batch is the large one, and the one streamed
  std::vector<int> order{tables.table};
  for (size_t i = 0; i < n; ++i) {
    contig_genetic_codes_[seq_indices[i]] = tables.contig_tables[i];
    if (std::find(order.begin(), order.end(), tables.contig_tables[i]) ==
        order.end())
      order.push_back(tables.contig_tables[i]);
  }

  struct Restore { // on every exit path
    Impl &im;
    bool pps, pgs;
    ~Restore() {
      im.later_contigs_.clear();
      im.pps_allow_ = pps;
      im.pgs_allow_ = pgs;
    }
  } restore{*this, pps_allow_, pgs_allow_};
  std::vector<GenePrediction> rows;
  std::vector<uint8_t> raw; // per row, once the first batch was streamed
  std::unique_ptr<partial::ContigProcessor> proc;
  bool first = true, streamed = false;
  for (const int table : order) {
    std::vector<size_t> at;
    for (size_t i = 0; i < n; ++i)
      if (tables.contig_tables[i] == table)
        at.push_back(i);
    if (at.empty())
      continue;
    std::vector<std::string> seqs(at.size());
    std::vector<int32_t> idx(at.size());
    for (size_t k = 0; k < at.size(); ++k) {
      seqs[k] = std::move(sequences[at[k]]);
      idx[k] = seq_indices[at[k]];
    }
    if (first) {
      later_contigs_.assign(n_ids, 1);
      for (const int32_t id : idx)
        later_contigs_[id] = 0;
    }
    ensure_table(table);
    std::vector<GenePrediction> part = process_batch(seqs, idx);
    if (first) {
      proc = std::move(partial_proc_);
      if (proc)
        proc->set_contig_tables(contig_genetic_codes_);
      streamed = pp_applied_;
      if (streamed) {
        raw = std::move(pp_raw_);
        raw.resize(part.size(), 0); // (empty: every row is finished)
      }
      rows = std::move(part);
      pps_allow_ = pgs_allow_ = false; // one streamed batch per run
      first = false;
    } else if (proc) {
      std::vector<const std::string *> seq_by_id(n_ids, nullptr);
      for (size_t k = 0; k < idx.size(); ++k)
        seq_by_id[idx[k]] = &seqs[k];
      proc->process(idx, part, seq_by_id);
    } else {
      rows.insert(rows.end(), part.begin(), part.end());
      if (streamed)
        raw.resize(rows.size(), 1);
    }
    for (size_t k = 0; k < at.size(); ++k)
      sequences[at[k]] = std::move(seqs[k]);
  }
  ensure_table(tables.table);
  partial_proc_ = std::move(proc);

  // Stable counting sort on the contig: each contig's rows come from one
  // batch, in that batch's order.
  std::vector<size_t> slot(n_ids + 1, 0);
  for (const auto &g : rows)
    ++slot[g.sequence_id + 1];
  for (size_t i = 0; i < n_ids; ++i)
    slot[i + 1] += slot[i];
  std::vector<GenePrediction> out(rows.size());
  std::vector<uint8_t> out_raw(raw.size());
  for (size_t r = 0; r < rows.size(); ++r) {
    const size_t to = slot[rows[r].sequence_id]++;
    out[to] = rows[r];
    if (streamed)
      out_raw[to] = raw[r];
  }
  if (streamed)
    pp_raw_ = std::move(out_raw);
  return out;
}

std::vector<GenePrediction> InferencePipeline::Impl::predict_clean(
    const std::vector<std::string> &clean_seqs,
    const std::vector<int32_t> &fasta_index, int table) {
  return score_clean(clean_seqs, [&] {
    ensure_table(table);
    contig_genetic_codes_.clear();
    return process_batch(clean_seqs, fasta_index);
  });
}

std::vector<GenePrediction>
InferencePipeline::Impl::predict_clean(std::vector<std::string> &clean_seqs,
                                       const std::vector<int32_t> &fasta_index,
                                       const TableChoice &tables) {
  return score_clean(clean_seqs, [&] {
    return process_by_table(clean_seqs, fasta_index, tables);
  });
}

std::vector<GenePrediction> InferencePipeline::Impl::score_clean(
    const std::vector<std::string> &clean_seqs,
    const std::function<std::vector<GenePrediction>()> &score) {
  adopt_cpu_threads();
  stats_ = Stats{};
  auto t0 = std::chrono::high_resolution_clock::now();
  stats_.num_sequences = clean_seqs.size();
  for (const auto &s : clean_seqs)
    stats_.total_bases += s.size();
  auto preds = score();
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

  // genetic_code file / contig: classify the whole file first, as predict()
  // does (classify_fasta reads and cleans it the same way), then score every
  // batch under its table(s).
  TableChoice tables{resolved_genetic_code_, {}};
  if (config_.genetic_code == kGeneticCodeFile) {
    CHECK_CUDA(cudaSetDevice(config_.device_id));
    tables.table = dgf::classify_fasta(fasta_path).best_table;
  } else if (config_.genetic_code == kGeneticCodeContig) {
    CHECK_CUDA(cudaSetDevice(config_.device_id));
    std::vector<std::string> all;
    FastaReader(fasta_path).for_each([&](const FastaReader::Sequence &rec) {
      all.push_back(rec.clean_sequence());
    });
    tables = classify_tables(all, nullptr);
  }
  size_t n_done = 0; // records of the earlier batches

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

        TableChoice own{tables.table, {}};
        if (!tables.contig_tables.empty())
          own.contig_tables.assign(tables.contig_tables.begin() + n_done,
                                   tables.contig_tables.begin() + n_done +
                                       clean_seqs.size());
        n_done += clean_seqs.size();
        // with mixed tables, ids within the batch: process_by_table keeps
        // arrays up to the largest id, the whole file's so far otherwise
        std::vector<int32_t> ids = seq_indices;
        if (!own.contig_tables.empty())
          std::iota(ids.begin(), ids.end(), 0);
        auto predictions = process_by_table(clean_seqs, ids, own);
        if (!own.contig_tables.empty())
          for (GenePrediction &g : predictions)
            g.sequence_id = seq_indices[g.sequence_id];
        if (!predictions.empty()) {
          callback(predictions);
        }
      },
      sequences_per_batch);

  contig_genetic_codes_ = std::move(tables.contig_tables);
  finish_stats(total_start);
}

} // namespace dgf
