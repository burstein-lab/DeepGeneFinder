// dgf_infer: the driver steps (configuration, engine start-up, the
// single-genome / --manifest / --serve runs, contig sharding, run summary).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "dgf/cuda_utils.hpp"
#include "dgf/env.hpp"
#include "dgf/output_writer.hpp"
#include "dgf/startup_trace.hpp"
#include <cuda_runtime.h>

#include "omp_budget.hpp"
#include "profiling.hpp"

#include "dgf_infer_run.hpp"

namespace dgf_infer {

using dgf::ms_since;
using Writers = std::vector<std::shared_ptr<dgf::OutputWriter>>;

namespace {

// Write one job's predictions to each of its writers and close them.
void write_all(const Writers &writers,
               const std::vector<dgf::GenePrediction> &preds,
               const std::vector<std::string> &sequence_ids) {
  for (const auto &w : writers) {
    w->write(preds, sequence_ids);
    w->close();
  }
}

// --stats: one line per genome, once its files are written. `ms`: from the
// start of its scoring to its files closed.
void print_stats(Ctx &ctx, const GenomeJob &job, size_t contigs, int64_t bp,
                 int table, const std::vector<std::uint8_t> &contig_tables,
                 const std::vector<dgf::GenePrediction> &preds, double ms) {
  size_t partial = 0;
  for (const auto &p : preds)
    partial += p.partial != 0;
  std::lock_guard<std::mutex> lk(ctx.log_mu);
  std::cout << "STATS\tfasta=" << protocol_field(job.fasta)
            << "\toutput=" << protocol_field(job.output)
            << "\tcontigs=" << contigs << "\tbp=" << bp
            << "\tgenetic_code=" << table << "\tgenes=" << preds.size()
            << "\tpartial_genes=" << partial << "\tms=" << ms;
  if (ctx.config.genetic_code == dgf::kGeneticCodeContig) {
    // the contigs scored under each table: 4:7,11:36670
    std::map<int, size_t> n;
    for (const std::uint8_t t : contig_tables)
      ++n[t];
    if (contig_tables.empty() && contigs > 0)
      n[table] = contigs;
    const char *sep = "\tcontig_tables=";
    for (const auto &[t, k] : n) {
      std::cout << sep << t << ":" << k;
      sep = ",";
    }
  }
  std::cout << std::endl;
}

} // namespace

// ---------------------------------------------------------------------------
// RunStats / Ctx

void RunStats::add_partial_pipeline(const dgf::InferencePipeline::Stats &s) {
  std::lock_guard<std::mutex> lk(mu);
  open3_enum_ms += s.partial_open3_enum_ms;
  open3_argmax_ms += s.partial_open3_argmax_ms;
  open3_cands += s.num_open3_candidates;
  open3_rows += s.num_open3_rows;
  stream_contigs += s.partial_stream_contigs;
  stream_cpu_ms += s.partial_stream_cpu_ms;
  stream_join_ms += s.partial_stream_join_ms;
  tail_ms += s.partial_tail_ms;
}

void RunStats::add_pp_stream(const dgf::InferencePipeline::Stats &s) {
  std::lock_guard<std::mutex> lk(mu);
  pps_contigs += s.pp_stream_contigs;
  pps_cpu_ms += s.pp_stream_cpu_ms;
  pps_join_ms += s.pp_stream_join_ms;
  pps_tail_ms += s.pp_tail_ms;
}

void RunStats::add_pp(double ms, const dgf::partial::Stats *st) {
  std::lock_guard<std::mutex> lk(mu);
  pp_ms += ms;
  if (st)
    partial.add(*st);
}

void RunStats::print(bool partial_on) {
  std::fprintf(stderr, "[run] load_ms %.3f\n", load_ms);
  std::fprintf(stderr, "[run] run_ms %.3f\n", run_ms);
  std::fprintf(stderr, "[pp] post_processing_ms %.3f\n", pp_ms);
  if (pps_contigs || pps_tail_ms > 0.0) {
    std::fprintf(stderr, "[pp] stream_worker_ms %.3f\n", pps_cpu_ms);
    std::fprintf(stderr, "[pp] stream_join_ms %.3f\n", pps_join_ms);
    std::fprintf(stderr, "[pp] stream_tail_ms %.3f\n", pps_tail_ms);
    std::fprintf(stderr, "[pp] stream_contigs %zu\n", pps_contigs);
  }
  if (partial_on) {
    std::fprintf(stderr, "[partial] open3_enum_ms %.3f\n", open3_enum_ms);
    std::fprintf(stderr, "[partial] open3_argmax_ms %.3f\n", open3_argmax_ms);
    std::fprintf(stderr, "[partial] stream_worker_ms %.3f\n", stream_cpu_ms);
    std::fprintf(stderr, "[partial] stream_join_ms %.3f\n", stream_join_ms);
    std::fprintf(stderr, "[partial] stream_tail_ms %.3f\n", tail_ms);
    std::fprintf(stderr, "[partial] stream_contigs %zu\n", stream_contigs);
    std::fprintf(stderr,
                 "[partial] counts open3_candidates=%zu open3_rows=%zu\n",
                 open3_cands, open3_rows);
    partial.print(stderr);
  }
}

void Ctx::adopt_pipeline_omp() const {
  if (omp_per_pipeline > 0)
    dgf::omp_adopt(omp_per_pipeline);
}

std::vector<dgf::GenePrediction>
Ctx::post_process(std::vector<dgf::GenePrediction> &preds,
                  const std::vector<std::string> &contigs, int table,
                  const std::vector<std::uint8_t> &contig_tables,
                  const std::vector<std::string> &names, int device) {
  auto t0 = std::chrono::steady_clock::now();
  std::vector<dgf::GenePrediction> out;
  dgf::partial::Stats st;
  if (partial_on)
    out = dgf::partial::run(partial_prep, preds, contigs, table,
                            config.post_process, device, &st,
                            partial_dump.get(), &names, contig_tables);
  else
    out = dgf::apply_post_processing(preds, config.post_process);
  stats.add_pp(ms_since(t0), &st);
  return out;
}

// ---------------------------------------------------------------------------
// Configuration

int resolve_config(Ctx &ctx) {
  dgf::PipelineConfig &config = ctx.config;
  const CliOptions &cli = ctx.cli;
  // The engine sidecar's records (threshold, length bins, re-ranker, ...).
  dgf::PipelineConfig loaded_config;
  try {
    loaded_config =
        dgf::PipelineConfig::from_engine(ctx.model_path, &ctx.json_loaded);
  } catch (const std::exception &e) { // a malformed sidecar
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }

  // Sidecar records under the command line: explicit flag > sidecar > default.
  config.merge_sidecar(loaded_config, ctx.json_loaded, sidecar_overrides(cli));

  // An explicit -t selects the scalar gate: it implies --no-length-threshold
  // unless --length-threshold is also given (then the two conflict below).
  if (cli.threshold_explicit && !cli.length_threshold_explicit)
    config.post_process.length_threshold_enabled = false;

  if (cli.length_bins_explicit && !config.post_process.length_threshold_enabled)
    std::cerr << "Warning: --length-bins is ignored: length thresholds are off "
              << (cli.threshold_explicit ? "(-t selects the scalar threshold)"
                                         : "(--no-length-threshold)")
              << std::endl;

  // Score gate: the length bins (default) replace the scalar gate; the two
  // never stack.
  if (config.post_process.length_threshold_enabled) {
    if (cli.threshold_explicit) {
      std::cerr << "Error: -t/--threshold and --length-threshold are "
                   "mutually exclusive\n";
      return 1;
    }
    config.score_threshold = 0.0f;
  }

  if (!ctx.json_loaded && !cli.quiet)
    std::cerr << "Warning: cannot read the engine sidecar " << ctx.model_path
              << " (missing or unreadable)\n"
              << std::endl;
  return -1;
}

int check_formats(const Ctx &ctx) {
  // Validate the output format(s) now, before any model is loaded, so an
  // unknown -f, or Parquet in a build without it, fails before the engines
  // are up (or the genome is scored). In --manifest mode
  // each job picks its own format from its file extension unless --format is
  // specified.
  auto check_parquet = [](dgf::OutputFormat fmt) {
#ifndef DGF_WITH_PARQUET
    if (fmt == dgf::OutputFormat::PARQUET)
      throw std::runtime_error("Parquet output is not available in this "
                               "build (configure with -DDGF_WITH_PARQUET=ON)");
#else
    std::string why; // (loads the Parquet plugin: only for Parquet outputs)
    if (fmt == dgf::OutputFormat::PARQUET && !dgf::parquet_available(&why))
      throw std::runtime_error("Parquet output: " + why);
#endif
    (void)fmt;
  };
  auto check_format = [&](const std::string &output_path) {
    check_parquet(ctx.format_of(output_path));
  };
  try {
    for (const dgf::OutputFormat extra : ctx.cli.extra_formats)
      check_parquet(extra);
    if (ctx.cli.serve_mode) {
      if (ctx.cli.output_format_str != "auto")
        check_format("");
    } else {
      // (the output directories too, so a bad path fails before the engines
      // load; a --serve job gets its own before it is scored)
      for (const auto &job : ctx.jobs) {
        check_format(job.output);
        check_extra_paths(job.output, ctx.cli);
        ensure_output_dir(job.output);
      }
    }
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }

  if (const std::string why = ctx.config.validation_error(); !why.empty()) {
    std::cerr << "Error: invalid configuration: " << why << std::endl;
    return 1;
  }
  return -1;
}

int setup_partial(Ctx &ctx) {
  // --partial-genes: load + validate the assets against the engine
  // configuration the bundle was fitted under, and turn on the pipeline's
  // 3'-open path.
  CliOptions &cli = ctx.cli;
  ctx.partial_on = cli.partial_method == dgf::PartialGenesMethod::On;
  if (!ctx.partial_on) // (partial-gene options without it: parse_args)
    return -1;
  try {
    const bool assets_from_cli = !cli.partial_assets.empty();
    ctx.partial_prep =
        dgf::partial::prepare(ctx.config, ctx.model_path, cli.partial_assets,
                              !assets_from_cli, cli.partial_params);
    cli.partial_assets = ctx.partial_prep.assets_dir;
    if (!cli.dump_raw_path.empty() && (cli.serve_mode || ctx.jobs.size() != 1))
      throw std::invalid_argument("--partial-dump supports one input FASTA");
  } catch (const std::invalid_argument &e) {
    if (!cli.partial_by_default) {
      std::cerr << "Error: " << e.what() << std::endl;
      return 1;
    }
    std::cerr << "Warning: partial genes are off, complete genes only "
                 "(--no-partial-genes: without this warning): "
              << e.what() << std::endl;
    ctx.partial_on = false;
    ctx.partial_prep = {};
    return -1;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }
  ctx.config.set_partial_genes(cli.partial_method);
  ctx.config.partial_open3_backend = ctx.partial_prep.params.open3_backend;
  if (!cli.dump_raw_path.empty()) {
    try {
      ctx.partial_dump = std::make_unique<dgf::partial::DumpWriter>(
          cli.dump_raw_path, cli.dump_level, ctx.partial_prep.bundle->sha256,
          ctx.jobs[0].fasta);
    } catch (const std::exception &e) {
      std::cerr << "Error: " << e.what() << std::endl;
      return 1;
    }
  }
  return -1;
}

void print_banner(const Ctx &ctx) {
  const dgf::PipelineConfig &config = ctx.config;
  const CliOptions &cli = ctx.cli;
  if (cli.quiet)
    return;
  std::cout << "DeepGeneFinder C++/CUDA Inference Engine\n"
            << "=========================================\n\n"
            << "Model:  " << ctx.model_path
            << (ctx.json_loaded ? " (config loaded)" : "") << "\n"
            << "Genomes: " << ctx.jobs.size()
            << (cli.manifest_path.empty() ? " (single)" : " (manifest)") << "\n"
            << "\n"
            << "Configuration:\n";
  std::cout << "  Score threshold: " << config.score_threshold << "\n"
            << "  Min ORF length:  " << config.min_orf_len << "\n"
            << "  Max ORF length:  " << config.max_orf_len << "\n"
            << "  CUDA device:     " << config.device_id << "\n";
  if (ctx.partial_on)
    std::cout << "  Partial genes:   ENABLED (assets " << cli.partial_assets
              << ")\n";
  if (config.post_process.length_threshold_enabled) {
    std::cout << "  Length threshold: ENABLED ("
              << config.post_process.length_threshold_bins.size() << " bins)\n";
  }
  if (config.post_process.wis_enabled) {
    std::cout << "  WIS:             ENABLED (budget="
              << config.post_process.wis_overlap_budget
              << ", weight=" << config.post_process.wis_weight_fn << ", "
              << (config.post_process.wis_cross_strand ? "cross-strand"
                                                       : "per-strand")
              << ")\n";
  }
  std::cout << std::endl;
}

// ---------------------------------------------------------------------------
// Engine start-up

void build_pipelines(Ctx &ctx, std::future<FastaInput> &fasta0) {
  const dgf::PipelineConfig &config = ctx.config;
  CliOptions &cli = ctx.cli;
  auto &pipelines = ctx.pipelines;
  auto &pipe_dev = ctx.pipe_dev;
  const auto load_start = std::chrono::steady_clock::now();
  // N pipelines (each its own TRT contexts, CUDA streams
  // and device buffers) on N host threads pulling jobs
  // from a shared counter. n_pipelines == 1 is the serial path.
  // Per-GPU sizing. The sidecar's optional "tuned" block (written for this
  // GPU by the engine tuner) holds the measured best pipeline
  // count and per-pipeline peak VRAM; --pipelines auto honours it but never
  // exceeds what fits in the device's *current* free memory.
  if (cli.devices.empty())
    cli.devices.push_back(config.device_id);
  const int tuned_pipes = config.tuned_pipelines;
  const double tuned_peak_mb = config.tuned_peak_vram_mb;
  for (int dev : cli.devices) {
    int want = cli.n_pipelines;
    // The first pipeline is built before the auto sizing so its encoder
    // worker memory (lazily allocated on the first packed unit, so not in
    // a tuned peak measured on whole genomes) can be added per pipeline.
    size_t free_b = 0, total_b = 0;
    if (want == 0) {
      CHECK_CUDA(cudaSetDevice(dev));
      CHECK_CUDA(cudaMemGetInfo(&free_b, &total_b));
    }
    dgf::PipelineConfig c0 = config;
    c0.device_id = dev;
    dgf::trace_mark("pipeline_ctor_begin");
    auto first = std::make_unique<dgf::InferencePipeline>(c0);
    dgf::trace_mark("pipeline_ctor_end");
    first->warmup();
    dgf::trace_mark("warmup_end");
    // Input known before the run (prefetched FASTA): size the pipeline's
    // buffers for it now, outside the timed run (the warm-up is one tile).
    // --pipelines auto with one genome that will not be sharded (one
    // contig, or one holding more than half the bases): one pipeline, as
    // the run would use (the extra ones were built and left idle).
    if (fasta0.valid() && pipelines.empty()) {
      ctx.inputs.resize(1);
      FastaInput &pre0 = ctx.inputs[0].emplace(fasta0.get());
      dgf::trace_mark("prefetch_joined");
      // --genetic-code file: classify it now too (same classifier, same
      // contigs -> the table the run would pick; the ORF finder is rebuilt
      // for it here instead of in the run).
      first->preclassify(pre0);
      dgf::trace_mark("preclassify_end");
      size_t total = 0, largest = 0;
      for (const auto &c : pre0.clean) {
        total += c.size();
        largest = std::max(largest, c.size());
      }
      const bool may_shard = want == 0 && cli.shard_mode == 0 &&
                             ctx.jobs.size() == 1 && pre0.clean.size() >= 2 &&
                             2 * largest <= total;
      if (!may_shard) {
        first->presize(pre0.clean);
        dgf::trace_mark("presize_end");
        if (want == 0)
          want = 1;
      }
    }
    if (want == 0) {
      const double enc_mb = first->encoder_worker_bytes() / 1048576.0;
      const double per_mb = tuned_peak_mb + enc_mb;
      const double free_mb = free_b / 1048576.0 - 512.0; // headroom
      const int fit = std::max(1, static_cast<int>(free_mb / per_mb));
      want = std::min(tuned_pipes > 0 ? tuned_pipes : 2, fit);
      if (!cli.quiet)
        std::cout << "\n  device " << dev << ": " << (free_b >> 20)
                  << " MiB free, " << fit << " pipeline(s) fit ("
                  << static_cast<int>(per_mb) << " MiB each incl. "
                  << static_cast<int>(enc_mb) << " MiB encoder workers) -> "
                  << want << (tuned_pipes > 0 ? " (tuned)" : " (default)");
    }
    pipelines.push_back(std::move(first));
    pipe_dev.push_back(dev);
    for (int pi = 1; pi < want; ++pi) {
      dgf::PipelineConfig c = config;
      c.device_id = dev;
      pipelines.push_back(std::make_unique<dgf::InferencePipeline>(c));
      pipelines.back()->warmup();
      pipe_dev.push_back(dev);
    }
  }
  // Never more pipelines than genomes - unless contigs will be sharded
  // over them (--shard-contigs on, or auto with fewer genomes than
  // pipelines).
  ctx.will_shard =
      !cli.serve_mode &&
      (cli.shard_mode == 1 ||
       (cli.shard_mode == 0 && ctx.jobs.size() < pipelines.size()));
  while (!ctx.will_shard && !cli.serve_mode &&
         pipelines.size() > std::max<size_t>(1, ctx.jobs.size())) {
    pipelines.pop_back();
    pipe_dev.pop_back();
  }
  cli.n_pipelines = static_cast<int>(pipelines.size());
  // Encoder streams (PipelineConfig::sp_encoder_streams, 0 = default 4):
  // the extra encoder contexts hold user-managed activation memory sized
  // for <= 64 kb windows (counted by the --pipelines auto sizing above), so
  // concurrent pipelines keep them.
  // Concurrent pipelines each run their own OpenMP teams (encoder, argmax,
  // async 3'-open enum / argmax, partial-gene passes). Without a cap every
  // one of them spawns a full machine-wide team -> N x oversubscription.
  // Pipeline host threads therefore get max_threads / N (set per thread: the
  // OpenMP nthreads ICV is thread-local; the pipeline forwards it to its
  // helpers).
  if (cli.n_pipelines > 1)
    ctx.omp_per_pipeline = std::max(1, dgf::omp_budget() / cli.n_pipelines);

  ctx.stats.load_ms = ms_since(load_start);
  if (!cli.quiet) {
    std::cout << " done (" << ctx.stats.load_ms << " ms, " << cli.n_pipelines
              << " pipeline(s))\n"
              << std::endl;
  }
}

// ---------------------------------------------------------------------------
// --serve. Engines stay loaded; jobs ("<fasta> <output>" per line) are read
// from stdin as they arrive and handed to the pipelines through a blocking
// queue. Each finished job prints one line to stdout:
// "DONE\t<output>\t<n_genes>\t<ms>" or "ERROR\t<output>\t<msg>". EOF on stdin
// drains the queue and exits.

int run_serve(Ctx &ctx) {
  std::deque<GenomeJob> q;
  std::mutex qmu;
  std::condition_variable qcv;
  bool closed = false;
  auto close_queue = [&] {
    {
      std::lock_guard<std::mutex> lk(qmu);
      closed = true;
    }
    qcv.notify_all();
  };
  auto serve_worker = [&](int pi) {
    // A failure here must not escape the thread (std::terminate): the
    // worker then answers each job it takes with ERROR.
    std::string dev_err;
    try {
      CHECK_CUDA(cudaSetDevice(ctx.pipe_dev[pi]));
    } catch (const std::exception &e) {
      dev_err = e.what();
    }
    ctx.adopt_pipeline_omp();
    dgf::InferencePipeline &pipeline = *ctx.pipelines[pi];
    for (;;) {
      GenomeJob job;
      {
        std::unique_lock<std::mutex> lk(qmu);
        qcv.wait(lk, [&] { return closed || !q.empty(); });
        if (q.empty())
          return;
        job = std::move(q.front());
        q.pop_front();
      }
      auto t0 = std::chrono::steady_clock::now();
      try {
        if (!dev_err.empty())
          throw std::runtime_error(dev_err);
        const dgf::OutputFormat fmt = ctx.format_of(job.output);
        // an output directory that cannot be created fails the job before
        // the genome is scored (make_writers would only find out after)
        check_extra_paths(job.output, ctx.cli);
        ensure_output_dir(job.output);
        // the per-gene FASTA writers take the cleaned contigs of the run
        pipeline.set_keep_clean_sequences(writes_gene_fasta(fmt, ctx.cli));
        auto preds =
            pipeline.predict(job.fasta, /*apply_post_processing=*/false);
        const size_t n_contigs = pipeline.stats().num_sequences;
        const int64_t n_bp = pipeline.stats().total_bases;
        auto sequence_ids = pipeline.sequence_names();
        std::vector<std::string> contigs = pipeline.take_clean_sequences();
        if (ctx.partial_on) {
          ctx.stats.add_partial_pipeline(pipeline.stats());
          preds = ctx.post_process(
              preds, contigs, pipeline.resolved_genetic_code(),
              pipeline.contig_genetic_codes(), sequence_ids, ctx.pipe_dev[pi]);
        } else if (ctx.config.post_process.any_enabled())
          preds = ctx.post_process(preds, {}, 0, {}, {}, -1);
        write_all(make_writers(job.output, fmt, ctx.cli, ctx.partial_on,
                               pipeline.resolved_genetic_code(),
                               pipeline.contig_genetic_codes(),
                               [&] { return std::move(contigs); }),
                  preds, sequence_ids);
        ctx.stats.predictions += preds.size();
        const double ms = ms_since(t0);
        if (ctx.cli.stats)
          print_stats(ctx, job, n_contigs, n_bp,
                      pipeline.resolved_genetic_code(),
                      pipeline.contig_genetic_codes(), preds, ms);
        std::lock_guard<std::mutex> lk(ctx.log_mu);
        std::cout << "DONE\t" << protocol_field(job.output) << "\t"
                  << preds.size() << "\t" << ms << std::endl;
      } catch (const std::exception &e) {
        std::lock_guard<std::mutex> lk(ctx.log_mu);
        std::cout << "ERROR\t" << protocol_field(job.output) << "\t"
                  << protocol_field(e.what()) << std::endl;
      }
    }
  };
  // a failed std::thread: close the queue and join the others
  JoinOnExit workers(close_queue);
  for (int pi = 0; pi < ctx.cli.n_pipelines; ++pi)
    workers.threads.emplace_back(serve_worker, pi);
  std::cerr << "[serve] ready: " << ctx.cli.n_pipelines
            << " pipeline(s); send '<fasta> <output>' lines on stdin"
            << std::endl;
  std::string line;
  while (std::getline(std::cin, line)) {
    auto first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos || line[first] == '#')
      continue;
    GenomeJob job;
    if (!split_job_line(line, job)) {
      std::lock_guard<std::mutex> lk(ctx.log_mu);
      std::cout << "ERROR\t-\texpected '<fasta>\\t<output>': "
                << protocol_field(line) << std::endl;
      continue;
    }
    {
      std::lock_guard<std::mutex> lk(qmu);
      q.push_back(std::move(job));
    }
    qcv.notify_one();
  }
  close_queue();
  workers.join();
  std::cerr << "[serve] stdin closed; " << ctx.stats.predictions.load()
            << " predictions written" << std::endl;
  return 0;
}

// ---------------------------------------------------------------------------
// Jobs over the pipelines

namespace {

// One pipeline's share of the jobs: it takes the next job from `next_job`
// until none is left. One post-processing worker per pipeline: WIS + write of
// genome N overlaps this pipeline's GPU work on genome N+1.
void run_worker(Ctx &ctx, dgf::InferencePipeline &pipeline,
                std::atomic<size_t> &next_job) {
  const dgf::PipelineConfig &config = ctx.config;
  const CliOptions &cli = ctx.cli;
  const auto &jobs = ctx.jobs;
  dgf::PostProcessWorker worker;
  // (partial genes always submit its step to the worker;
  // check_engine_config has already refused --partial-genes without WIS /
  // thresholds)
  if (config.post_process.any_enabled() || ctx.partial_on)
    worker.start();
  // --partial-genes: stream the per-contig work during scoring (finished by
  // the post-processing worker); --partial-param stream=0 turns it off.
  if (ctx.partial_on && ctx.partial_prep.params.stream)
    pipeline.set_partial_stream(
        ctx.partial_prep.bundle.get(), ctx.partial_prep.params,
        config.post_process, ctx.partial_dump ? ctx.partial_dump->level() : -1);
  // Without --partial-genes: stream the per-stop argmax + WIS + length
  // thresholds per contig during scoring (DGF_PP_STREAM=0 turns it off;
  // DGF_PP_STREAM_THREADS = worker OpenMP threads, default 8 so the worker
  // keeps up with the fastest presets' scoring, capped by the pipeline's
  // budget).
  const bool pps_on = !ctx.partial_on && config.post_process.any_enabled() &&
                      !dgf::env_off("DGF_PP_STREAM");
  const int pps_threads =
      std::max<int>(1, dgf::env_int64("DGF_PP_STREAM_THREADS", 8, 0, 4096));
  if (pps_on)
    pipeline.set_pp_stream(true, config.post_process, pps_threads);
  for (size_t gi; (gi = next_job.fetch_add(1)) < jobs.size();) {
    const auto &job = jobs[gi];
    const auto t0 = std::chrono::steady_clock::now();
    if (!cli.quiet) {
      std::lock_guard<std::mutex> lk(ctx.log_mu);
      if (jobs.size() > 1) {
        std::cout << "[" << (gi + 1) << "/" << jobs.size() << "] " << job.fasta
                  << " -> " << job.output << std::endl;
      } else {
        std::cout << "Input:  " << job.fasta << "\n"
                  << "Output: " << job.output << "\n"
                  << std::endl;
        std::cout << "Running inference..." << std::flush;
      }
    }
    const dgf::OutputFormat fmt = ctx.format_of(job.output);
    // the per-gene FASTA writers take the cleaned contigs of the run
    pipeline.set_keep_clean_sequences(writes_gene_fasta(fmt, cli));
    // an input read ahead (prefetched, or read for the shard decision)
    auto predictions =
        gi < ctx.inputs.size() && ctx.inputs[gi]
            ? pipeline.predict(std::move(*ctx.inputs[gi]),
                               /*apply_post_processing=*/false)
            : pipeline.predict(job.fasta, /*apply_post_processing=*/false);
    if (gi < ctx.inputs.size())
      ctx.inputs[gi].reset();
    const size_t n_contigs = pipeline.stats().num_sequences;
    const int64_t n_bp = pipeline.stats().total_bases;
    std::vector<uint8_t> pp_raw;
    const bool pp_done = pipeline.take_pp_streamed(pp_raw);
    if (pp_done)
      ctx.stats.add_pp_stream(pipeline.stats());
    auto sequence_ids = pipeline.sequence_names();
    // the cleaned contigs (--partial-genes: sequence features; per-gene
    // FASTA output) + table
    auto contigs = std::make_shared<std::vector<std::string>>(
        pipeline.take_clean_sequences());
    const int table = pipeline.resolved_genetic_code();
    const std::vector<std::uint8_t> tables = pipeline.contig_genetic_codes();
    std::shared_ptr<dgf::partial::ContigProcessor> partial_proc;
    if (ctx.partial_on) {
      ctx.stats.add_partial_pipeline(pipeline.stats());
      partial_proc = pipeline.take_partial_processor();
    }

    if (jobs.size() == 1 && !cli.quiet)
      std::cout << " done\n" << std::endl;

    const auto post_cfg = config.post_process;
    // Without partial genes, or with the streamed partial-gene processor,
    // nothing else needs the cleaned contigs: the per-gene FASTA writers
    // take them over.
    auto writers =
        make_writers(job.output, fmt, cli, ctx.partial_on, table, tables, [&] {
          return !ctx.partial_on || partial_proc ? std::move(*contigs)
                                                 : *contigs;
        });
    auto names_for_partial =
        ctx.partial_on ? sequence_ids : std::vector<std::string>{};
    auto write = [writers = std::move(writers),
                  sequence_ids = std::move(sequence_ids), &ctx, job, t0,
                  n_contigs, n_bp, table,
                  tables](std::vector<dgf::GenePrediction> &preds) {
      ctx.stats.predictions += preds.size();
      write_all(writers, preds, sequence_ids);
      if (ctx.cli.stats)
        print_stats(ctx, job, n_contigs, n_bp, table, tables, preds,
                    ms_since(t0));
    };
    if (ctx.partial_on && partial_proc)
      worker.submit(
          std::move(predictions),
          [&ctx, partial_proc](std::vector<dgf::GenePrediction> &) {
            auto t0 = std::chrono::steady_clock::now();
            dgf::partial::Stats st;
            auto out = partial_proc->finish(ctx.partial_dump.get(), &st);
            ctx.stats.add_pp(ms_since(t0), &st);
            return out;
          },
          std::move(write));
    else if (ctx.partial_on)
      worker.submit(
          std::move(predictions),
          [&ctx, contigs, table, tables, names = std::move(names_for_partial),
           dev = pipeline.config().device_id](
              std::vector<dgf::GenePrediction> &p) {
            return ctx.post_process(p, *contigs, table, tables, names, dev);
          },
          std::move(write));
    else if (pp_done) // streamed: finish the re-ranked tail's rows
      worker.submit(
          std::move(predictions),
          [&ctx, post_cfg,
           raw = std::move(pp_raw)](std::vector<dgf::GenePrediction> &p) {
            auto t0 = std::chrono::steady_clock::now();
            auto out = dgf::finish_post_processing(std::move(p), raw, post_cfg);
            ctx.stats.add_pp(ms_since(t0));
            return out;
          },
          std::move(write));
    else if (post_cfg.any_enabled())
      worker.submit(
          std::move(predictions),
          [&ctx](std::vector<dgf::GenePrediction> &p) {
            return ctx.post_process(p, {}, 0, {}, {}, -1);
          },
          std::move(write));
    else
      write(predictions);

    if (cli.verbose) {
      std::lock_guard<std::mutex> lk(ctx.log_mu);
      pipeline.stats().print();
    }
  }
  if (config.post_process.any_enabled()) {
    worker.drain();
    worker.stop();
  }
  if (ctx.partial_on)
    pipeline.set_partial_stream(nullptr, ctx.partial_prep.params,
                                config.post_process, -1);
  if (pps_on)
    pipeline.set_pp_stream(false, config.post_process, pps_threads);
}

// Whether a genome's contigs are worth sharding: >= 2 contigs and none
// holding more than half the bases (a 1-contig genome cannot be split; it
// takes the normal single-pipeline path - the shard path's extra main-thread
// read/clean/classify only costs time there). `prefetched`: measure the
// cleaned contigs, else the raw records (newlines included).
bool shardable(const FastaInput &in, bool prefetched) {
  size_t total = 0, largest = 0;
  for (size_t i = 0; i < in.clean.size(); ++i) {
    const size_t n =
        prefetched ? in.clean[i].size() : in.sequences[i].data.size();
    total += n;
    largest = std::max(largest, n);
  }
  return in.clean.size() >= 2 && 2 * largest <= total;
}

// The shards' rows in one vector, ordered as a std::stable_sort on the
// sequence id orders their concatenation (part 0 first): a counting sort over
// the ids [0, n_ids), one thread per part counting and then scattering its rows
// (a part's rows of an id go after those of the earlier parts), the output
// allocated meanwhile (`out`: an allocation made earlier, resized to fit;
// usually a shrink). Parallel because a serial stable_sort is slow on
// millions of rows.
std::vector<dgf::GenePrediction>
merge_by_sequence(std::vector<std::vector<dgf::GenePrediction>> &&parts,
                  size_t n_ids, std::vector<dgf::GenePrediction> &&out) {
  const size_t P = parts.size();
  size_t total = 0;
  for (const auto &p : parts)
    total += p.size();
  if (P == 1 || total == 0) {
    out.clear();
    for (auto &p : parts)
      if (out.empty())
        out = std::move(p);
    return out;
  }
  // cnt[k][s]: part k's rows of id s, then the output slot of its next one
  std::vector<std::vector<size_t>> cnt(P);
  std::atomic<bool> out_of_range{false};
  // fn(k) on one thread per part (+ the allocation on one more); a failure
  // is rethrown after the join
  FirstError err;
  auto per_part = [&](auto &&fn, bool alloc) {
    JoinOnExit join;
    auto guarded = [&err](auto &&f) {
      try {
        f();
      } catch (...) {
        err.capture();
      }
    };
    if (alloc)
      join.threads.emplace_back([&] { guarded([&] { out.resize(total); }); });
    for (size_t k = 0; k < P; ++k)
      join.threads.emplace_back([&, k] { guarded([&] { fn(k); }); });
    join.join();
    err.rethrow();
  };
  per_part(
      [&](size_t k) {
        cnt[k].assign(n_ids, 0);
        for (const auto &g : parts[k]) {
          if (g.sequence_id < 0 ||
              static_cast<size_t>(g.sequence_id) >= n_ids) {
            out_of_range = true;
            return;
          }
          ++cnt[k][static_cast<size_t>(g.sequence_id)];
        }
      },
      true);
  if (out_of_range) { // (not emitted by a pipeline) the plain stable sort
    out.clear();
    for (auto &p : parts)
      out.insert(out.end(), p.begin(), p.end());
    std::stable_sort(
        out.begin(), out.end(),
        [](const dgf::GenePrediction &a, const dgf::GenePrediction &b) {
          return a.sequence_id < b.sequence_id;
        });
    return out;
  }
  size_t at = 0;
  for (size_t s = 0; s < n_ids; ++s)
    for (size_t k = 0; k < P; ++k) {
      const size_t n = cnt[k][s];
      cnt[k][s] = at;
      at += n;
    }
  per_part(
      [&](size_t k) {
        std::vector<size_t> &slot = cnt[k];
        for (const auto &g : parts[k])
          out[slot[static_cast<size_t>(g.sequence_id)]++] = g;
        std::vector<dgf::GenePrediction>().swap(parts[k]);
      },
      false);
  return out;
}

} // namespace

void run_jobs(Ctx &ctx) {
  const auto &jobs = ctx.jobs;
  if (jobs.empty())
    return;
  std::atomic<size_t> next_job{0};
  if (ctx.cli.n_pipelines == 1 || jobs.size() == 1) {
    CHECK_CUDA(cudaSetDevice(ctx.pipe_dev[0]));
    run_worker(ctx, *ctx.pipelines[0], next_job);
    return;
  }
  // An exception in a worker (e.g. CUDA OOM) must not std::terminate the
  // process: stop handing out jobs, join, and rethrow the first error. A
  // failed std::thread: no further jobs are taken, the running pipelines
  // finish theirs and are joined, then the error propagates.
  FirstError err;
  JoinOnExit join_pipelines([&, n_jobs = jobs.size()] { next_job = n_jobs; });
  for (int pi = 0; pi < ctx.cli.n_pipelines; ++pi)
    join_pipelines.threads.emplace_back([&, pi] {
      try {
        CHECK_CUDA(cudaSetDevice(ctx.pipe_dev[pi])); // device is per thread
        ctx.adopt_pipeline_omp();
        run_worker(ctx, *ctx.pipelines[pi], next_job);
      } catch (...) {
        next_job = jobs.size();
        err.capture();
      }
    });
  join_pipelines.join();
  err.rethrow();
}

// ---------------------------------------------------------------------------
// Contig sharding. When a run has fewer genomes than pipelines (e.g. one large
// multi-contig FASTA), each genome's contigs are spread over all pipelines:
// read + clean once, genome-wide codon-table classification once, contigs
// assigned largest-first to the least-loaded shard (one per ~8 Mbp, capped at
// 16, but at least one per pipeline) that the pipelines take from a queue,
// the shards' raw predictions merged by sequence id (stable), then
// post-processing and writing on the merged set -> identical to an unsharded
// run.

void shard_plan(Ctx &ctx) {
  // Each input is read once: the decision's input is the run's (a job left to
  // the pipelines keeps it; with --shard-contigs auto there are fewer jobs
  // than pipelines, so at most as many genomes are held as the pipelines then
  // read at once).
  std::vector<GenomeJob> plain;
  std::vector<std::optional<FastaInput>> plain_inputs;
  for (size_t gi = 0; gi < ctx.jobs.size(); ++gi) {
    const bool prefetched = gi < ctx.inputs.size() && ctx.inputs[gi];
    FastaInput in =
        prefetched
            ? std::move(*ctx.inputs[gi])
            : dgf::InferencePipeline::load_fasta_input(ctx.jobs[gi].fasta);
    if (prefetched)
      ctx.inputs[gi].reset();
    if (ctx.cli.shard_mode != 1 && !shardable(in, prefetched)) {
      plain.push_back(ctx.jobs[gi]);
      plain_inputs.emplace_back(std::move(in));
      continue;
    }
    if (!ctx.cli.quiet && ctx.jobs.size() > 1)
      std::cout << "[" << (gi + 1) << "/" << ctx.jobs.size() << "] "
                << ctx.jobs[gi].fasta << " -> " << ctx.jobs[gi].output
                << " (sharded)" << std::endl;
    run_sharded(ctx, gi, std::move(in));
  }
  ctx.jobs = std::move(plain);
  ctx.inputs = std::move(plain_inputs);
}

void run_sharded(Ctx &ctx, size_t gi, FastaInput &&input) {
  const CliOptions &cli = ctx.cli;
  auto &pipelines = ctx.pipelines;
  const auto &job = ctx.jobs[gi];
  auto t0 = std::chrono::steady_clock::now();
  std::vector<std::string> names, clean;
  std::vector<int32_t> fidx;
  dgf::TableChoice tables{0, {}}; // classified during start-up (preclassify)
  size_t n_records = 0;
  {
    // the cleaned contigs; the raw records are released here
    FastaInput in = std::move(input);
    tables = {in.table, std::move(in.contig_tables)};
    n_records = in.num_records;
    names = std::move(in.names);
    clean = std::move(in.clean);
    fidx = std::move(in.indices);
  }
  CHECK_CUDA(cudaSetDevice(ctx.pipe_dev[0]));
  if (tables.table <= 0)
    tables = pipelines[0]->classify_tables(clean);
  const int table = tables.table;
  // More shards than pipelines, handed out from a queue: the pipelines'
  // front ends (2-bit encode, ORF scan, canonical sort: CPU + small GPU
  // work) then overlap other pipelines' scoring instead of all running
  // before the GPU has anything to score. One shard per ~8 Mbp, capped at
  // 16, but at least one per pipeline and at most one per contig. Contigs go
  // largest-first onto the least-loaded shard.
  const int K = std::min<int>(cli.n_pipelines, (int)clean.size());
  size_t total_bp = 0;
  for (const auto &c : clean)
    total_bp += c.size();
  constexpr size_t kMinShardBp = size_t(8) << 20;
  constexpr int kMaxShards = 16;
  const int M = std::min<int>(
      (int)clean.size(),
      std::max<int>(K, std::min<size_t>(kMaxShards, total_bp / kMinShardBp)));
  std::vector<size_t> ord(clean.size());
  for (size_t i = 0; i < ord.size(); ++i)
    ord[i] = i;
  std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
    return clean[a].size() != clean[b].size()
               ? clean[a].size() > clean[b].size()
               : a < b;
  });
  std::vector<std::vector<size_t>> shard(M);
  std::vector<size_t> load(M, 0);
  for (size_t i : ord) {
    int k = (int)(std::min_element(load.begin(), load.end()) - load.begin());
    shard[k].push_back(i);
    load[k] += clean[i].size();
  }
  for (auto &sh : shard)
    std::sort(sh.begin(), sh.end()); // FASTA order within a shard
  std::vector<std::vector<dgf::GenePrediction>> part(M);
  std::vector<dgf::InferencePipeline::Stats> shard_stats(M);
  // The merged rows' vector is allocated (value-initialisation touches every
  // page) while the last shards still run, sized from the rows
  // of the first half of the shards (+1/8; merge_by_sequence resizes it).
  std::mutex done_mu;
  size_t n_done = 0, rows_done = 0;
  std::future<std::vector<dgf::GenePrediction>> merged_early;
  auto shard_done = [&](size_t rows) {
    std::lock_guard<std::mutex> lk(done_mu);
    rows_done += rows;
    if (++n_done != static_cast<size_t>(M + 1) / 2 || M < 2)
      return;
    const size_t est = rows_done * M / n_done;
    merged_early = std::async(std::launch::async, [n = est + est / 8] {
      return std::vector<dgf::GenePrediction>(n);
    });
  };
  FirstError err;
  std::atomic<int> next{0};
  {
    // a failed std::thread joins the shards already running, then throws
    JoinOnExit shards([&] { next = M; });
    for (int k = 0; k < K; ++k)
      shards.threads.emplace_back([&, k] {
        try {
          CHECK_CUDA(cudaSetDevice(ctx.pipe_dev[k]));
          ctx.adopt_pipeline_omp();
          for (int m; (m = next++) < M;) {
            std::vector<std::string> cs;
            std::vector<int32_t> ix;
            dgf::TableChoice own{table, {}};
            for (size_t i : shard[m]) {
              if (!tables.contig_tables.empty())
                own.contig_tables.push_back(tables.contig_tables[i]);
              cs.push_back(std::move(clean[i]));
              ix.push_back(fidx[i]);
            }
            part[m] = pipelines[k]->predict_clean(cs, ix, own);
            shard_stats[m] = pipelines[k]->stats();
            for (size_t j = 0; j < shard[m].size(); ++j) // keep for writers
              clean[shard[m][j]] = std::move(cs[j]);
            shard_done(part[m].size());
          }
        } catch (...) {
          next = M;
          err.capture();
        }
      });
    shards.join();
  }
  std::vector<dgf::GenePrediction> merged;
  if (merged_early.valid()) {
    try {
      merged = merged_early.get();
    } catch (...) { // (allocated again in the merge)
    }
  }
  err.rethrow();
  size_t orfs_scored = 0;
  for (const auto &st : shard_stats) {
    if (ctx.partial_on)
      ctx.stats.add_partial_pipeline(st);
    orfs_scored += st.num_orfs_scored;
  }
  // A pipeline emits predictions grouped by sequence (FASTA order) with a
  // deterministic within-sequence order that depends only on that
  // sequence; a stable sort of the shards' rows on the sequence id alone
  // therefore reproduces the unsharded order exactly.
  std::vector<dgf::GenePrediction> predictions =
      merge_by_sequence(std::move(part), names.size(), std::move(merged));
  const double ms = ms_since(t0);
  if (cli.verbose) {
    size_t bases = 0;
    for (const auto &c : clean)
      bases += c.size();
    std::cout << "=== Pipeline Statistics (contigs sharded over " << K
              << " pipelines) ===\n"
              << "Sequences processed: " << clean.size() << "\n"
              << "Total bases: " << bases << "\n"
              << "ORFs scored: " << orfs_scored << "\n"
              << "Predictions: " << predictions.size() << "\n"
              << "Total time: " << ms << " ms\n";
  }
  // post-processing + writing on the merged set (same as run_worker)
  const dgf::OutputFormat fmt = ctx.format_of(job.output);
  const bool want_fasta = writes_gene_fasta(fmt, cli);
  std::vector<std::string>
      partial_contigs; // by FASTA index (partial-gene features)
  // (`clean` is not used below: move it into the last owner)
  if (ctx.partial_on) {
    partial_contigs.resize(clean.size());
    for (size_t i = 0; i < clean.size(); ++i)
      partial_contigs[fidx[i]] = want_fasta ? clean[i] : std::move(clean[i]);
  }
  std::vector<std::uint8_t> by_id(tables.contig_tables.size()); // FASTA index
  for (size_t i = 0; i < by_id.size(); ++i)
    by_id[fidx[i]] = tables.contig_tables[i];
  const Writers writers =
      make_writers(job.output, fmt, cli, ctx.partial_on, table, by_id, [&] {
        std::vector<std::string> contigs(clean.size());
        for (size_t i = 0; i < clean.size(); ++i)
          contigs[fidx[i]] = std::move(clean[i]);
        return contigs;
      });
  std::vector<std::string> sequence_ids(names.size());
  for (size_t i = 0; i < names.size(); ++i)
    sequence_ids[fidx[i]] = names[i];
  if (ctx.partial_on) {
    predictions = ctx.post_process(predictions, partial_contigs, table, by_id,
                                   sequence_ids, ctx.pipe_dev[0]);
  } else if (ctx.config.post_process.any_enabled()) {
    predictions = ctx.post_process(predictions, {}, 0, {}, {}, -1);
  }
  write_all(writers, predictions, sequence_ids);
  ctx.stats.predictions += predictions.size();
  if (cli.stats)
    print_stats(ctx, job, n_records, static_cast<int64_t>(total_bp), table,
                by_id, predictions, ms_since(t0));
}

} // namespace dgf_infer
