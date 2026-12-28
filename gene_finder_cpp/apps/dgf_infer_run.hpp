// dgf_infer: the run state and the driver steps (dgf_infer_run.cpp) that
// main() (dgf_infer.cpp) calls in order: resolve_config, check_formats,
// setup_partial, print_banner, build_pipelines, then run_serve or
// shard_plan + run_jobs, and RunStats::print.
#ifndef DGF_APPS_DGF_INFER_RUN_HPP
#define DGF_APPS_DGF_INFER_RUN_HPP

#include <atomic>
#include <cstddef>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "dgf/config.hpp"
#include "dgf/partial_genes.hpp"
#include "dgf/pipeline.hpp"
#include "dgf/post_processing.hpp"

#include "dgf_infer_cli.hpp"

namespace dgf_infer {

using FastaInput = dgf::InferencePipeline::FastaInput;

// Joins its threads when it goes out of scope, also when an exception (e.g. a
// failed std::thread) unwinds it, so a joinable std::thread never terminates
// the process; `on_unwind` runs first in that case (stop handing out work).
struct JoinOnExit {
  std::vector<std::thread> threads;
  std::function<void()> on_unwind;
  JoinOnExit() = default;
  explicit JoinOnExit(std::function<void()> f) : on_unwind(std::move(f)) {}
  JoinOnExit(const JoinOnExit &) = delete;
  JoinOnExit &operator=(const JoinOnExit &) = delete;
  ~JoinOnExit() {
    if (on_unwind && std::uncaught_exceptions() > 0)
      on_unwind();
    join();
  }
  void join() {
    for (auto &t : threads)
      if (t.joinable())
        t.join();
  }
};

// The first exception of several threads, rethrown on the joining thread.
class FirstError {
public:
  void capture() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!err_)
      err_ = std::current_exception();
  }
  void rethrow() {
    if (err_)
      std::rethrow_exception(err_);
  }

private:
  std::mutex mu_;
  std::exception_ptr err_;
};

// Stage profile (DGF_STAGE_PROFILE=1 or -v): post-processing wall time and,
// under partial genes, its sub-stages, summed over all jobs, printed at exit;
// and the count of written predictions.
struct RunStats {
  std::mutex mu;
  double pp_ms = 0.0;
  dgf::partial::Stats partial;
  double open3_enum_ms = 0.0, open3_argmax_ms = 0.0;
  size_t open3_cands = 0, open3_rows = 0, stream_contigs = 0;
  double stream_cpu_ms = 0.0, stream_join_ms = 0.0, tail_ms = 0.0;
  size_t pps_contigs = 0; // streaming without --partial-genes (set_pp_stream)
  double pps_cpu_ms = 0.0, pps_join_ms = 0.0, pps_tail_ms = 0.0;
  // what is written (after WIS / length threshold), not the pipeline's
  // pre-filter candidate count
  std::atomic<size_t> predictions{0};
  double load_ms = 0.0, run_ms = 0.0;

  // A pipeline's partial-gene counters (--partial-genes).
  void add_partial_pipeline(const dgf::InferencePipeline::Stats &s);
  // A pipeline's streaming without --partial-genes counters.
  void add_pp_stream(const dgf::InferencePipeline::Stats &s);
  // One job's post-processing time (+ partial-gene sub-stages).
  void add_pp(double ms, const dgf::partial::Stats *st = nullptr);
  // The [run] / [pp] / [partial] lines on stderr.
  void print(bool partial_on);
};

// The state the driver steps share.
struct Ctx {
  dgf::PipelineConfig config;
  CliOptions cli;
  std::vector<GenomeJob> jobs; // rewritten when contigs are sharded
  // Inputs read ahead of the run, by job index (an empty slot: the pipeline
  // reads the FASTA itself).
  std::vector<std::optional<FastaInput>> inputs;
  std::string model_path;
  bool json_loaded = false;
  size_t n_genomes = 0; // genomes in the run (before sharding)

  // --partial-genes
  bool partial_on = false;
  dgf::partial::Prepared partial_prep; // bundle + parameters
  std::unique_ptr<dgf::partial::DumpWriter> partial_dump;

  // The GPU pipelines and their devices.
  std::vector<std::unique_ptr<dgf::InferencePipeline>> pipelines;
  std::vector<int> pipe_dev;
  int omp_per_pipeline = 0; // OpenMP team of a pipeline thread (0: as is)
  bool will_shard = false;

  RunStats stats;
  std::mutex log_mu; // stdout lines of concurrent jobs

  dgf::OutputFormat format_of(const std::string &output) const {
    return output_format_for(cli.output_format_str, output);
  }
  // A pipeline host thread's OpenMP team (max_threads / pipelines).
  void adopt_pipeline_omp() const;
  // The post-processing step of one job: the engine's WIS + thresholds, or
  // the partial-gene module in their place. `device`: the job's pipeline GPU,
  // where the partial-gene GBMs run (this may be the post-processing worker
  // thread, which never selects a device itself).
  std::vector<dgf::GenePrediction>
  post_process(std::vector<dgf::GenePrediction> &preds,
               const std::vector<std::string> &contigs, int table,
               const std::vector<std::uint8_t> &contig_tables,
               const std::vector<std::string> &names, int device);
};

// Each returns -1 to go on, else the exit code (the error is printed).
// The sidecar merged under the command line, and the score-gate rules.
int resolve_config(Ctx &ctx);
// The output format(s) (before any model is loaded), then the configuration.
int check_formats(const Ctx &ctx);
// --partial-genes: the assets, validated against the engine configuration.
int setup_partial(Ctx &ctx);

void print_banner(const Ctx &ctx);
// The pipelines (per device; --pipelines auto sizing), warmed up; `fasta0`
// (the prefetched first input, if any) becomes ctx.inputs[0].
void build_pipelines(Ctx &ctx, std::future<FastaInput> &fasta0);
// --serve: jobs from stdin until EOF. Returns the exit code.
int run_serve(Ctx &ctx);
// Contig sharding (ctx.will_shard with > 1 pipeline): runs the jobs that can
// gain sharded, in job order, and leaves the others (with the inputs read for
// the decision) in ctx.jobs / ctx.inputs.
void shard_plan(Ctx &ctx);
// One genome's contigs spread over all pipelines.
void run_sharded(Ctx &ctx, size_t gi, FastaInput &&in);
// The (remaining) jobs over the pipelines.
void run_jobs(Ctx &ctx);

} // namespace dgf_infer

#endif // DGF_APPS_DGF_INFER_RUN_HPP
