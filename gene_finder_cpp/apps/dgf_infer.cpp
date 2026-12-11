// dgf_infer: the C++/CUDA inference CLI -- main(): the driver steps in order.
// Arguments: dgf_infer_args.cpp; the steps (configuration, engine start-up,
// the single-genome / --manifest / --serve runs, contig sharding, run
// summary): dgf_infer_run.cpp; output helpers: dgf_infer_output.cpp; exit:
// dgf_infer_teardown.cpp.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <future>
#include <iostream>
#include <string>
#include <vector>

#include "dgf/env.hpp"
#include "dgf/startup_trace.hpp"
#include "dgf/trt_loader.hpp"
#include <cuda_runtime.h>

#include "profiling.hpp"

#include "dgf_infer_run.hpp"

using namespace dgf_infer;

int main(int argc, char *argv[]) {
  dgf::trace_mark("main");
  Ctx ctx;
  if (const int rc = parse_args(argc, argv, ctx.config, ctx.cli); rc >= 0)
    return rc;
  // Determine job set (single-genome positional vs --manifest).
  if (const int rc =
          resolve_jobs(argc, argv, ctx.cli, ctx.jobs, ctx.model_path);
      rc >= 0)
    return rc;
  const CliOptions &cli = ctx.cli;

  // Warm up CUDA + TensorRT on a helper thread while this thread parses the
  // sidecar, loads the re-ranker and partial-gene bundle and sets up the jobs.
  // cuInit goes first (it dlopens libcuda under the dynamic loader lock, so a
  // TensorRT load ahead of it only delays it), then TensorRT loads on its own
  // thread while the helper creates the CUDA context(s). Started after the
  // arguments are checked; joined before the pipelines are built (and on
  // every early return).
  JoinOnExit ctx_warm;
  ctx_warm.threads.emplace_back(
      [devs = cli.devices.empty() ? std::vector<int>{ctx.config.device_id}
                                  : cli.devices] {
        int n_dev = 0;
        (void)cudaGetDeviceCount(&n_dev);
        dgf::trace_mark("cuinit_end");
        dgf::trt_prefetch();
        for (int d : devs)
          if (cudaSetDevice(d) == cudaSuccess)
            (void)cudaFree(nullptr);
        (void)cudaGetLastError(); // errors resurface on the main thread's calls
        dgf::trace_mark("ctx_warm_end");
      });

  ctx.n_genomes = ctx.jobs.size();

  // Single pipeline, plain path: read + clean the first genome's FASTA on a
  // helper thread while the CUDA context and the engines load (same code as
  // predict()). Multi-pipeline, sharded and --serve runs read their inputs
  // without prefetch. DGF_FASTA_PREFETCH=0: off.
  std::future<FastaInput> fasta0;
  // --pipelines auto with one genome: prefetched too (it decides below
  // whether the genome is sharded, i.e. whether extra pipelines are built).
  if (!cli.serve_mode &&
      (cli.n_pipelines == 1 ||
       (cli.n_pipelines == 0 && ctx.jobs.size() == 1)) &&
      cli.devices.size() <= 1 && cli.shard_mode != 1 && !ctx.jobs.empty() &&
      !dgf::env_off("DGF_FASTA_PREFETCH"))
    fasta0 = std::async(std::launch::async, [path = ctx.jobs[0].fasta] {
      auto in = dgf::InferencePipeline::load_fasta_input(path);
      in.release_raw(); // the run needs only the cleaned contigs
      return in;
    });

  if (int rc = resolve_config(ctx); rc >= 0)
    return rc;
  if (int rc = check_formats(ctx); rc >= 0)
    return rc;
  if (int rc = setup_partial(ctx); rc >= 0)
    return rc;
  print_banner(ctx);

  try {
    if (!cli.quiet)
      std::cout << "Loading model..." << std::flush;
    ctx_warm.join();
    dgf::trace_mark("ctx_warm_joined");
    build_pipelines(ctx, fasta0);

    const auto run_start = std::chrono::steady_clock::now();
    dgf::trace_mark("run_start");
    if (cli.serve_mode)
      return run_serve(ctx);
    if (ctx.will_shard && cli.n_pipelines > 1)
      shard_plan(ctx);
    run_jobs(ctx);
    dgf::trace_mark("run_end");
    ctx.stats.run_ms = dgf::ms_since(run_start);

    if (ctx.partial_dump)
      ctx.partial_dump->close();
    if (cli.verbose || dgf::env_on("DGF_STAGE_PROFILE"))
      ctx.stats.print(ctx.partial_on);
    if (!cli.quiet) {
      std::cout << "Total: " << ctx.n_genomes << " genome(s), "
                << ctx.stats.predictions.load() << " predictions in "
                << ctx.stats.run_ms << " ms" << std::endl;
    }

    // Every output is written and closed and every worker joined: leave
    // without running the destructors (engines, device buffers, GBs of pinned
    // + pageable host memory freed piecemeal, which is slow);
    // the OS and the driver release it all at exit. DGF_CLEAN_EXIT=1 keeps
    // the normal teardown (leak checkers, profilers; DGF_SP_PROFILE prints
    // its counters from a destructor).
    if (!dgf::env_on("DGF_CLEAN_EXIT") && !dgf::env_on("DGF_SP_PROFILE")) {
      std::cout.flush();
      std::cerr.flush();
      std::fflush(nullptr);
      defer_driver_teardown(cli.devices);
      dgf::trace_mark("exit");
      std::fflush(nullptr);
      std::_Exit(0);
    }
    return 0;

  } catch (const std::exception &e) {
    ctx.pipelines.clear(); // release the pipelines before printing the error
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }
}
