#include "dgf/trt_loader.hpp"

#include <NvInfer.h>

#include <future>
#include <mutex>
#include <stdexcept>
#include <string>

#ifdef DGF_TRT_DLOPEN
#include <dlfcn.h>
#endif
#ifdef DGF_TRT_DLOPEN
#include <cstdlib>
#include <vector>
#endif
#ifdef DGF_TRT_PIP_LAYOUT
#include <glob.h>
#include <unistd.h>
#endif

namespace dgf {

#ifdef DGF_TRT_DLOPEN
namespace {

#define DGF_STR_(x) #x
#define DGF_STR(x) DGF_STR_(x)
const char *const kSoname = "libnvinfer.so." DGF_STR(NV_TENSORRT_MAJOR);

using CreateFn = void *(*)(void *, int32_t);
using VersionFn = int32_t (*)();

struct Loaded {
  CreateFn create = nullptr;
  VersionFn version = nullptr;
  std::string error;
};

#ifdef DGF_TRT_PIP_LAYOUT
// pip wheel: the tensorrt_libs of the environment the running binary is in.
std::vector<std::string> pip_trt_dirs() {
  std::vector<std::string> dirs;
  char self[4096];
  const ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
  if (n > 0) {
    const std::string path(self, static_cast<size_t>(n));
    const std::string dir = path.substr(0, path.rfind('/'));
    // The published wheels (auditwheel): <site-packages>/<package>.scripts/
    dirs.push_back(dir + "/../tensorrt_libs");
    // A wheel built with `pip wheel` alone: <prefix>/bin/dgf_infer (venv,
    // --user, conda, /usr/local)
    glob_t g{};
    if (glob((dir + "/../lib/python3*/*-packages/tensorrt_libs").c_str(), 0,
             nullptr, &g) == 0)
      for (size_t i = 0; i < g.gl_pathc; ++i)
        dirs.emplace_back(g.gl_pathv[i]);
    globfree(&g);
  }
  return dirs;
}
#endif

Loaded load_nvinfer() {
  Loaded r;
  // $DGF_TRT_LIB_DIR, then (pip wheel) the environment's own TensorRT, then
  // the order a NEEDED entry would resolve in (already loaded / ld cache /
  // LD_LIBRARY_PATH), then the TensorRT directory found at configure time
  // (the build tree's RUNPATH does not name it).
  // dlerror() is cleared by the next dl* call: keep each attempt's message.
  void *h = nullptr;
  std::string err;
  std::vector<std::string> dirs;
  if (const char *env = std::getenv("DGF_TRT_LIB_DIR"); env && *env)
    dirs.emplace_back(env);
#ifdef DGF_TRT_PIP_LAYOUT
  for (const std::string &d : pip_trt_dirs())
    dirs.push_back(d);
#endif
  for (const std::string &d : dirs) {
    const std::string path = d + "/" + kSoname;
    h = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (h)
      break;
    const char *e = dlerror();
    err += path + ": " + (e ? e : "?") + "; ";
  }
  if (!h)
    h = dlopen(kSoname, RTLD_NOW | RTLD_GLOBAL);
  if (!h) {
    const char *e = dlerror();
    err += std::string(kSoname) + ": " + (e ? e : "?");
  }
#ifdef DGF_TRT_LIB_DIR
  if (!h) {
    const std::string path = std::string(DGF_TRT_LIB_DIR) + "/" + kSoname;
    h = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!h) {
      const char *e = dlerror();
      err += "; " + path + ": " + (e ? e : "?");
    }
  }
#endif
  if (!h) {
    r.error = std::string("cannot load ") + kSoname + " (" + err + ")";
    return r;
  }
  r.create =
      reinterpret_cast<CreateFn>(dlsym(h, "createInferRuntime_INTERNAL"));
  if (!r.create)
    r.error = std::string(kSoname) + ": no createInferRuntime_INTERNAL";
  r.version = reinterpret_cast<VersionFn>(dlsym(h, "getInferLibVersion"));
  return r;
}

std::once_flag g_once;
std::shared_future<Loaded> g_loaded;

void start(std::launch policy) {
  std::call_once(g_once,
                 [policy] { g_loaded = std::async(policy, load_nvinfer); });
}

} // namespace

void trt_prefetch() { start(std::launch::async); }

std::string trt_loaded_info() {
  if (!g_loaded.valid())
    return "TensorRT (not loaded)";
  const std::shared_future<Loaded> loaded = g_loaded;
  const Loaded &l = loaded.get();
  std::string out = "TensorRT ";
  if (l.version) {
    const int32_t v = l.version();
    out += std::to_string(v / 10000) + "." + std::to_string(v / 100 % 100) +
           "." + std::to_string(v % 100);
  } else {
    out += "(version unknown)";
  }
  Dl_info info{};
  if (l.create && dladdr(reinterpret_cast<void *>(l.create), &info) &&
      info.dli_fname)
    out += std::string(" from ") + info.dli_fname;
  return out;
}

nvinfer1::IRuntime *trt_create_runtime(nvinfer1::ILogger &logger) {
  start(std::launch::deferred); // no prefetch: load on this thread
  // A copy per caller: concurrent get() on one shared_future object is a
  // data race (--pipelines threads call this at once); copies share the state.
  const std::shared_future<Loaded> loaded = g_loaded;
  const Loaded &l = loaded.get();
  if (!l.create)
    throw std::runtime_error("TensorRT: " + l.error);
  return static_cast<nvinfer1::IRuntime *>(
      l.create(&logger, NV_TENSORRT_VERSION));
}

#else // linked against libnvinfer

void trt_prefetch() {}

std::string trt_loaded_info() {
  const int32_t v = getInferLibVersion();
  return "TensorRT " + std::to_string(v / 10000) + "." +
         std::to_string(v / 100 % 100) + "." + std::to_string(v % 100);
}

nvinfer1::IRuntime *trt_create_runtime(nvinfer1::ILogger &logger) {
  return nvinfer1::createInferRuntime(logger);
}

#endif

} // namespace dgf
