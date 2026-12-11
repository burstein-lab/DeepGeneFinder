#include "dgf/trt_loader.hpp"

#include <NvInfer.h>

#include <future>
#include <mutex>
#include <stdexcept>
#include <string>

#ifdef DGF_TRT_DLOPEN
#include <dlfcn.h>
#endif

namespace dgf {

#ifdef DGF_TRT_DLOPEN
namespace {

#define DGF_STR_(x) #x
#define DGF_STR(x) DGF_STR_(x)
const char *const kSoname = "libnvinfer.so." DGF_STR(NV_TENSORRT_MAJOR);

using CreateFn = void *(*)(void *, int32_t);

struct Loaded {
  CreateFn create = nullptr;
  std::string error;
};

Loaded load_nvinfer() {
  Loaded r;
  // Same order a NEEDED entry would resolve in (already loaded / ld cache /
  // LD_LIBRARY_PATH), then the TensorRT directory found at configure time
  // (the build tree's RUNPATH does not name it).
  // dlerror() is cleared by the next dl* call: keep each attempt's message.
  void *h = dlopen(kSoname, RTLD_NOW | RTLD_GLOBAL);
  std::string err;
  if (!h) {
    const char *e = dlerror();
    err = std::string(kSoname) + ": " + (e ? e : "?");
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

nvinfer1::IRuntime *trt_create_runtime(nvinfer1::ILogger &logger) {
  return nvinfer1::createInferRuntime(logger);
}

#endif

} // namespace dgf
