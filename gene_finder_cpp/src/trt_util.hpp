// TensorRT helpers shared by the engine wrappers (src/single_pass*.cpp).
// Private to the library.
#ifndef DGF_SRC_TRT_UTIL_HPP
#define DGF_SRC_TRT_UTIL_HPP

#include <NvInfer.h>

#if NV_TENSORRT_MAJOR < 10
#error "DeepGeneFinder needs TensorRT >= 10"
#endif

#include "dgf/trt_loader.hpp" // TrtPtr

#include <fstream>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dgf {

// TensorRT warnings and errors to stderr, each line prefixed with `prefix`.
class TrtLogger : public nvinfer1::ILogger {
public:
  explicit TrtLogger(const char *prefix) : prefix_(prefix) {}
  void log(Severity severity, const char *msg) noexcept override {
    if (severity <= Severity::kWARNING)
      std::cerr << prefix_ << msg << std::endl;
  }

private:
  const char *prefix_;
};

inline nvinfer1::ICudaEngine *deserialize(nvinfer1::IRuntime *rt,
                                          const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("Cannot open engine: " + path);
  f.seekg(0, std::ios::end);
  const std::streamoff n = f.tellg();
  if (n <= 0)
    throw std::runtime_error("Cannot read engine (empty or unreadable): " +
                             path);
  f.seekg(0, std::ios::beg);
  std::vector<char> buf(static_cast<size_t>(n));
  if (!f.read(buf.data(), n))
    throw std::runtime_error("Cannot read engine (short read): " + path);
  auto *e = rt->deserializeCudaEngine(buf.data(), buf.size());
  if (!e) {
    // `gene-finder deploy` names the engine folder <gpu>_trt<version>.
    std::string built;
    const auto at = path.rfind("_trt");
    if (at != std::string::npos) {
      const auto end = path.find('/', at);
      built = path.substr(at + 4, end == std::string::npos ? std::string::npos
                                                           : end - at - 4);
    }
    throw std::runtime_error(
        "Failed to deserialize engine: " + path + "\n  This process loaded " +
        trt_loaded_info() +
        (built.empty() ? std::string()
                       : "; the engine was built with TensorRT " + built) +
        ".\n  An engine loads only in the TensorRT version and on the GPU "
        "model that built it: rerun `gene-finder deploy` here, or load the "
        "TensorRT that built it (DGF_TRT_LIB_DIR=<its lib folder>).");
  }
  return e;
}

// IExecutionContext::setTensorAddress, throwing on failure (a wrong tensor
// name or a null / misaligned address would otherwise surface later as a
// failed enqueue or garbage).
inline void set_addr(nvinfer1::IExecutionContext *ctx, const char *name,
                     void *ptr) {
  if (!ctx->setTensorAddress(name, ptr))
    throw std::runtime_error(std::string("TensorRT setTensorAddress failed "
                                         "for tensor '") +
                             name + "'");
}

// Same for an input tensor: setInputTensorAddress takes a const pointer, so
// read-only device data binds without a const_cast.
inline void set_input_addr(nvinfer1::IExecutionContext *ctx, const char *name,
                           const void *ptr) {
  if (!ctx->setInputTensorAddress(name, ptr))
    throw std::runtime_error(std::string("TensorRT setInputTensorAddress "
                                         "failed for tensor '") +
                             name + "'");
}

// IExecutionContext::setInputShape, throwing "<what> setInputShape failed:
// <name>" on failure.
inline void set_shape(nvinfer1::IExecutionContext *ctx, const char *name,
                      const nvinfer1::Dims &dims, const char *what) {
  if (!ctx->setInputShape(name, dims))
    throw std::runtime_error(std::string(what) +
                             " setInputShape failed: " + name);
}

inline void set_shape(nvinfer1::IExecutionContext *ctx, const char *name,
                      std::initializer_list<int> d, const char *what) {
  nvinfer1::Dims dims;
  dims.nbDims = static_cast<int>(d.size());
  int k = 0;
  for (int v : d)
    dims.d[k++] = v;
  set_shape(ctx, name, dims, what);
}

// IExecutionContext::enqueueV3, throwing "<what> enqueue failed" on failure.
inline void enqueue_or_throw(nvinfer1::IExecutionContext *ctx,
                             cudaStream_t stream, const char *what) {
  if (!ctx->enqueueV3(stream))
    throw std::runtime_error(std::string(what) + " enqueue failed");
}
} // namespace dgf

#endif // DGF_SRC_TRT_UTIL_HPP
