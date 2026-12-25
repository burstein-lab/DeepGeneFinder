#ifndef DGF_TRT_LOADER_HPP
#define DGF_TRT_LOADER_HPP

#include <memory>
#include <string>

namespace nvinfer1 {
class ILogger;
class IRuntime;
} // namespace nvinfer1

namespace dgf {

/// TensorRT is loaded with dlopen instead of being a link-time dependency
/// (built with DGF_TRT_DLOPEN, the default): libnvinfer's relocation at exec
/// can then overlap the CUDA context creation. trt_prefetch() starts loading it
/// on a background thread (idempotent, optional); trt_create_runtime() waits
/// for that load (or does it) and calls TensorRT's createInferRuntime. Throws
/// if the library or the entry point is missing.
void trt_prefetch();
nvinfer1::IRuntime *trt_create_runtime(nvinfer1::ILogger &logger);
// "TensorRT X.Y.Z" of the library this process loaded (with "from <libnvinfer
// path>" when it was loaded with dlopen), for error messages.
std::string trt_loaded_info();

/// Owning pointer for a TensorRT object (runtime, engine, execution context;
/// TensorRT 10 objects are released with delete). The holder's destructor
/// must be defined where NvInfer.h is included.
template <typename T> using TrtPtr = std::unique_ptr<T>;

} // namespace dgf

#endif // DGF_TRT_LOADER_HPP
