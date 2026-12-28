// ParquetWriter: the Arrow / Parquet code lives in the libdgf_parquet plugin
// (parquet_plugin.cpp), loaded with dlopen the first time a Parquet writer is
// made, so other runs do not load Arrow, Parquet and their dependencies at
// start-up. This side builds the columns.
#include "dgf/output_writer.hpp"

#ifdef DGF_WITH_PARQUET

#include <dlfcn.h>
#include <unistd.h>

#include <climits>
#include <stdexcept>
#include <string>
#include <vector>

namespace dgf {

namespace {

using OpenFn = int (*)(const char *, const char *, int, int, void **, char *,
                       size_t);
using WriteFn = int (*)(void *, size_t, const char *const *, const int32_t *,
                        const int32_t *, const char *, const int8_t *,
                        const float *, const int32_t *, const char *const *,
                        const int8_t *, char *, size_t);
using CloseFn = int (*)(void *, char *, size_t);

struct Plugin {
  OpenFn open = nullptr;
  WriteFn write = nullptr;
  CloseFn close = nullptr;
  std::string error;
};

constexpr const char *kPlugin = "libdgf_parquet.so";

std::string dir_of(const std::string &path) {
  const size_t k = path.rfind('/');
  return k == std::string::npos ? std::string() : path.substr(0, k + 1);
}

// Next to the module holding this code (dgf_infer, or the Python extension),
// next to the executable, the build tree, then the default search path.
Plugin load_plugin() {
  Plugin p;
  std::vector<std::string> tries;
  Dl_info info{};
  if (dladdr(reinterpret_cast<void *>(&load_plugin), &info) && info.dli_fname)
    tries.push_back(dir_of(info.dli_fname) + kPlugin);
  char exe[PATH_MAX];
  const ssize_t m = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
  if (m > 0)
    tries.push_back(dir_of(std::string(exe, static_cast<size_t>(m))) + kPlugin);
#ifdef DGF_PARQUET_PLUGIN_DIR
  tries.push_back(std::string(DGF_PARQUET_PLUGIN_DIR) + "/" + kPlugin);
#endif
  tries.push_back(kPlugin);
  void *h = nullptr;
  std::string err;
  for (const std::string &t : tries) {
    if (t.find('/') != std::string::npos && access(t.c_str(), F_OK) != 0)
      continue;
    h = dlopen(t.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (h)
      break;
    const char *e = dlerror();
    err += (err.empty() ? "" : "; ") + t + ": " + (e ? e : "?");
  }
  if (!h) {
    p.error = std::string("cannot load ") + kPlugin +
              (err.empty() ? std::string(" (not found)") : " (" + err + ")");
    return p;
  }
  p.open = reinterpret_cast<OpenFn>(dlsym(h, "dgf_parquet_open"));
  p.write = reinterpret_cast<WriteFn>(dlsym(h, "dgf_parquet_write"));
  p.close = reinterpret_cast<CloseFn>(dlsym(h, "dgf_parquet_close"));
  if (!p.open || !p.write || !p.close) {
    p.open = nullptr;
    p.error = std::string(kPlugin) + ": missing dgf_parquet_* symbols";
  }
  return p;
}

const Plugin &plugin() {
  static const Plugin p = load_plugin();
  return p;
}

const Plugin &plugin_or_throw() {
  const Plugin &p = plugin();
  if (!p.open)
    throw std::runtime_error("Parquet output: " + p.error);
  return p;
}

} // namespace

bool parquet_available(std::string *why) {
  const Plugin &p = plugin();
  if (!p.open && why)
    *why = p.error;
  return p.open != nullptr;
}

struct ParquetWriter::Impl {
  const Plugin *plugin = nullptr;
  void *handle = nullptr;
  CoordConvention coords = CoordConvention::HalfOpen0;
  bool partial_column = false;
  bool table_column = false;
};

ParquetWriter::ParquetWriter(const std::string &path,
                             const std::string &compression,
                             CoordConvention coords, bool partial_column,
                             bool table_column)
    : impl_(std::make_unique<Impl>()) {
  impl_->plugin = &plugin_or_throw();
  impl_->coords = coords;
  impl_->partial_column = partial_column;
  impl_->table_column = table_column;
  char err[1024] = {};
  if (impl_->plugin->open(path.c_str(), compression.c_str(),
                          partial_column ? 1 : 0, table_column ? 1 : 0,
                          &impl_->handle, err, sizeof err) != 0)
    throw std::runtime_error(err);
}

ParquetWriter::~ParquetWriter() {
  try {
    close();
  } catch (...) {
  }
}

void ParquetWriter::write(const std::vector<GenePrediction> &predictions,
                          const std::vector<std::string> &sequence_ids) {
  write_batch(predictions, sequence_ids);
}

void ParquetWriter::write_batch(const std::vector<GenePrediction> &predictions,
                                const std::vector<std::string> &sequence_ids) {
  if (!impl_ || !impl_->handle)
    throw std::runtime_error("Parquet writer is not initialized");
  const size_t n = predictions.size();
  std::vector<std::string> unnamed; // ids without a name: the number
  unnamed.reserve(n);
  std::vector<const char *> names(n), partial;
  std::vector<int32_t> start(n), stop(n), length(n);
  std::vector<char> strand(n);
  std::vector<int8_t> frame(n), table;
  std::vector<float> score(n);
  if (impl_->partial_column)
    partial.resize(n);
  if (impl_->table_column)
    table.resize(n);
  for (size_t i = 0; i < n; ++i) {
    const GenePrediction &pred = predictions[i];
    if (pred.sequence_id >= 0 &&
        pred.sequence_id < static_cast<int32_t>(sequence_ids.size())) {
      names[i] = sequence_ids[pred.sequence_id].c_str();
    } else {
      unnamed.push_back(std::to_string(pred.sequence_id));
      names[i] = nullptr; // set below (unnamed may reallocate)
    }
    strand[i] = (pred.strand == 1) ? '+' : '-';
    // Closed1 emits 1-based inclusive [start+1, stop]; stop and length
    // unchanged.
    start[i] = pred.start + (impl_->coords == CoordConvention::Closed1 ? 1 : 0);
    stop[i] = pred.stop;
    frame[i] = pred.frame;
    score[i] = pred.score;
    length[i] = pred.length();
    if (impl_->partial_column)
      partial[i] = partial_code(pred.partial, pred.strand);
    if (impl_->table_column)
      table[i] = static_cast<int8_t>(transl_table(pred));
  }
  for (size_t i = 0, u = 0; i < n; ++i)
    if (!names[i])
      names[i] = unnamed[u++].c_str();
  char err[1024] = {};
  if (impl_->plugin->write(
          impl_->handle, n, names.data(), start.data(), stop.data(),
          strand.data(), frame.data(), score.data(), length.data(),
          impl_->partial_column ? partial.data() : nullptr,
          impl_->table_column ? table.data() : nullptr, err, sizeof err) != 0)
    throw std::runtime_error(err);
}

void ParquetWriter::close() {
  if (!impl_ || !impl_->handle)
    return;
  void *h = impl_->handle;
  impl_->handle = nullptr; // freed by the plugin even on an error
  char err[1024] = {};
  if (impl_->plugin->close(h, err, sizeof err) != 0)
    throw std::runtime_error(err);
}

} // namespace dgf

#endif
