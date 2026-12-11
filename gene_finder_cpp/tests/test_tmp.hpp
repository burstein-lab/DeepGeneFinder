// Unique temporary files and directories for the tests (mkstemps / mkdtemp,
// not tmpnam). TempFile / TempDir remove theirs when they go out of scope, so
// a failed ASSERT does not leave them behind.
#ifndef DGF_TESTS_TEST_TMP_HPP
#define DGF_TESTS_TEST_TMP_HPP

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace dgf_test {

// Creates an empty file <TMPDIR>/dgf_test_XXXXXX<suffix> and returns its path;
// the caller removes it.
inline std::string temp_path(const std::string &suffix) {
  const char *dir = std::getenv("TMPDIR");
  std::string tmpl =
      std::string(dir && *dir ? dir : "/tmp") + "/dgf_test_XXXXXX" + suffix;
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  const int fd = mkstemps(buf.data(), static_cast<int>(suffix.size()));
  if (fd < 0)
    throw std::runtime_error("mkstemps failed for " + tmpl);
  close(fd);
  return std::string(buf.data());
}

// A temp_path() file, removed on destruction. Converts to its path.
class TempFile {
public:
  explicit TempFile(const std::string &suffix) : path_(temp_path(suffix)) {}
  TempFile(TempFile &&o) noexcept : path_(std::move(o.path_)) {
    o.path_.clear();
  }
  TempFile(const TempFile &) = delete;
  TempFile &operator=(const TempFile &) = delete;
  TempFile &operator=(TempFile &&) = delete;
  ~TempFile() {
    if (!path_.empty())
      std::remove(path_.c_str());
  }
  const std::string &path() const { return path_; }
  operator const std::string &() const { return path_; }
  const char *c_str() const { return path_.c_str(); }

private:
  std::string path_;
};

// A fresh directory <TMPDIR>/dgf_test_XXXXXX, removed with its contents on
// destruction. Converts to its path.
class TempDir {
public:
  TempDir() {
    const char *dir = std::getenv("TMPDIR");
    std::string tmpl =
        std::string(dir && *dir ? dir : "/tmp") + "/dgf_test_XXXXXX";
    if (!mkdtemp(tmpl.data()))
      throw std::runtime_error("mkdtemp failed for " + tmpl);
    path_ = tmpl;
  }
  TempDir(const TempDir &) = delete;
  TempDir &operator=(const TempDir &) = delete;
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }
  const std::string &path() const { return path_; }
  operator const std::string &() const { return path_; }
  // <dir>/<name>
  std::string file(const std::string &name) const { return path_ + "/" + name; }

private:
  std::string path_;
};

} // namespace dgf_test

#endif // DGF_TESTS_TEST_TMP_HPP
