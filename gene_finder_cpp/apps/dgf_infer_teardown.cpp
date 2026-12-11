// dgf_infer: deferred CUDA driver teardown at exit (Linux).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <unistd.h>
#ifdef __linux__
#include <dirent.h>
#include <sched.h>
#include <sys/syscall.h>
#endif

#include <cuda_runtime.h>

#include "dgf/env.hpp"

#include "dgf_infer_cli.hpp"

namespace dgf_infer {

// ---------------------------------------------------------------------------
// Deferred driver teardown (Linux only). A CUDA process spends tens of ms
// *after* _Exit in the kernel releasing its GPU context (the /dev/nvidia*
// files, the UVM address space, pinned pages) and its address space, and the
// caller's wait() only returns once that is done. defer_driver_teardown()
// moves that work to a helper process that shares the address space
// (CLONE_VM) and holds copies of the GPU file descriptors: the parent's exit
// then only drops references, and the helper does the release once it sees
// EOF on a pipe the parent's exit closes. The helper only issues raw syscalls
// (it runs on its own stack but shares the parent's memory and TLS). Called
// after every output is closed.
//
// Semantics: the GPU context briefly outlives the process, held by an
// orphaned helper. That is harmless on a Default-compute-mode GPU, but would
// block the next process on an Exclusive-Process GPU, could confuse an MPS
// server's client accounting, and leaves a zombie when our parent is a PID 1
// that does not reap (a container entrypoint). So it is enabled only when
//   - DGF_DEFERRED_TEARDOWN is not 0 / off / false / no,
//   - we are not PID 1 and our parent is not PID 1 (a container init that
//     may not reap the orphaned helper),
//   - no MPS client setup is visible (CUDA_MPS_PIPE_DIRECTORY unset and no
//     default /tmp/nvidia-mps control pipe),
//   - every device this run used is in cudaComputeModeDefault.
// Anything that measures VRAM / wall time of a finished process (the deploy
// tuner) should set DGF_DEFERRED_TEARDOWN=0.
namespace {
#ifdef __linux__
alignas(64) char g_td_stack[64 * 1024];
int g_td_pipe_rd = -1;
int g_td_close[512];
int g_td_nclose = 0;

int teardown_helper(void *) {
  for (int i = 0; i < g_td_nclose; ++i)
    syscall(SYS_close, g_td_close[i]);
  char c;
  while (syscall(SYS_read, g_td_pipe_rd, &c, 1) > 0) {
  }
  syscall(SYS_exit_group, 0);
  return 0;
}

bool deferred_teardown_allowed(const std::vector<int> &devs) {
  if (dgf::env_off("DGF_DEFERRED_TEARDOWN"))
    return false;
  // The orphaned helper is re-parented to the PID namespace's init (or a
  // subreaper). As PID 1 ourselves, or as a direct child of a PID 1 (a
  // container's `sh -c` entrypoint), that init may never reap it: zombies.
  if (getpid() == 1 || getppid() == 1)
    return false;
  if (std::getenv("CUDA_MPS_PIPE_DIRECTORY") ||
      access("/tmp/nvidia-mps/control", F_OK) == 0)
    return false;
  if (devs.empty())
    return false;
  for (int dev : devs) {
    int mode = -1;
    if (cudaDeviceGetAttribute(&mode, cudaDevAttrComputeMode, dev) !=
            cudaSuccess ||
        mode != cudaComputeModeDefault)
      return false;
  }
  return true;
}

} // namespace

void defer_driver_teardown(const std::vector<int> &devs) {
  if (!deferred_teardown_allowed(devs))
    return;
  int p[2];
  if (pipe(p) != 0)
    return;
  // The helper keeps only the GPU driver files (and anonymous inodes the
  // driver may hand out); everything else -- stdio, inherited pipes and lock
  // files of the caller, the pipe's write end -- it closes first, so nobody
  // waits on it for EOF or a lock.
  DIR *d = opendir("/proc/self/fd");
  if (!d) {
    close(p[0]);
    close(p[1]);
    return;
  }
  const int dfd = dirfd(d);
  g_td_nclose = 0;
  bool overflow = false;
  while (dirent *de = readdir(d)) {
    if (de->d_name[0] == '.')
      continue;
    const int fd = std::atoi(de->d_name);
    if (fd == dfd || fd == p[0])
      continue;
    char path[64], target[256];
    std::snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
    const ssize_t n = readlink(path, target, sizeof(target) - 1);
    if (n > 0) {
      target[n] = 0;
      if (std::strncmp(target, "/dev/nvidia", 11) == 0 ||
          std::strncmp(target, "anon_inode:", 11) == 0)
        continue;
    }
    if (g_td_nclose == (int)(sizeof(g_td_close) / sizeof(int))) {
      overflow = true;
      break;
    }
    g_td_close[g_td_nclose++] = fd;
  }
  closedir(d);
  if (overflow) {
    close(p[0]);
    close(p[1]);
    return;
  }
  g_td_pipe_rd = p[0];
  // No exit signal: the helper is reparented and reaped by init once the
  // parent is gone.
  const int pid = clone(teardown_helper, g_td_stack + sizeof(g_td_stack),
                        CLONE_VM, nullptr);
  close(p[0]);
  if (pid < 0)
    close(p[1]);
  // p[1] stays open in the parent until _Exit closes it.
}
#else
void defer_driver_teardown(const std::vector<int> &) {}
#endif

} // namespace dgf_infer
