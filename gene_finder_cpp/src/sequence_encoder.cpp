#include "dgf/sequence_encoder.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "codon_index.cuh"
#include "profiling.hpp"

#ifdef DGF_WITH_OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace dgf {

// ============================================================================
// SequenceEncoder Implementation
// ============================================================================

SequenceEncoder::SequenceEncoder() {
  // Initialize lookup table for all 256 possible ASCII values
  // Default everything to A (0)
  std::memset(encode_lut_, 0, sizeof(encode_lut_));

  // Set up standard DNA bases
  encode_lut_[static_cast<unsigned char>('A')] = 0;
  encode_lut_[static_cast<unsigned char>('a')] = 0;
  encode_lut_[static_cast<unsigned char>('C')] = 1;
  encode_lut_[static_cast<unsigned char>('c')] = 1;
  encode_lut_[static_cast<unsigned char>('G')] = 2;
  encode_lut_[static_cast<unsigned char>('g')] = 2;
  encode_lut_[static_cast<unsigned char>('T')] = 3;
  encode_lut_[static_cast<unsigned char>('t')] = 3;
  encode_lut_[static_cast<unsigned char>('U')] = 3; // RNA support
  encode_lut_[static_cast<unsigned char>('u')] = 3;

  // N and other ambiguous bases map to A (0)
  // This is consistent with the Python implementation
}

size_t SequenceEncoder::encode(std::string_view sequence,
                               uint8_t *output) const {
  size_t len = sequence.length();
  size_t num_bytes = packed_size(len);

  // Zero out output buffer
  std::memset(output, 0, num_bytes);

  // Pack 4 bases per byte, big-endian
  for (size_t i = 0; i < len; i++) {
    uint8_t base = encode_lut_[static_cast<unsigned char>(sequence[i])];
    size_t byte_idx = i / 4;
    int shift = (3 - (i % 4)) * 2; // Big-endian: first base in high bits
    output[byte_idx] |= (base << shift);
  }

  return num_bytes;
}

int64_t
SequenceEncoder::total_bases(const std::vector<std::string_view> &sequences) {
  int64_t t = 0;
  for (const auto &s : sequences) {
    t += static_cast<int64_t>(s.length());
  }
  return t;
}

namespace {

#if defined(__AVX2__)
// Whether 32 bytes are all ACGTacgt (as a movemask: all bits set).
inline int acgt_mask32(__m256i v) {
  const __m256i u = _mm256_and_si256(v, _mm256_set1_epi8(char(0xDF)));
  const __m256i ok = _mm256_or_si256(
      _mm256_or_si256(_mm256_cmpeq_epi8(u, _mm256_set1_epi8('A')),
                      _mm256_cmpeq_epi8(u, _mm256_set1_epi8('C'))),
      _mm256_or_si256(_mm256_cmpeq_epi8(u, _mm256_set1_epi8('G')),
                      _mm256_cmpeq_epi8(u, _mm256_set1_epi8('T'))));
  return _mm256_movemask_epi8(ok);
}

// Packs 32 ACGTacgt bases into 8 bytes; false (nothing written) if any base
// is another byte. The 2-bit code of ACGTacgt is ((c >> 1) ^ (c >> 2)) & 3
// (A 0, C 1, G 2, T 3: the encoder's LUT), and maddubs/madd form
// (b0 << 6) | (b1 << 4) | (b2 << 2) | b3 per 4 bases.
inline bool pack32_acgt(const char *s, uint8_t *out) {
  const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s));
  if (acgt_mask32(v) != -1)
    return false;
  const __m256i code = _mm256_and_si256(
      _mm256_xor_si256(_mm256_srli_epi16(v, 1), _mm256_srli_epi16(v, 2)),
      _mm256_set1_epi8(3));
  const __m256i w = _mm256_maddubs_epi16(code, _mm256_set1_epi32(0x01041040));
  const __m256i d = _mm256_madd_epi16(w, _mm256_set1_epi16(1));
  const __m256i b = _mm256_shuffle_epi8(
      d, _mm256_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                          -1, -1, 0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1,
                          -1, -1, -1, -1));
  const __m256i p =
      _mm256_permutevar8x32_epi32(b, _mm256_setr_epi32(0, 4, 1, 1, 1, 1, 1, 1));
  _mm_storel_epi64(reinterpret_cast<__m128i *>(out), _mm256_castsi256_si128(p));
  return true;
}
#endif

// Whether every byte of p[0, n) is ACGTacgt (N-mask class 0).
inline bool all_acgt(const char *p, size_t n,
                     const std::array<uint8_t, 256> &cls) {
  size_t i = 0;
#if defined(__AVX2__)
  for (; i + 32 <= n; i += 32)
    if (acgt_mask32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + i))) != -1)
      return false;
#endif
  for (; i < n; ++i)
    if (cls[static_cast<unsigned char>(p[i])] != 0)
      return false;
  return true;
}

} // namespace

void SequenceEncoder::encode_batch_into(
    const std::vector<std::string_view> &sequences, uint8_t *packed_out,
    int64_t *offsets_out, uint8_t *n_mask_out, int64_t &total_bases_out,
    uint8_t *exotic_out, bool *any_masked_out, MaskRuns *runs_out,
    size_t max_runs, bool lazy_mask) const {
  DGF_NVTX_RANGE("encode_batch_into");
  // Byte class: the N-mask value is class & 3 and the exotic flag class & 4.
  //   N-mask 1 = N/n (counted by the N-fraction filter, masks codons);
  //          2 = any other byte outside ACGTUacgtu (IUPAC R/Y/K/..., '-', ...:
  //              masks codons only -- it would otherwise encode as A and
  //              create phantom start/stop codons, e.g. TRA -> TAA);
  //          0 = ACGTUacgtu.
  //   exotic = a byte outside ACGTNacgtn (U and the class-2 bytes).
  // Mirrors the Python ORF backends (gene_finder.preprocess.find_orf_*):
  // codons touching a non-ACGTU byte are neither starts nor stops; only N
  // counts towards max_n_fraction.
  static const auto kNClass = [] {
    std::array<uint8_t, 256> t{};
    t.fill(2 | 4);
    for (char c : {'A', 'C', 'G', 'T', 'a', 'c', 'g', 't'})
      t[static_cast<unsigned char>(c)] = 0;
    t['U'] = 4;
    t['u'] = 4;
    t['N'] = 1;
    t['n'] = 1;
    return t;
  }();
  if (exotic_out != nullptr) {
    if (n_mask_out == nullptr)
      throw std::invalid_argument(
          "encode_batch_into: exotic_out needs n_mask_out");
    std::memset(exotic_out, 0, sequences.size());
  }
  if ((any_masked_out != nullptr || runs_out != nullptr) &&
      n_mask_out == nullptr)
    throw std::invalid_argument(
        "encode_batch_into: any_masked_out / runs_out need n_mask_out");
  // --- Offsets & total size --------------------------------------------------
  offsets_out[0] = 0;
  int64_t running = 0;
  for (size_t i = 0; i < sequences.size(); i++) {
    running += static_cast<int64_t>(sequences[i].length());
    offsets_out[i + 1] = running;
  }
  total_bases_out = running;
  [[maybe_unused]] const bool go_parallel = running > (1 << 16);
  const bool lazy = lazy_mask && runs_out != nullptr;

  // One pass over kChunk-base chunks of every sequence (so a single genome
  // is encoded in parallel too), in parallel unless the batch is
  // small; chunks write disjoint packed bytes / mask ranges, so the output is
  // identical for any thread count. Per chunk:
  //  * the packed bytes whose 4 bases all lie in the sequence ("owned") and
  //    whose first base is in the chunk: 32 ACGTacgt bases at a time with
  //    AVX2, any other block through the LUT;
  //  * the N mask: a chunk of ACGTacgt only is all zero (the usual case,
  //    with no second pass over the mask); others go through the
  //    byte classes, their runs and the exotic flag. lazy (with runs_out):
  //    the zero chunks are left unwritten while the runs are valid (they then
  //    describe the whole mask: fill_mask_from_runs), else zero-filled below.
  // Bytes holding a sequence edge (not owned) are zeroed and OR-ed serially
  // after the loop.
  constexpr int64_t kChunk = 1 << 18;
  struct Task {
    size_t s;
    size_t lo, hi; // local positions
  };
  std::vector<Task> tasks;
  for (size_t s = 0; s < sequences.size(); s++)
    for (size_t c = 0; c < sequences[s].length(); c += kChunk)
      tasks.push_back(
          {s, c, std::min(sequences[s].length(), c + (size_t)kChunk)});
  uint8_t any = 0; // OR of every chunk's mask bytes
  // runs_out: each chunk's runs (in position order), while their total
  // stays within max_runs
  std::vector<MaskRuns> cr(runs_out ? tasks.size() : 0);
  std::vector<uint8_t> unwritten(lazy ? tasks.size() : 0);
  std::atomic<size_t> n_runs{0};
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (go_parallel)                 \
    reduction(| : any)
#endif
  for (size_t t = 0; t < tasks.size(); t++) {
    const Task &tk = tasks[t];
    const std::string_view seq = sequences[tk.s];
    const int64_t off = offsets_out[tk.s];
    const int64_t seq_end = off + static_cast<int64_t>(seq.length());
    // owned byte starts: multiples of 4 in [own_lo, own_hi)
    const int64_t own_lo = ((off + 3) / 4) * 4;
    const int64_t own_hi = ((seq_end - 1) / 4) * 4;
    const int64_t g_lo =
        ((std::max(off + static_cast<int64_t>(tk.lo), own_lo) + 3) / 4) * 4;
    const int64_t g_end = std::min(off + static_cast<int64_t>(tk.hi), own_hi);
    const auto pack_lut = [&](int64_t p0, int64_t p1) {
      for (int64_t pos = p0; pos < p1; pos += 4) {
        const size_t li = static_cast<size_t>(pos - off);
        const uint8_t b0 = encode_lut_[static_cast<unsigned char>(seq[li])];
        const uint8_t b1 = encode_lut_[static_cast<unsigned char>(seq[li + 1])];
        const uint8_t b2 = encode_lut_[static_cast<unsigned char>(seq[li + 2])];
        const uint8_t b3 = encode_lut_[static_cast<unsigned char>(seq[li + 3])];
        packed_out[pos / 4] =
            static_cast<uint8_t>((b0 << 6) | (b1 << 4) | (b2 << 2) | b3);
      }
    };
    // N mask first: it reads the chunk into cache for the packing
    if (n_mask_out != nullptr) {
      uint8_t *nm = n_mask_out + off;
      if (all_acgt(seq.data() + tk.lo, tk.hi - tk.lo, kNClass)) {
        if (lazy)
          unwritten[t] = 1;
        else
          std::memset(nm + tk.lo, 0, tk.hi - tk.lo);
      } else {
        uint8_t ex = 0;
        for (size_t i = tk.lo; i < tk.hi; i++) {
          const uint8_t k = kNClass[static_cast<unsigned char>(seq[i])];
          nm[i] = k & 3;
          ex |= k;
        }
        any |= ex & 3;
        if (exotic_out != nullptr && (ex & 4))
          __atomic_store_n(&exotic_out[tk.s], uint8_t{1}, __ATOMIC_RELAXED);
        if (runs_out && (ex & 3) &&
            n_runs.load(std::memory_order_relaxed) <= max_runs) {
          MaskRuns &r = cr[t];
          for (size_t i = tk.lo; i < tk.hi;) {
            const uint8_t c = nm[i];
            if (!c) {
              ++i;
              continue;
            }
            size_t j = i + 1;
            while (j < tk.hi && nm[j] == c)
              ++j;
            r.start.push_back(off + static_cast<int64_t>(i));
            r.len.push_back(static_cast<int32_t>(j - i));
            r.cls.push_back(c);
            i = j;
          }
          n_runs.fetch_add(r.start.size(), std::memory_order_relaxed);
        }
      }
    }
    int64_t pos = g_lo;
#if defined(__AVX2__)
    // 8 bytes per block: the last one starts at pos + 28 (< g_end, so its
    // bases end by own_hi <= seq_end)
    for (; pos + 28 < g_end; pos += 32)
      if (!pack32_acgt(seq.data() + (pos - off), packed_out + pos / 4))
        pack_lut(pos, pos + 32);
#endif
    pack_lut(pos, g_end);
  }
  if (any_masked_out != nullptr)
    *any_masked_out = any != 0;
  bool runs_valid = false;
  if (runs_out) {
    *runs_out = MaskRuns{};
    if (n_runs.load() <= max_runs) {
      runs_out->start.reserve(n_runs.load());
      runs_out->len.reserve(n_runs.load());
      runs_out->cls.reserve(n_runs.load());
      for (const MaskRuns &r : cr) {
        runs_out->start.insert(runs_out->start.end(), r.start.begin(),
                               r.start.end());
        runs_out->len.insert(runs_out->len.end(), r.len.begin(), r.len.end());
        runs_out->cls.insert(runs_out->cls.end(), r.cls.begin(), r.cls.end());
      }
      runs_out->valid = runs_valid = true;
    }
  }
  if (lazy && !runs_valid) {
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (go_parallel)
#endif
    for (size_t t = 0; t < tasks.size(); t++)
      if (unwritten[t])
        std::memset(n_mask_out + offsets_out[tasks[t].s] + tasks[t].lo, 0,
                    tasks[t].hi - tasks[t].lo);
  }

  // Serial post-pass for the bytes holding a sequence edge (each sequence
  // has at most 2 such bytes + the one at its owned end): all zeroed first
  // (a byte can hold two sequences' edges), then OR-ed base by base.
  const auto for_each_edge = [&](auto &&fn) {
    for (size_t s = 0; s < sequences.size(); s++) {
      const int64_t base_offset = offsets_out[s];
      const auto &seq = sequences[s];
      const size_t seq_len = seq.length();
      if (seq_len == 0)
        continue;
      const int64_t seq_end = base_offset + static_cast<int64_t>(seq_len);
      const int64_t first_owned_byte_start = ((base_offset + 3) / 4) * 4;
      const int64_t last_owned_byte_end = ((seq_end - 1) / 4) * 4;
      // Leading partial byte(s) before owned range.
      for (int64_t pos = base_offset;
           pos < first_owned_byte_start && pos < seq_end; pos++)
        fn(pos, base_offset, seq);
      // Trailing partial byte(s) starting at last_owned_byte_end.
      for (int64_t pos = std::max(last_owned_byte_end, first_owned_byte_start);
           pos < seq_end; pos++)
        fn(pos, base_offset, seq);
    }
  };
  for_each_edge([&](int64_t pos, int64_t, const std::string_view &) {
    packed_out[static_cast<size_t>(pos / 4)] = 0;
  });
  for_each_edge(
      [&](int64_t pos, int64_t base_offset, const std::string_view &seq) {
        const size_t li = static_cast<size_t>(pos - base_offset);
        const uint8_t base = encode_lut_[static_cast<unsigned char>(seq[li])];
        const size_t byte_idx = static_cast<size_t>(pos / 4);
        const int shift = (3 - static_cast<int>(pos % 4)) * 2;
        packed_out[byte_idx] |= static_cast<uint8_t>(base << shift);
      });
}

void SequenceEncoder::fill_mask_from_runs(const MaskRuns &runs, uint8_t *mask,
                                          size_t n) {
  constexpr size_t kZero = size_t{1} << 22;
  const long n_zero = static_cast<long>((n + kZero - 1) / kZero);
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(static) if (n > (size_t{1} << 16))
#endif
  for (long z = 0; z < n_zero; z++) {
    const size_t lo = static_cast<size_t>(z) * kZero;
    std::memset(mask + lo, 0, std::min(kZero, n - lo));
  }
  for (size_t k = 0; k < runs.start.size(); ++k)
    std::memset(mask + runs.start[k], runs.cls[k],
                static_cast<size_t>(runs.len[k]));
}

std::string SequenceEncoder::decode(const uint8_t *packed,
                                    size_t length) const {
  std::string result;
  result.reserve(length);

  for (size_t i = 0; i < length; i++) {
    size_t byte_idx = i / 4;
    int shift = (3 - (i % 4)) * 2;
    uint8_t base = (packed[byte_idx] >> shift) & 0x3;
    result += decode_base(base);
  }

  return result;
}

// ============================================================================
// NucleotideEncoder Implementation
// ============================================================================

NucleotideEncoder::NucleotideEncoder() {
  // Initialize lookup table: all unknown characters map to UNK_TOKEN
  for (int i = 0; i < 256; i++) {
    encode_lut_[i] = UNK_TOKEN;
  }

  // Set up standard DNA bases
  encode_lut_[static_cast<unsigned char>('A')] = A_TOKEN;
  encode_lut_[static_cast<unsigned char>('a')] = A_TOKEN;
  encode_lut_[static_cast<unsigned char>('C')] = C_TOKEN;
  encode_lut_[static_cast<unsigned char>('c')] = C_TOKEN;
  encode_lut_[static_cast<unsigned char>('G')] = G_TOKEN;
  encode_lut_[static_cast<unsigned char>('g')] = G_TOKEN;
  encode_lut_[static_cast<unsigned char>('T')] = T_TOKEN;
  encode_lut_[static_cast<unsigned char>('t')] = T_TOKEN;
  encode_lut_[static_cast<unsigned char>('U')] = T_TOKEN; // RNA support
  encode_lut_[static_cast<unsigned char>('u')] = T_TOKEN;

  // N and other ambiguous bases map to UNK_TOKEN (1), NOT to A!
  // This matches Python BioEnc behavior
  encode_lut_[static_cast<unsigned char>('N')] = UNK_TOKEN;
  encode_lut_[static_cast<unsigned char>('n')] = UNK_TOKEN;
}

size_t NucleotideEncoder::encode(std::string_view sequence, int64_t *tokens,
                                 size_t max_tokens) const {
  size_t n = std::min(sequence.length(), max_tokens);

  for (size_t i = 0; i < n; i++) {
    tokens[i] = encode_lut_[static_cast<unsigned char>(sequence[i])];
  }

  return n;
}

void NucleotideEncoder::encode_padded(std::string_view sequence,
                                      int64_t *tokens,
                                      size_t padded_len) const {
  size_t n = std::min(sequence.length(), padded_len);

  // Encode actual nucleotides
  for (size_t i = 0; i < n; i++) {
    tokens[i] = encode_lut_[static_cast<unsigned char>(sequence[i])];
  }

  // Pad remainder with PAD_TOKEN (0)
  for (size_t i = n; i < padded_len; i++) {
    tokens[i] = PAD_TOKEN;
  }
}

// ============================================================================
// Codon-GC features
// ============================================================================

void codon_gc_features(std::string_view sequence, int orf_start, int orf_stop,
                       int8_t strand, float *out) {
  const int n = static_cast<int>(sequence.length());
  const int lo = orf_start < 0 ? 0 : orf_start;
  const int hi = orf_stop > n ? n : orf_stop;

  // Length feature mirrors Python: log(max(stop - start, 1)) on the *unclamped*
  // ORF span (== hi - lo for interior ORFs).
  const int len = orf_stop - orf_start;
  out[3] = std::log(static_cast<float>(len > 1 ? len : 1));

  int gc[3] = {0, 0, 0};
  int cnt[3] = {0, 0, 0};
  auto is_gc = [](char c) {
    return c == 'C' || c == 'c' || c == 'G' || c == 'g';
  };

  if (strand >= 0) {
    // Forward: codon-phase of base i is (i - start) mod 3.
    for (int i = lo; i < hi; ++i) {
      int j = ((i - orf_start) % 3 + 3) % 3;
      cnt[j] += 1;
      if (is_gc(sequence[i]))
        gc[j] += 1;
    }
  } else {
    // Reverse strand: the ORF body on the reverse-complement array maps forward
    // base i to phase (stop - 1 - i) mod 3; GC bit is complement-invariant.
    for (int i = lo; i < hi; ++i) {
      int j = ((orf_stop - 1 - i) % 3 + 3) % 3;
      cnt[j] += 1;
      if (is_gc(sequence[i]))
        gc[j] += 1;
    }
  }

  for (int j = 0; j < 3; ++j) {
    int c = cnt[j] > 1 ? cnt[j] : 1; // Python: max(count, 1)
    out[j] = static_cast<float>(gc[j]) / static_cast<float>(c);
  }
}

} // namespace dgf
