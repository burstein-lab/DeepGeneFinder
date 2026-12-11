#ifndef DGF_SEQUENCE_ENCODER_HPP
#define DGF_SEQUENCE_ENCODER_HPP

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace dgf {

/// The nonzero bytes of encode_batch_into's mask as runs of one class
/// (global positions; in position order; a run may be split in two), when
/// there are at most a given number of them (valid = false otherwise).
struct MaskRuns {
  bool valid = false;
  std::vector<int64_t> start;
  std::vector<int32_t> len;
  std::vector<uint8_t> cls; // 1 = N/n, 2 = another byte outside ACGTUacgtu
};

/**
 * DNA sequence encoder for converting ASCII sequences to 2-bit packed format.
 *
 * Encoding: A=0, C=1, G=2, T=3, N/other=0 (treated as A)
 * Packing: 4 bases per byte, big-endian (first base in high bits)
 */
class SequenceEncoder {
public:
  SequenceEncoder();

  /**
   * Encode a single sequence to 2-bit packed format.
   *
   * @param sequence ASCII DNA sequence (A, C, G, T, N)
   * @param output Output buffer (must be at least (len+3)/4 bytes)
   * @return Number of bytes written
   */
  size_t encode(std::string_view sequence, uint8_t *output) const;

  /**
   * Zero-copy batch encoder: writes directly into caller-provided buffers
   * (typically pinned host memory).
   *
   * Writes offsets[0..sequences.size()] into offsets_out, packs sequences into
   * packed_out, and (if n_mask_out is non-null) writes a per-base mask:
   * 1 = N/n (counted by the N-fraction filter), 2 = any other byte outside
   * ACGTUacgtu (IUPAC codes etc.), 0 otherwise. Codons touching a nonzero
   * byte are neither starts nor stops in the ORF finder.
   *
   * Caller must size buffers appropriately:
   *   packed_out:  >= packed_size(total_bases(sequences)) bytes
   *   offsets_out: >= sequences.size() + 1                 entries
   *   n_mask_out:  >= total_bases(sequences)               bytes (or nullptr)
   *
   * @param total_bases_out  Output: total base count (== offsets_out[N]).
   */
  void encode_batch_into(const std::vector<std::string_view> &sequences,
                         uint8_t *packed_out, int64_t *offsets_out,
                         uint8_t *n_mask_out, int64_t &total_bases_out,
                         // Optional [num_sequences]: 1 when the sequence holds
                         // a byte outside ACGTNacgtn (needs n_mask_out).
                         uint8_t *exotic_out = nullptr,
                         // Optional: set to whether any n_mask_out byte is
                         // nonzero (needs n_mask_out).
                         bool *any_masked_out = nullptr,
                         // Optional: the mask's nonzero bytes as runs, valid
                         // when there are at most max_runs of them (needs
                         // n_mask_out).
                         MaskRuns *runs_out = nullptr, size_t max_runs = 0,
                         // With runs_out: while the runs come back valid, the
                         // mask bytes of runs-free stretches may be left
                         // unwritten (the runs describe the mask; see
                         // fill_mask_from_runs). Otherwise the mask is whole.
                         bool lazy_mask = false) const;

  /// The whole mask [0, n) from valid runs: zeros, then each run's class.
  static void fill_mask_from_runs(const MaskRuns &runs, uint8_t *mask,
                                  size_t n);

  /**
   * Sum sequence lengths - used by callers of encode_batch_into() to size
   * output buffers before the call.
   */
  static int64_t total_bases(const std::vector<std::string_view> &sequences);

  /**
   * Decode 2-bit packed data back to ASCII.
   *
   * @param packed Packed 2-bit data
   * @param length Number of bases to decode
   * @return ASCII DNA string
   */
  std::string decode(const uint8_t *packed, size_t length) const;

  /**
   * Get the 2-bit encoding of a single base.
   */
  static uint8_t encode_base(char base) {
    switch (base) {
    case 'A':
    case 'a':
      return 0;
    case 'C':
    case 'c':
      return 1;
    case 'G':
    case 'g':
      return 2;
    case 'T':
    case 't':
      return 3;
    default:
      return 0; // N and others map to A
    }
  }

  /**
   * Decode a 2-bit value to ASCII base.
   */
  static char decode_base(uint8_t val) {
    static const char bases[] = "ACGT";
    return bases[val & 0x3];
  }

  /**
   * Calculate packed size for a given sequence length.
   */
  static size_t packed_size(size_t seq_len) { return (seq_len + 3) / 4; }

private:
  // Lookup table for fast encoding (256 entries)
  uint8_t encode_lut_[256];
};

/**
 * Nucleotide (k=1) encoder for model input.
 *
 * Converts DNA sequences to single-nucleotide token IDs.
 * This matches the Python BioEnc k=1 encoding scheme exactly.
 *
 * Token IDs: 0=PAD, 1=UNK, 2=A, 3=C, 4=G, 5=T
 */
class NucleotideEncoder {
public:
  static constexpr int64_t PAD_TOKEN = 0;
  static constexpr int64_t UNK_TOKEN = 1;
  static constexpr int64_t A_TOKEN = 2;
  static constexpr int64_t C_TOKEN = 3;
  static constexpr int64_t G_TOKEN = 4;
  static constexpr int64_t T_TOKEN = 5;
  static constexpr int64_t VOCAB_SIZE = 6;

  NucleotideEncoder();

  /**
   * Encode a single base to token ID.
   *
   * @param c ASCII character (A, C, G, T, N, or other)
   * @return Token ID (2-5 for valid bases, 1 for N/unknown)
   */
  int64_t encode_base(char c) const {
    return encode_lut_[static_cast<unsigned char>(c)];
  }

  /**
   * Encode a DNA sequence to nucleotide token IDs.
   *
   * @param sequence ASCII DNA sequence
   * @param tokens Output token IDs [length]
   * @param max_tokens Maximum tokens to output
   * @return Number of tokens written
   */
  size_t encode(std::string_view sequence, int64_t *tokens,
                size_t max_tokens) const;

  /**
   * Encode with padding to fixed length.
   *
   * Encodes actual nucleotides first, then pads remainder with PAD_TOKEN (0).
   *
   * @param sequence DNA sequence
   * @param tokens Output buffer
   * @param padded_len Target length (will pad with PAD_TOKEN)
   */
  void encode_padded(std::string_view sequence, int64_t *tokens,
                     size_t padded_len) const;

private:
  // Fast lookup: ASCII char -> token ID
  int64_t encode_lut_[256];
};

// Number of scalar codon-GC + length features of the models that use
// features. Must equal gene_finder.preprocess.codon_features.N_FEATURES.
constexpr int kNumCodonFeatures = 4;

/**
 * Compute the per-ORF codon-position GC-bias + length feature vector
 * ``fv`` = [GC1, GC2, GC3, log(length)] into ``out`` (>= kNumCodonFeatures).
 *
 * Bit-exact with ``gene_finder.preprocess.codon_features.orf_features``:
 * GCk is the mean GC fraction over the ORF body bases whose position falls
 * in codon-phase ``k`` of the reading frame. GC content is invariant under
 * complementation (C<->G), so the reverse strand is computed directly from
 * the forward sequence with a reversed phase - no reverse-complement buffer
 * is materialised. O(orf_len), allocation-free, thread-safe.
 *
 * @param sequence  Full forward contig (ASCII).
 * @param orf_start ORF start (0-based, inclusive, forward coords).
 * @param orf_stop  ORF stop (0-based, exclusive, forward coords).
 * @param strand    +1 forward, -1 reverse.
 * @param out       Output buffer [kNumCodonFeatures].
 */
void codon_gc_features(std::string_view sequence, int orf_start, int orf_stop,
                       int8_t strand, float *out);

} // namespace dgf

#endif // DGF_SEQUENCE_ENCODER_HPP
