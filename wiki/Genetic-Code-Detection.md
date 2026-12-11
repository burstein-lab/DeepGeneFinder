# Codon-table classifier

How `--genetic-code auto` picks NCBI table 11, 4 or 25 (the user page, with the table list:
[Genetic codes](Genetic-Codes.md)).

The classifier ships in two languages with bit-identical decisions (Python and the C++ GPU/CPU backends pick the
same table, with the same read-through counts):

- Python: `gene_finder.codon_table.classify_fasta(...)`
- C++:    `dgf::classify_fasta(path, ...)` (`gene_finder_cpp/include/dgf/codon_classifier.hpp`)

## Algorithm

Two stages. The first is a fast decision tree over long-ORF statistics; the second, the **TGA read-through test**,
runs only when the tree picks table 4 or 25 and confirms or overrides that call.

### Stage 1: long-ORF decision tree

1. Walk all six reading frames once with two stop sets in parallel: **set A** `{TAA, TAG, TGA}` (table 11) and
   **set B** `{TAA, TAG}` (TGA ignored; tables 4/25). ORFs are start-anchored (first ATG/GTG/TTG after the previous
   stop); "long" = at least 300 codons.
2. Features:
   - **long_ratio** = `n_long_set_A / n_long_set_B` (near 1 when TGA terminates genes, low when long set-B ORFs are
     shattered by sense TGAs);
   - **in_frame_tga_rate** = internal TGAs per codon inside long set-B ORFs;
   - **a_max** = the longest set-A ORF.
3. Decision (first match wins; `classifier._decide`, mirrored in C++ `decide()`):
   ```text
   if   a_max >= 1500 and not (long_ratio < 0.43 and tga_rate < 0.0103)  -> 11  (TGA-free stretch this long => TGA = stop,
                                                                               unless a clear table-4 signature)
   elif tga_rate >= 0.012   -> 25
   elif tga_rate <  0.003   -> 11
   elif long_ratio < 0.55   -> 4
   else                     -> 11
   ```

### Stage 2: TGA read-through test (when stage 1 says 4 or 25)

It also runs when stage 1 reached 11 only through the a_max override while the TGA statistics point to 4/25 (a
recoded genome can carry one long TGA-free ORF); there a "sense" verdict restores the 4/25 call.

Stage 1 needs many long ORFs, so on compact table-11 genomes (chiefly phages, where a set-B ORF runs on past a TGA
stop into the next gene) it can wrongly pick 4/25. Stage 2 tests the TGAs directly:

- For every internal TGA of a long set-B ORF, score the 80 codons on each side (inside the ORF) under six frame
  models (the ORF's frame, +1/+2 nt shifts, and the three antisense frames) and a noncoding model, all learned from
  the genome's own long set-B ORFs. A flank *continues the gene* when the ORF's own frame scores strictly best.
- Under 4/25 a TGA sits inside a gene, so both flanks usually continue. Under 11 a set-B ORF spans a TGA only by
  running on past a stop or by starting upstream of a gene, so one flank is usually intergenic or in another frame.
- Aggregate with a binomial log-likelihood ratio (p = 0.7 "sense" vs 0.2 "stop") and decide in three zones:
  - LLR >= ln 1000: TGA reads as sense, so the 4/25 call stands;
  - LLR <= -ln 5: TGA reads as a stop, so the call becomes 11;
  - in between (inconclusive, typically only a few TGAs): stage 1's pick stands when it rests on at least 2 long
    set-B ORFs, otherwise the call is 11.
- `confidence` after stage 2 is the posterior probability of the called hypothesis from the LLR alone at even prior
  odds: `sigmoid(LLR)` for a 4/25 call and `sigmoid(-LLR)` for 11 (0.5 when no TGA was examined). It is below 0.5
  when an inconclusive test left a well-supported stage-1 call in place.
- Cost: stage 2 examines about 512 long ORFs on average (a deterministic hash sample on larger genomes), so it stays
  bounded on metagenomes. Log-probabilities are integer-quantized, which makes Python and C++ bit-identical.
- Result fields: `method` (`"rule"` / `"readthrough"`), `rule_table` (stage 1's pick), `readthrough_sites`,
  `readthrough_continued`, `readthrough_llr` (C++: `readthrough` bool + the same fields).

## Integration with inference

`InferenceConfig.genetic_code` (C++: `dgf::PipelineConfig`) is `"auto"` by default: the classifier runs once per
input FASTA (all contigs together) on the set-B ORFs the ORF finder already produced (C++: one GPU scan), and
inference uses the resolved table's stop set. On input with N the Python pipeline classifies with the genome scan
instead, because the ORF finder drops ORFs above `max_n_fraction` that the scan (and the C++ engine) keeps. `11`,
`4` or `25` pins the table and skips the classifier.

The two implementations (`gene_finder/codon_table/classifier.py`, `gene_finder_cpp/src/codon_classifier.cpp`) share
constants and decision logic; change them together. Parity is checked by
`gene_finder_cpp/tests/test_codon_classifier{,_e2e}.cpp` (the Python tests' fixtures and values) and by the
regression suite's `gcode_*` checks.

## Tests

Python: `tests/codon_table/` (synthetic genomes, the set-B API, stage 2, and `test_e2e_download.py` on real NCBI
genomes of each table) and `tests/e2e/test_orf_extraction_t11.py`; C++:
`gene_finder_cpp/tests/test_codon_classifier{,_e2e}.cpp` (the e2e test classifies the same genomes). The download
tests need the network (`DGF_NETWORK=1`); both suites share the download cache
(`$XDG_CACHE_HOME/gene_finder_tests/codon_table/`; `GENE_FINDER_TEST_CACHE` overrides it).
