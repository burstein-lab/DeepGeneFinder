"""Model evaluation, all thin consumers of the shared inference core:

* `genome_eval` (CLI `benchmark-genome`): genome-level exact-match F1 on table-11 genomes;
* `altcode_eval` (CLI `benchmark-altcode`): the same protocol on table-4/25 genomes;
* `fragment_scoring`: the contig scoring protocols P0/P1/P2 (wiki/Scoring-Protocols.md);
* `regression/` (CLI `regression`): accuracy / output-identity / runtime checks vs committed baselines;
* `interpret` (CLI `interpret`): figures of a checkpoint's learned weights and mechanism;
* `metrics`: the single exact-match P/R/F1 definition, the length bins and the keep-best-per-stop step."""
