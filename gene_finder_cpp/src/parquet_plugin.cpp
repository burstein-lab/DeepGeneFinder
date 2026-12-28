// libdgf_parquet: the Arrow / Parquet half of ParquetWriter
// (output_writer_parquet.cpp), a plugin the core loads with dlopen the first
// time a Parquet file is written, so a run that writes GFF3 / CSV / ... does
// not load Arrow, Parquet and their many shared libraries at start-up. C
// interface over plain columns: no dgf type crosses it.
// Every function returns 0 on success, else writes a message to err.
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

struct Writer {
  std::shared_ptr<arrow::Schema> schema;
  std::shared_ptr<arrow::io::FileOutputStream> out;
  std::unique_ptr<parquet::arrow::FileWriter> writer;
  bool partial_column = false;
  bool table_column = false;
};

void check_status(const arrow::Status &status, const char *context) {
  if (!status.ok())
    throw std::runtime_error(std::string(context) + ": " + status.ToString());
}

parquet::Compression::type parse_compression(const std::string &compression) {
  if (compression == "none")
    return parquet::Compression::UNCOMPRESSED;
  if (compression == "gzip")
    return parquet::Compression::GZIP;
  return parquet::Compression::SNAPPY;
}

int fail(const std::exception &e, char *err, size_t errlen) {
  if (err && errlen)
    std::snprintf(err, errlen, "%s", e.what());
  return 1;
}

} // namespace

extern "C" {

// Opens `path` (schema: sequence_id, start, stop, strand, frame, score,
// length[, partial][, transl_table]); *handle receives the writer.
__attribute__((visibility("default"))) int
dgf_parquet_open(const char *path, const char *compression, int partial_column,
                 int table_column, void **handle, char *err, size_t errlen) {
  try {
    auto w = std::make_unique<Writer>();
    w->partial_column = partial_column != 0;
    w->table_column = table_column != 0;
    arrow::FieldVector fields = {
        arrow::field("sequence_id", arrow::utf8()),
        arrow::field("start", arrow::int32()),
        arrow::field("stop", arrow::int32()),
        arrow::field("strand", arrow::utf8()),
        arrow::field("frame", arrow::int8()),
        arrow::field("score", arrow::float32()),
        arrow::field("length", arrow::int32()),
    };
    // --partial-genes: Prodigal partial code ("00" = complete) as a trailing
    // column
    if (w->partial_column)
      fields.push_back(arrow::field("partial", arrow::utf8()));
    if (w->table_column)
      fields.push_back(arrow::field("transl_table", arrow::int8()));
    w->schema = arrow::schema(fields);
    auto out_res = arrow::io::FileOutputStream::Open(path);
    check_status(out_res.status(), "Failed to open Parquet output file");
    w->out = *out_res;
    parquet::WriterProperties::Builder builder;
    builder.compression(parse_compression(compression ? compression : ""));
    auto props = builder.build();
    auto writer_res = parquet::arrow::FileWriter::Open(
        *w->schema, arrow::default_memory_pool(), w->out, props);
    check_status(writer_res.status(), "Failed to create Parquet writer");
    w->writer = std::move(*writer_res);
    *handle = w.release();
    return 0;
  } catch (const std::exception &e) {
    return fail(e, err, errlen);
  }
}

// One record batch of n rows. seq_names[i]: the row's sequence_id; strand[i]:
// '+' / '-'; partial, table: per row (null when the file has no such
// column).
__attribute__((visibility("default"))) int
dgf_parquet_write(void *handle, size_t n, const char *const *seq_names,
                  const int32_t *start, const int32_t *stop, const char *strand,
                  const int8_t *frame, const float *score,
                  const int32_t *length, const char *const *partial,
                  const int8_t *table, char *err, size_t errlen) {
  try {
    Writer *w = static_cast<Writer *>(handle);
    if (!w || !w->writer)
      throw std::runtime_error("Parquet writer is not initialized");
    arrow::StringBuilder seq_builder, strand_builder, partial_builder;
    arrow::Int32Builder start_builder, stop_builder, length_builder;
    arrow::Int8Builder frame_builder, table_builder;
    arrow::FloatBuilder score_builder;
    for (size_t i = 0; i < n; ++i) {
      check_status(seq_builder.Append(seq_names[i]), "Append sequence_id");
      check_status(start_builder.Append(start[i]), "Append start");
      check_status(stop_builder.Append(stop[i]), "Append stop");
      check_status(strand_builder.Append(std::string(1, strand[i])),
                   "Append strand");
      check_status(frame_builder.Append(frame[i]), "Append frame");
      check_status(score_builder.Append(score[i]), "Append score");
      check_status(length_builder.Append(length[i]), "Append length");
      if (w->partial_column)
        check_status(partial_builder.Append(partial[i]), "Append partial");
      if (w->table_column)
        check_status(table_builder.Append(table[i]), "Append transl_table");
    }
    std::shared_ptr<arrow::Array> seq_array, start_array, stop_array,
        strand_array, frame_array, score_array, length_array;
    check_status(seq_builder.Finish(&seq_array), "Finish sequence_id");
    check_status(start_builder.Finish(&start_array), "Finish start");
    check_status(stop_builder.Finish(&stop_array), "Finish stop");
    check_status(strand_builder.Finish(&strand_array), "Finish strand");
    check_status(frame_builder.Finish(&frame_array), "Finish frame");
    check_status(score_builder.Finish(&score_array), "Finish score");
    check_status(length_builder.Finish(&length_array), "Finish length");
    std::vector<std::shared_ptr<arrow::Array>> columns = {
        seq_array,   start_array, stop_array,  strand_array,
        frame_array, score_array, length_array};
    if (w->partial_column) {
      std::shared_ptr<arrow::Array> partial_array;
      check_status(partial_builder.Finish(&partial_array), "Finish partial");
      columns.push_back(partial_array);
    }
    if (w->table_column) {
      std::shared_ptr<arrow::Array> table_array;
      check_status(table_builder.Finish(&table_array), "Finish transl_table");
      columns.push_back(table_array);
    }
    auto batch =
        arrow::RecordBatch::Make(w->schema, static_cast<int64_t>(n), columns);
    check_status(w->writer->WriteRecordBatch(*batch), "Write Parquet batch");
    return 0;
  } catch (const std::exception &e) {
    return fail(e, err, errlen);
  }
}

// Finishes the file and frees the writer (also after an error).
__attribute__((visibility("default"))) int
dgf_parquet_close(void *handle, char *err, size_t errlen) {
  std::unique_ptr<Writer> w(static_cast<Writer *>(handle));
  try {
    if (w && w->writer) {
      check_status(w->writer->Close(), "Close Parquet writer");
      w->writer.reset();
    }
    if (w && w->out) {
      check_status(w->out->Close(), "Close Parquet output");
      w->out.reset();
    }
    return 0;
  } catch (const std::exception &e) {
    return fail(e, err, errlen);
  }
}

} // extern "C"
