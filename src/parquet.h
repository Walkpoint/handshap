#pragma once

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/reader.h>

#include <iostream>
#include <memory>
#include <string>

arrow::Result<std::shared_ptr<arrow::Table>>
ReadParquet(const std::string &path)
{
    ARROW_ASSIGN_OR_RAISE(
        std::shared_ptr<arrow::io::RandomAccessFile> input,
        arrow::io::ReadableFile::Open(path));

    ARROW_ASSIGN_OR_RAISE(
        std::unique_ptr<parquet::arrow::FileReader> reader,
        parquet::arrow::OpenFile(
            input,
            arrow::default_memory_pool()
        )
    );

    return reader->ReadTable();
}