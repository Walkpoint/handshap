#include <iostream>
#include <vector>
#include <string>
#include <array>
#include <cstdio>

#include "parquet.h"

int main()
{
    auto table_result = ReadParquet("data/data.parquet");
    if (!table_result.ok())
    {
        std::cerr << "Fail to read parquet file: "
                  << table_result.status().ToString()
                  << '\n';
        return 1;
    }

    std::shared_ptr<arrow::Table> table = *table_result;

    
}
