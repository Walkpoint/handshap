#ifndef PRIMITIVE_H
#define PRIMITIVE_H

#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <arrow/api.h>
#include <arrow/compute/cast.h>

struct Primitive
{
    unsigned int n, p;
    std::vector<float> X;
    // 当前只支持 one target
    // 多 target 暂时没必要且太麻烦
    std::vector<float> y;
    std::vector<std::int64_t> identifiers;
    std::vector<std::string> feature_names;
    std::vector<std::string> feature_types;
};

enum class FeatureSpec : std::uint8_t
{
    Quantitative = 0,
    Categorical = 1,
    Indicator = 2,
    NonFeature = 255,
};

struct DataSchema
{
    // Invariant: schema.type[i] describes Parquet column i.
    std::vector<FeatureSpec> type;
    int identifier = -1;
    int target = -1;
};

inline arrow::Result<std::shared_ptr<arrow::ChunkedArray>>
CreateArrowFloatChunkedArray(std::shared_ptr<arrow::Table> table, int index)
{
    if (!table)
    {
        return arrow::Status::Invalid("Table is null");
    }

    if (index < 0 || index >= table->num_columns())
    {
        return arrow::Status::Invalid(
            "Invalid column index: ", index);
    }

    const std::shared_ptr<arrow::Field> field = table->schema()->field(index);
    const std::shared_ptr<arrow::ChunkedArray> col = table->column(index);
    switch (field->type()->id())
    {
    case arrow::Type::FLOAT:
        return col;
    case arrow::Type::INT8:
    case arrow::Type::INT16:
    case arrow::Type::INT32:
    case arrow::Type::INT64:
    case arrow::Type::UINT8:
    case arrow::Type::UINT16:
    case arrow::Type::UINT32:
    case arrow::Type::UINT64:
    case arrow::Type::DOUBLE:
    case arrow::Type::BOOL:
    {
        arrow::Datum input(col);
        ARROW_ASSIGN_OR_RAISE(
            arrow::Datum casted,
            arrow::compute::Cast(input, arrow::float32()));
        return casted.chunked_array();
    }

    default:
        return arrow::Status::TypeError(
            "Unsupported column type: ",
            field->type()->ToString());
    }
}

inline arrow::Result<std::shared_ptr<arrow::Tensor>>
TableColsToTensor(
    const std::shared_ptr<arrow::Table> &table,
    const std::vector<int> &indexes,
    bool null_to_nan)
{
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> cols;

    if (!table)
    {
        return arrow::Status::Invalid("Table is null");
    }

    for (const auto &index : indexes)
    {
        if (index < 0 || index >= table->num_columns())
        {
            return arrow::Status::Invalid(
                "Invalid column index: ", index);
        }

        const std::shared_ptr<arrow::Field> field =
            table->schema()->field(index);

        ARROW_ASSIGN_OR_RAISE(
            auto float_col,
            CreateArrowFloatChunkedArray(table, index));

        fields.push_back(field->WithType(arrow::float32()));
        cols.push_back(std::move(float_col));
    }

    std::shared_ptr<arrow::Table> feature_table =
        arrow::Table::Make(
            arrow::schema(fields),
            cols,
            table->num_rows());

    ARROW_ASSIGN_OR_RAISE(
        auto tensor,
        feature_table->ToTensor(null_to_nan, true));

    return tensor;
}

inline arrow::Result<std::shared_ptr<arrow::Tensor>>
TableColumnToInt64Tensor(
    const std::shared_ptr<arrow::Table> &table,
    int index)
{
    if (!table)
    {
        return arrow::Status::Invalid("Table is null");
    }
    if (index < 0 || index >= table->num_columns())
    {
        return arrow::Status::Invalid(
            "Invalid column index: ", index);
    }

    ARROW_ASSIGN_OR_RAISE(
        arrow::Datum casted,
        arrow::compute::Cast(
            arrow::Datum(table->column(index)),
            arrow::int64()));

    auto column = casted.chunked_array();
    auto casted_table = arrow::Table::Make(
        arrow::schema({
            table->field(index)->WithType(arrow::int64()),
        }),
        {column},
        table->num_rows());

    ARROW_ASSIGN_OR_RAISE(
        auto tensor,
        casted_table->ToTensor(false, true));
    return tensor;
}

inline arrow::Result<std::string>
GetXGBoostFeatureType(
    const DataSchema &schema,
    int column_index)
{
    if (column_index < 0 ||
        static_cast<std::size_t>(column_index) >= schema.type.size())
    {
        return arrow::Status::Invalid(
            "GetXGBoostFeatureType: missing type for column ",
            column_index);
    }

    switch (schema.type[column_index])
    {
    case FeatureSpec::Categorical:
        return "c";
    case FeatureSpec::Indicator:
        return "i";
    case FeatureSpec::Quantitative:
        return "q";
    case FeatureSpec::NonFeature:
        return arrow::Status::Invalid(
            "GetXGBoostFeatureType: column is not a feature: ",
            column_index);

    default:
        return arrow::Status::Invalid(
            "GetXGBoostFeatureType: Unknown FeatureSpec");
    }
}

inline bool CreatePrimitiveFromArrowTable(Primitive &prim,
                                          const std::shared_ptr<arrow::Table> &table,
                                          const DataSchema &schema,
                                          const std::vector<int> &feature_cols_index
                                          // TODO(multi-target): 当前只支持一个 target index。
)
{
    if (!table)
    {
        std::cerr << "CreatePrimitiveFromArrowTable: table is null\n";
        return false;
    }

    if (schema.type.size() !=
        static_cast<std::size_t>(table->num_columns()))
    {
        std::cerr << "CreatePrimitiveFromArrowTable: column type count mismatch: "
                  << schema.type.size() << " types for "
                  << table->num_columns() << " columns\n";
        return false;
    }

    if (schema.target < 0 || schema.target >= table->num_columns())
    {
        std::cerr << "CreatePrimitiveFromArrowTable: invalid target index: "
                  << schema.target << '\n';
        return false;
    }

    if (schema.identifier < 0 ||
        schema.identifier >= table->num_columns())
    {
        std::cerr << "CreatePrimitiveFromArrowTable: invalid identifier index: "
                  << schema.identifier << '\n';
        return false;
    }

    prim.n = static_cast<unsigned int>(table->num_rows());
    prim.p = static_cast<unsigned int>(feature_cols_index.size());
    const std::size_t count =
        static_cast<std::size_t>(prim.n) * prim.p;

    arrow::Result<std::shared_ptr<arrow::Tensor>> feature_tensor_result =
        TableColsToTensor(table, feature_cols_index, true);
    if (!feature_tensor_result.ok())
    {
        std::cerr << "CreatePrimitiveFromArrowTable: feature tensor wrong";
        return false;
    }
    std::shared_ptr<arrow::Tensor> feature_tensor = *feature_tensor_result;
    const float *feature_value =
        reinterpret_cast<const float *>(feature_tensor->raw_data());
    prim.X.assign(feature_value, feature_value + count);

    std::vector<int> target_cols_index_input = {schema.target};
    arrow::Result<std::shared_ptr<arrow::Tensor>> target_tensor_result =
        TableColsToTensor(table, target_cols_index_input, false);
    if (!target_tensor_result.ok())
    {
        std::cerr << "CreatePrimitiveFromArrowTable: col tensor wrong";
        return false;
    }
    std::shared_ptr<arrow::Tensor> target_tensor = *target_tensor_result;
    const float *target_value =
        reinterpret_cast<const float *>(target_tensor->raw_data());
    prim.y.assign(target_value, target_value + static_cast<size_t>(prim.n));

    arrow::Result<std::shared_ptr<arrow::Tensor>> identifier_tensor_result =
        TableColumnToInt64Tensor(table, schema.identifier);
    if (!identifier_tensor_result.ok())
    {
        std::cerr << "CreatePrimitiveFromArrowTable: identifier tensor wrong: "
                  << identifier_tensor_result.status().ToString() << '\n';
        return false;
    }
    std::shared_ptr<arrow::Tensor> identifier_tensor =
        *identifier_tensor_result;
    const auto *identifier_values =
        reinterpret_cast<const std::int64_t *>(
            identifier_tensor->raw_data());
    prim.identifiers.assign(
        identifier_values,
        identifier_values + prim.n);

    prim.feature_names.clear();
    prim.feature_types.clear();
    prim.feature_names.reserve(feature_cols_index.size());
    prim.feature_types.reserve(feature_cols_index.size());

    for (const int column_index : feature_cols_index)
    {
        arrow::Result<std::string> result_type =
            GetXGBoostFeatureType(schema, column_index);

        if (!result_type.ok())
        {
            std::cerr << "CreatePrimitiveFromArrowTable: "
                      << result_type.status().ToString() << '\n';
            return false;
        }

        prim.feature_names.push_back(
            table->field(column_index)->name());
        prim.feature_types.push_back(std::move(*result_type));
    }

    return true;
}

#endif
