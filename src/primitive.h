#ifndef PRIMITIVE_H
#define PRIMITIVE_H

#include <algorithm>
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
    std::vector<std::string> feature_names;
    std::vector<std::string> feature_types;
};

arrow::Result<std::shared_ptr<arrow::ChunkedArray>>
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

arrow::Result<std::shared_ptr<arrow::Tensor>>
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

arrow::Result<std::string>
GetXGBoostFeatureType(
    const std::shared_ptr<arrow::Table> &table,
    const int &index)
{
    const std::shared_ptr<arrow::Field> field = table->field(index);
    const std::shared_ptr<const arrow::KeyValueMetadata> metadata = field->metadata();

    if (!metadata)
    {
        return arrow::Status::Invalid(
            "GetXGBoostFeatureType: Missing metadata for feature: ", field->name());
    }

    constexpr std::string_view key = "xgboost.feature_type";

    if (!metadata->Contains(key))
    {
        return arrow::Status::Invalid(
            "Missing xgboost.feature_type for feature: ",
            field->name());
    }

    ARROW_ASSIGN_OR_RAISE(
        std::string feature_type,
        metadata->Get(key));

    if (feature_type != "q" &&
        feature_type != "i" &&
        feature_type != "c")
    {
        return arrow::Status::Invalid(
            "Invalid xgboost.feature_type: ", feature_type,
            " for feature: ", field->name());
    }

    return feature_type;
}

bool CreatePrimitiveFromArrowTable(Primitive &prim,
                                   std::shared_ptr<arrow::Table> &table,
                                   std::vector<int> &feature_cols_index,
                                   // TODO(multi-target): 当前只支持一个 target index。
                                   int target_cols_index)
{
    if (!table)
    {
        std::cerr << "CreatePrimitiveFromArrowTable: table is null\n";
        return false;
    }

    if (std::find(feature_cols_index.begin(),
                  feature_cols_index.end(),
                  target_cols_index) != feature_cols_index.end())
    {
        std::cerr << "CreatePrimitiveFromArrowTable: "
                  << "target cannot be a feature\n";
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

    std::vector<int> target_cols_index_input = {target_cols_index};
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

    prim.feature_names.resize(feature_cols_index.size());
    for (std::size_t i = 0; i < feature_cols_index.size(); ++i)
    {
        prim.feature_names[i] = table->field(feature_cols_index[i])->name();
    }

    prim.feature_types.clear();
    for (const auto &index : feature_cols_index)
    {
        arrow::Result<std::string> resule_type = GetXGBoostFeatureType(table, index);

        if (!resule_type.ok())
        {
            std::cerr << "CreatePrimitiveFromArrowTable: Fail to get feature type";
            return false;
        }

        std::string type = *resule_type;
        prim.feature_types.push_back(std::move(type));
    }

    return true;
}

#endif
