#ifndef MODEL_H
#define MODEL_H

#include <algorithm>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "primitive.h"
#include "xgboost/c_api.h"

inline bool buildXGBoostInput(Primitive &prim, DMatrixHandle &dmatrix_out)
{
    DMatrixHandle dmat = nullptr;
    dmatrix_out = nullptr;

    const std::size_t count =
        static_cast<std::size_t>(prim.n) * prim.p;

    if (prim.n == 0 || prim.p == 0 ||
        prim.X.size() != count ||
        prim.y.size() != prim.n ||
        prim.feature_names.size() != prim.p ||
        prim.feature_types.size() != prim.p)
    {
        std::cerr << "buildXGBoostInput: invalid Primitive sizes\n";
        return false;
    }

    const int result = XGDMatrixCreateFromMat(
        prim.X.data(),
        static_cast<bst_ulong>(prim.n),
        static_cast<bst_ulong>(prim.p),
        std::numeric_limits<float>::quiet_NaN(),
        &dmat);
    if (result != 0)
    {
        std::cerr << XGBGetLastError() << '\n';
        return false;
    }

    std::vector<const char *> names;
    std::vector<const char *> types;

    names.reserve(prim.feature_names.size());
    types.reserve(prim.feature_types.size());

    for (const auto &name : prim.feature_names)
    {
        names.push_back(name.c_str());
    }

    for (const auto &type : prim.feature_types)
    {
        types.push_back(type.c_str());
    }

    if (XGDMatrixSetFloatInfo(
            dmat,
            "label",
            prim.y.data(),
            static_cast<bst_ulong>(prim.n)) != 0 ||
        XGDMatrixSetStrFeatureInfo(
            dmat,
            "feature_name",
            names.data(),
            static_cast<bst_ulong>(prim.p)) != 0 ||
        XGDMatrixSetStrFeatureInfo(
            dmat,
            "feature_type",
            types.data(),
            static_cast<bst_ulong>(prim.p)) != 0)
    {
        std::cerr << "buildXGBoostInput: "
                  << XGBGetLastError() << '\n';
        XGDMatrixFree(dmat);
        return false;
    }

    dmatrix_out = dmat;

    return true;
}

inline bool trainXGBooster(
    DMatrixHandle train,
    DMatrixHandle valid,
    int rounds,
    const std::vector<std::pair<std::string, std::string>> &params,
    BoosterHandle &booster_out)
{
    booster_out = nullptr;
    if (!train || rounds <= 0)
    {
        std::cerr << "trainXGBoost: invalid train DMatrix or rounds\n";
        return false;
    }
    // booster 是训练好的 xgboost 模型句柄
    BoosterHandle booster = nullptr;

    DMatrixHandle eval_matrices[] = {
        train,
        valid,
    };
    const char *eval_names[] = {
        "train",
        "valid",
    };

    const bst_ulong eval_count =
        valid ? 2 : 1;

    const bst_ulong create_count =
        valid ? 2 : 1;

    if (XGBoosterCreate(
            eval_matrices,
            create_count,
            &booster) != 0)
    {
        std::cerr << "trainXGBoost: "
                  << XGBGetLastError() << '\n';
        return false;
    }

    for (const auto &[name, value] : params)
    {
        if (XGBoosterSetParam(
                booster,
                name.c_str(),
                value.c_str()) != 0)
        {
            std::cerr << "trainXGBoost: failed to set "
                      << name << ": "
                      << XGBGetLastError() << '\n';
            XGBoosterFree(booster);
            return false;
        }
    }

    for (int iter = 0; iter < rounds; ++iter)
    {
        if (XGBoosterUpdateOneIter(
                booster,
                iter,
                train) != 0)
        {
            std::cerr << "trainXGBoost: "
                      << XGBGetLastError() << '\n';
            XGBoosterFree(booster);
            return false;
        }

        const char *eval_result = nullptr;

        if (XGBoosterEvalOneIter(
                booster,
                iter,
                eval_matrices,
                eval_names,
                eval_count,
                &eval_result) != 0)
        {
            std::cerr << "trainXGBoost: evaluation failed:"
                      << XGBGetLastError() << '\n';
            XGBoosterFree(booster);
            return false;
        }

        std::cout << '[' << iter << "] "
                  << eval_result << "\n";
    }

    booster_out = booster;
    return true;
}

inline bool predictXGBooster(
    BoosterHandle booster,
    DMatrixHandle dmt,
    std::vector<float> &prediction,
    std::vector<bst_ulong> &shape)
{
    prediction.clear();
    shape.clear();

    if (!booster || !dmt)
    {
        std::cerr << "predictXGBoost: invalid handle\n";
        return false;
    }

    const char *config = R"({
        "type": 0,
        "training": false,
        "iteration_begin": 0,
        "iteration_end": 0,
        "strict_shape": true
    })";

    const bst_ulong *shape_ptr = nullptr;
    bst_ulong dim = 0;
    const float *result = nullptr;

    if (XGBoosterPredictFromDMatrix(
            booster,
            dmt,
            config,
            &shape_ptr,
            &dim,
            &result) != 0)

    {
        std::cerr << "predictXGBoost: "
                  << XGBGetLastError() << "\n";
        return false;
    }

    if (!shape_ptr || dim == 0 || !result)
    {
        std::cerr << "predictXGBoost: invalid output\n";
        return false;
    }

    shape.assign(shape_ptr, shape_ptr + dim);

    std::size_t count = 1;
    for (const bst_ulong size : shape)
    {
        count *= static_cast<std::size_t>(size);
    }

    prediction.assign(result, result + count);
    return true;
}

inline bool shapXGBoost(BoosterHandle booster,
                 DMatrixHandle dmat,
                 std::size_t rows,
                 std::size_t features,
                 std::vector<float> &contributions,
                 std::vector<bst_ulong> &shape)
{
    const std::size_t expected_count =
        rows * (features + 1);

    contributions.assign(expected_count, 0.0f);
    shape = {
        static_cast<bst_ulong>(rows),
        static_cast<bst_ulong>(features + 1)
    };

    if (!booster || !dmat)
    {
        std::cerr << "shapXGBoost: invalid handle\n";
        return false;
    }

    bst_ulong count = 0;
    const float *result = nullptr;

    if (XGBoosterPredict(
            booster,
            dmat,
            /*option_mask=*/4,
            /*ntree_limit=*/0,
            /*training=*/0,
            &count,
            &result) != 0)
    {
        std::cerr << "shapXGBoost: "
                  << XGBGetLastError() << '\n';
        return false;
    }

    if (!result || count == 0)
    {
        std::cerr << "shapXGBoost: invalid output\n";
        return false;
    }

    if (count != expected_count)
    {
        std::cerr << "shapXGBoost: count=" << count
                  << ", expected=" << expected_count << '\n';
        return false;
    }

    std::copy(
        result,
        result + static_cast<std::size_t>(count),
        contributions.begin());
    return true;
}

inline bool saveXGBoost(
    BoosterHandle booster,
    const std::string &path)
{
    if (!booster || path.empty())
    {
        std::cerr << "saveXGBoost: invalid booster or path\n";
        return false;
    }

    if (XGBoosterSaveModel(
            booster,
            path.c_str()) != 0)
    {
        std::cerr << "saveXGBoost: "
                  << XGBGetLastError() << '\n';
        return false;
    }

    return true;
}

#endif
