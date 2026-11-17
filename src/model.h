#ifndef MODEL_H
#define MODEL_H

#include <algorithm>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "primitive.h"
#include "xgresource.h"
#include "xgboost/c_api.h"

#define XG_ERROR_CHECK(expression)                                      \
    do                                                                  \
    {                                                                   \
        if ((expression) != 0)                                          \
        {                                                               \
            std::cerr << __func__ << ": " #expression << ": "           \
                      << XGBGetLastError() << '\n';                     \
            return false;                                               \
        }                                                               \
    } while (false)

inline bool buildXGBoostInput(
    Primitive &prim,
    UniqueDMatrix &dmatrix_out)
{
    dmatrix_out.reset();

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

    DMatrixHandle raw_dmatrix = nullptr;
    XG_ERROR_CHECK(XGDMatrixCreateFromMat(
        prim.X.data(),
        static_cast<bst_ulong>(prim.n),
        static_cast<bst_ulong>(prim.p),
        std::numeric_limits<float>::quiet_NaN(),
        &raw_dmatrix));

    UniqueDMatrix dmatrix(raw_dmatrix);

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

    XG_ERROR_CHECK(XGDMatrixSetFloatInfo(
            dmatrix.get(),
            "label",
            prim.y.data(),
            static_cast<bst_ulong>(prim.n)));

    XG_ERROR_CHECK(XGDMatrixSetStrFeatureInfo(
            dmatrix.get(),
            "feature_name",
            names.data(),
            static_cast<bst_ulong>(prim.p)));

    XG_ERROR_CHECK(XGDMatrixSetStrFeatureInfo(
            dmatrix.get(),
            "feature_type",
            types.data(),
            static_cast<bst_ulong>(prim.p)));

    dmatrix_out = std::move(dmatrix);

    return true;
}

inline bool trainXGBooster(
    const UniqueDMatrix &train,
    const UniqueDMatrix &valid,
    int rounds,
    const std::vector<std::pair<std::string, std::string>> &params,
    UniqueBooster &booster_out)
{
    booster_out.reset();
    if (!train || rounds <= 0)
    {
        std::cerr << "trainXGBoost: invalid train DMatrix or rounds\n";
        return false;
    }
    BoosterHandle raw_booster = nullptr;

    DMatrixHandle eval_matrices[] = {
        train.get(),
        valid.get(),
    };
    const char *eval_names[] = {
        "train",
        "valid",
    };

    const bst_ulong eval_count =
        valid ? 2 : 1;

    const bst_ulong create_count =
        valid ? 2 : 1;

    XG_ERROR_CHECK(XGBoosterCreate(
            eval_matrices,
            create_count,
            &raw_booster));

    UniqueBooster booster(raw_booster);

    for (const auto &[name, value] : params)
    {
        XG_ERROR_CHECK(XGBoosterSetParam(
                booster.get(),
                name.c_str(),
                value.c_str()));
    }

    for (int iter = 0; iter < rounds; ++iter)
    {
        XG_ERROR_CHECK(XGBoosterUpdateOneIter(
                booster.get(),
                iter,
                train.get()));

        const char *eval_result = nullptr;

        XG_ERROR_CHECK(XGBoosterEvalOneIter(
                booster.get(),
                iter,
                eval_matrices,
                eval_names,
                eval_count,
                &eval_result));

        std::cout << '[' << iter << "] "
                  << eval_result << "\n";
    }

    booster_out = std::move(booster);
    return true;
}

struct XGBoostPredictConfig
{
    int type = 0;
    bool training = false;
    int iteration_begin = 0;
    int iteration_end = 0;
    bool strict_shape = true;

    std::string ToJsonString() const
    {
        std::ostringstream out;
        out << "{"
            << "\"type\":" << type << ","
            << "\"training\":"
            << (training ? "true" : "false") << ","
            << "\"iteration_begin\":" << iteration_begin << ","
            << "\"iteration_end\":" << iteration_end << ","
            << "\"strict_shape\":"
            << (strict_shape ? "true" : "false")
            << "}";

        return out.str();
    }
};

inline bool predictXGBooster(
    const UniqueBooster &booster,
    const UniqueDMatrix &dmt,
    std::vector<float> &prediction,
    std::vector<bst_ulong> &shape,
    std::string config = XGBoostPredictConfig{}.ToJsonString())
{
    prediction.clear();
    shape.clear();

    if (!booster || !dmt)
    {
        std::cerr << "predictXGBoost: invalid handle\n";
        return false;
    }

    const bst_ulong *shape_ptr = nullptr;
    bst_ulong dim = 0;
    const float *result = nullptr;

    XG_ERROR_CHECK(XGBoosterPredictFromDMatrix(
            booster.get(),
            dmt.get(),
            config.c_str(),
            &shape_ptr,
            &dim,
            &result));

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

inline bool shapXGBoost(const UniqueBooster &booster,
                        const UniqueDMatrix &dmat,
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
        static_cast<bst_ulong>(features + 1)};

    if (!booster || !dmat)
    {
        std::cerr << "shapXGBoost: invalid handle\n";
        return false;
    }

    bst_ulong count = 0;
    const float *result = nullptr;

    XG_ERROR_CHECK(XGBoosterPredict(
            booster.get(),
            dmat.get(),
            /*option_mask=*/4,
            /*ntree_limit=*/0,
            /*training=*/0,
            &count,
            &result));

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
    const UniqueBooster &booster,
    const std::string &path)
{
    if (!booster || path.empty())
    {
        std::cerr << "saveXGBoost: invalid booster or path\n";
        return false;
    }

    XG_ERROR_CHECK(XGBoosterSaveModel(
            booster.get(),
            path.c_str()));

    return true;
}

#endif
