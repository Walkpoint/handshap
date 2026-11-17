#ifndef MODEL_H
#define MODEL_H

#include <iostream>
#include <limits>
#include <vector>

#include "primitive.h"
#include "xgboost/c_api.h"

bool buildXGBoostInput(Primitive &prim, DMatrixHandle &dmatrix_out)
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


#endif
