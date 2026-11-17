#ifndef XG_RESOURCE_H
#define XG_RESOURCE_H

#include <memory>

#include "xgboost/c_api.h"

struct XGDMatrixDeleter
{
    void operator()(DMatrixHandle handle) const noexcept
    {
        if (handle)
        {
            XGDMatrixFree(handle);
        }
    }
};

struct XGBoosterDeleter
{
    void operator()(BoosterHandle handle) const noexcept
    {
        if (handle)
        {
            XGBoosterFree(handle);
        }
    }
};

using UniqueDMatrix =
    std::unique_ptr<void, XGDMatrixDeleter>;

using UniqueBooster =
    std::unique_ptr<void, XGBoosterDeleter>;

#endif
