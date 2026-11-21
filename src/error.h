#ifndef ERROR_H
#define ERROR_H

#include <iostream>

#define XG_ERROR_CHECK(expression)                            \
    do                                                        \
    {                                                         \
        if ((expression) != 0)                                \
        {                                                     \
            std::cerr << __func__ << ": " #expression << ": " \
                      << XGBGetLastError() << '\n';           \
            return false;                                     \
        }                                                     \
    } while (false)

#define APP_ERROR_CHECK(expression)                   \
    do                                                \
    {                                                 \
        if (!(expression))                            \
        {                                             \
            std::cerr << __func__ << ": " #expression \
                      << " failed\n";                 \
            return false;                             \
        }                                             \
    } while (false)

#define APP_ARROW_CHECK(result)                           \
    do                                                    \
    {                                                     \
        auto &&arrow_result = (result);                   \
        if (!arrow_result.ok())                           \
        {                                                 \
            std::cerr << __func__ << ": "                 \
                      << arrow_result.status().ToString() \
                      << '\n';                            \
            return false;                                 \
        }                                                 \
    } while (false)

#define APP_ERROR_LOG(message)            \
    do                                    \
    {                                     \
        std::cerr << __func__ << ": "     \
                  << message << '\n';     \
        return false;                     \
    } while (false)

#endif
