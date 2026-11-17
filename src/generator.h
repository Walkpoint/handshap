#ifndef GENERATOR_H
#define GENERATOR_H

#include <cctype>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include <arrow/api.h>

inline bool isCppIdentifier(const std::string &name)
{
    if (name.empty())
    {
        return false;
    }

    const auto first = static_cast<unsigned char>(name.front());
    if (!std::isalpha(first) && first != '_')
    {
        return false;
    }

    for (const char ch : name)
    {
        const auto value = static_cast<unsigned char>(ch);
        if (!std::isalnum(value) && value != '_')
        {
            return false;
        }
    }

    return true;
}

inline std::string escapeCppString(const std::string &value)
{
    std::string result;
    result.reserve(value.size());

    for (const char ch : value)
    {
        switch (ch)
        {
        case '\\':
            result += "\\\\";
            break;
        case '"':
            result += "\\\"";
            break;
        case '\n':
            result += "\\n";
            break;
        case '\r':
            result += "\\r";
            break;
        case '\t':
            result += "\\t";
            break;
        default:
            result += ch;
            break;
        }
    }

    return result;
}

inline bool generatorNames(
    const std::shared_ptr<arrow::Table> &table,
    const std::string &output_path)
{
    if (!table)
    {
        std::cerr << "generatorNames: table is null\n";
        return false;
    }

    std::vector<std::string> names;
    std::unordered_set<std::string> seen;

    for (int i = 0; i < table->num_columns(); i++)
    {
        const std::string &name = table->field(i)->name();

        if (!isCppIdentifier(name))
        {
            std::cerr << "generatorNames: invalid column name: "
                      << name << '\n';
            return false;
        }

        if (!seen.insert(name).second)
        {
            std::cerr << "generatorNames: duplicate column name: "
                      << name << '\n';
            return false;
        }

        names.push_back(name);
    }

    if (names.empty())
    {
        std::cerr << "generatorNames: table has no columns\n";
        return false;
    }

    std::ofstream out(output_path, std::ios::trunc);
    if (!out)
    {
        std::cerr << "generatorNames: cannot write: "
                  << output_path << '\n';
        return false;
    }

    out << "#pragma once\n\n";
    out << "#include <array>\n";
    out << "#include <cstddef>\n";
    out << "#include <string_view>\n\n";
    out << "namespace columns\n{\n\n";
    out << "enum class Column : std::size_t\n{\n";

    for (const auto &name : names)
    {
        out << "    " << name << ",\n";
    }

    out << "    Count\n";
    out << "};\n\n";
    out << "inline constexpr std::size_t ColumnCount =\n";
    out << "    static_cast<std::size_t>(Column::Count);\n\n";
    out << "inline constexpr std::array<std::string_view, ColumnCount> ColumnNames = {\n";

    for (const auto &name : names)
    {
        out << "    \"" << escapeCppString(name) << "\",\n";
    }

    out << "};\n\n";
    out << "constexpr std::size_t ToIndex(Column column)\n";
    out << "{\n";
    out << "    return static_cast<std::size_t>(column);\n";
    out << "}\n\n";
    out << "constexpr std::string_view ColumnName(Column column)\n";
    out << "{\n";
    out << "    return ColumnNames[ToIndex(column)];\n";
    out << "}\n\n";
    out << "} // namespace columns\n";

    out.close();
    if (!out)
    {
        std::cerr << "generatorNames: failed while writing: "
                  << output_path << '\n';
        return false;
    }

    return true;
}

#endif
