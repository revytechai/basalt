// src/program/cli/backend_flags.hpp - what a start on a backend other than CUDA does with each flag it is given (data/vulkan-flags.toml, written into backend_flags.inc):
// honoured, harmless to ignore (one notice line says why), or refused by name. No CUDA header.
#pragma once

#include <string>
#include <vector>

namespace basalt::program::cli {

enum class FlagClass { Honoured, Harmless, Refused };
enum class FlagCheck { None, Kv, Gpu };   ///< a value check on a flag the start honours for some values only

struct BackendFlag {
    const char* flag;     ///< "--rope-scaling"
    FlagClass cls;
    FlagCheck check;
    const char* text;     ///< the notice (harmless), the reason (refused) or where it is read (honoured)
};

/// The class of `flag` ("--spec"), or null for a flag the table does not have (a flag added without classifying it).
const BackendFlag* find_backend_flag(const std::string& flag);
/// Every flag of the table, in the file's order.
const std::vector<BackendFlag>& backend_flags();

struct StartFlagVerdict {
    std::vector<std::string> notices;    ///< one line per harmless flag given: "--spec: ignored on the vulkan backend: <why>"
    std::vector<std::string> refusals;   ///< one line per refused flag given, naming it and why; the start stops with exit 2 when any
};

/// The flags the user gave (spellings as the engine's table has them, each once or more), judged for a start on `backend`. `kv` and `gpu` are the values of --kv and --gpu
/// where given. `auto_reason` is non-empty when --backend auto chose this backend because CUDA is not usable: every refusal then says so, so a refused flag is never a silently
/// different result of a fallback.
StartFlagVerdict check_start_flags(const std::vector<std::string>& given, const std::string& kv, const std::string& gpu, const std::string& backend, const std::string& auto_reason);

}  // namespace basalt::program::cli
