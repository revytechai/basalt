// src/backend/plan_json.cpp - the plan answer of a start on the chosen backend (backend/plan_json.hpp).
#include "basalt/backend/plan_json.hpp"

#include <cstdio>

namespace basalt::backend {

namespace {

std::string quote(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if ((unsigned char) c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", (unsigned) (unsigned char) c); o += b; }
        else o += c;
    }
    return o + "\"";
}

}  // namespace

std::string plan_json(const BackendChoice& c, const PlanFacts& f) {
    const bool chosen = !c.name.empty();
    const std::string token = chosen ? c.name + ":" + std::to_string(c.device.index < 0 ? 0 : c.device.index) : std::string();
    std::string cards, notes;
    if (chosen) cards = "{\"visible\":0,\"token\":" + quote(token) + ",\"smi\":-1,\"name\":" + quote(c.device.name) + "}";
    for (const std::string& l : c.log) notes += (notes.empty() ? "" : ",") + quote(l);
    std::string out = "{";
    if (!f.arch.empty())
        out += "\"arch\":" + quote(f.arch) + ",\"model\":" + quote(f.model) + ",\"community_kv\":" + quote(f.community_kv) + ",\"quality_flags\":" + quote(f.quality_flags) +
               ",\"quality_window\":\"" + std::to_string(f.quality_window) + "\",\"lossy\":" + quote(f.lossy) + (f.kv_json.empty() ? std::string() : ",\"kv\":" + f.kv_json) +
               ",\"spec\":" + (f.spec == kSpecAtStart ? std::string("null") : std::to_string(f.spec)) + ",\"max_context\":" + std::to_string(f.max_context) + ",";
    out += "\"devices\":" + quote(token) + ",\"cards\":[" + cards + "],\"mode\":\"\",\"shares\":[],\"notes\":[" + notes + "],\"warning\":\"\",\"error\":" + quote(c.error) +
           ",\"visible_count\":" + std::to_string(chosen ? 1 : 0) + (f.memory_json.empty() ? std::string() : ",\"memory\":" + f.memory_json) + "}";
    return out;
}

}  // namespace basalt::backend
