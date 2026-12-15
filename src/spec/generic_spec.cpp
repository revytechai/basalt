// src/spec/generic_spec.cpp - generic speculative decoding (2823), the same for every model. See generic_spec.hpp.
#include "spec/generic_spec.hpp"

#include <functional>

#include <algorithm>
#include <cmath>
#include <charconv>
#include <cstdint>
#include <map>

namespace basalt::spec {

namespace {


std::string list_names(const std::vector<DrafterDecl>& v) {
    std::string s;
    for (const DrafterDecl& d : v) {
        if (!s.empty()) s += ", ";
        s += d.name;
    }
    return s;
}

SpecChoice none_choice(const std::string& why) {
    SpecChoice c;
    c.log = "spec: none: " + why;
    return c;
}

// ---- a small JSON reader, enough for a drafter's config.json ---------------------------------------------------
struct Json {
    enum class T { Null, Bool, Num, Str, Arr, Obj } t = T::Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;
    const Json* get(const std::string& k) const {
        if (t != T::Obj) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};


using Field = std::function<const Json*(const char*)>;
struct Parser {
    const std::string& s;
    size_t i = 0;
    std::string err;
    explicit Parser(const std::string& in) : s(in) {}
    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    }
    bool fail(const char* m) {
        if (err.empty()) err = std::string("json: ") + m + " at byte " + std::to_string(i);
        return false;
    }
    bool escape(std::string& out) {
        if (i >= s.size()) return fail("cut escape");
        const char e = s[i++];
        switch (e) {
            case '"': case '\\': case '/': out += e; return true;
            case 'n': out += '\n'; return true;
            case 't': out += '\t'; return true;
            case 'r': out += '\r'; return true;
            case 'b': out += '\b'; return true;
            case 'f': out += '\f'; return true;
            case 'u': return unicode(out);
            default: return fail("bad escape");
        }
    }
    bool unicode(std::string& out) {
        if (i + 4 > s.size()) return fail("cut \\u");
        unsigned v = 0;
        for (int k = 0; k < 4; ++k) {
            const char h = s[i++];
            const int d = hex_digit(h);
            if (d < 0) return fail("bad \\u");
            v = v * 16 + (unsigned) d;
        }
        if (v >= 0x80) return fail("non-ASCII \\u escape (config keys and names are ASCII)");
        out += (char) v;
        return true;
    }
    static int hex_digit(char h) {
        if (h >= '0' && h <= '9') return h - '0';
        if (h >= 'a' && h <= 'f') return h - 'a' + 10;
        if (h >= 'A' && h <= 'F') return h - 'A' + 10;
        return -1;
    }
    bool string(std::string& out) {
        if (i >= s.size() || s[i] != '"') return fail("expected a string");
        ++i;
        while (i < s.size() && s[i] != '"') {
            const char c = s[i++];
            if (c != '\\') {
                out += c;
            } else if (!escape(out)) {
                return false;
            }
        }
        if (i >= s.size()) return fail("unterminated string");
        ++i;
        return true;
    }
    // Reads comma-separated items until `close`, calling `item` for each.
    template <class F> bool items(char close, F item) {
        ws();
        if (i < s.size() && s[i] == close) { ++i; return true; }
        for (;;) {
            if (!item()) return false;
            ws();
            if (i < s.size() && s[i] == ',') { ++i; continue; }
            if (i < s.size() && s[i] == close) { ++i; return true; }
            return fail("expected , or a closing bracket");
        }
    }
    bool object(Json& j, int depth) {
        ++i;
        j.t = Json::T::Obj;
        return items('}', [&]() {
            ws();
            std::string k;
            if (!string(k)) return false;
            ws();
            if (i >= s.size() || s[i] != ':') return fail("expected :");
            ++i;
            Json v;
            if (!value(v, depth + 1)) return false;
            j.obj[k] = std::move(v);
            return true;
        });
    }
    bool array(Json& j, int depth) {
        ++i;
        j.t = Json::T::Arr;
        return items(']', [&]() {
            Json v;
            if (!value(v, depth + 1)) return false;
            j.arr.push_back(std::move(v));
            return true;
        });
    }
    bool keyword(Json& j) {
        if (s.compare(i, 4, "true") == 0) { i += 4; j.t = Json::T::Bool; j.b = true; return true; }
        if (s.compare(i, 5, "false") == 0) { i += 5; j.t = Json::T::Bool; j.b = false; return true; }
        if (s.compare(i, 4, "null") == 0) { i += 4; return true; }
        return false;
    }
    bool number(Json& j) {
        // JSON numbers: ["-"] digits, no leading '+', '.', hex or blanks
        size_t d0 = i + (i < s.size() && s[i] == '-' ? 1 : 0);
        if (d0 >= s.size() || s[d0] < '0' || s[d0] > '9') return fail("unexpected character");
        // from_chars reads '.' whatever LC_NUMERIC is (strtod would not)
        double d = 0;
        const auto fr = std::from_chars(s.data() + i, s.data() + s.size(), d);
        if (fr.ec == std::errc::result_out_of_range) return fail("number out of range");
        const char* const end = fr.ptr;
        if (end == s.data() + i) return fail("unexpected character");
        i = (size_t) (end - s.data());
        j.t = Json::T::Num;
        j.num = d;
        return true;
    }
    bool value(Json& j, int depth) {
        if (depth > 64) return fail("too deep");
        ws();
        if (i >= s.size()) return fail("unexpected end");
        const char c = s[i];
        if (c == '{') return object(j, depth);
        if (c == '[') return array(j, depth);
        if (c == '"') {
            j.t = Json::T::Str;
            return string(j.str);
        }
        if (keyword(j)) return true;
        return number(j);
    }
};

bool as_int(const Json* j, int& out) {
    if (!j || j->t != Json::T::Num) return false;
    if (j->num != std::floor(j->num) || std::fabs(j->num) > 1e9) return false;
    out = (int) j->num;
    return true;
}

bool is_dspark_arch(const Json& root) {
    const Json* arch = root.get("architectures");
    if (!arch || arch->t != Json::T::Arr) return false;
    for (const Json& a : arch->arr)
        if (a.t == Json::T::Str && a.str == "DSparkDraftModel") return true;
    return false;
}

bool read_taps(const Json* taps, std::vector<int>& out) {
    if (!taps || taps->t != Json::T::Arr || taps->arr.empty()) return false;
    for (const Json& t : taps->arr) {
        int v = 0;
        if (!as_int(&t, v) || v < 0) return false;
        out.push_back(v);
    }
    for (size_t k = 1; k < out.size(); ++k)
        if (out[k] <= out[k - 1]) return false;
    return true;
}

constexpr size_t kMaxConfigBytes = 1u << 20;

bool read_geometry(const Field& field, DSparkConfig& c,
                   std::string& err) {
    struct Req { const char* key; int* dst; int max; } reqs[] = {
        {"hidden_size", &c.hidden, 1 << 20}, {"num_hidden_layers", &c.layers, 1024},
        {"num_attention_heads", &c.heads, 4096}, {"num_key_value_heads", &c.kv_heads, 4096},
        {"head_dim", &c.head_dim, 4096}, {"vocab_size", &c.vocab, 1 << 24}, {"block_size", &c.decl.block_size, 64},
    };
    for (const Req& r : reqs) {
        if (!as_int(field(r.key), *r.dst) || *r.dst <= 0 || *r.dst > r.max) {
            err = std::string("dspark config: missing or bad ") + r.key + " (1 to " + std::to_string(r.max) + ")";
            return false;
        }
    }
    if (c.heads % c.kv_heads != 0) { err = "dspark config: num_attention_heads is not a multiple of num_key_value_heads"; return false; }
    return true;
}

bool read_head_sizes(const Field& field, DSparkConfig& c, std::string& err) {
    if (const Json* m = field("markov_rank")) {
        if (!as_int(m, c.markov_rank) || c.markov_rank < 0 || c.markov_rank > 65536) {
            err = "dspark config: bad markov_rank";
            return false;
        }
    }
    if (const Json* m = field("mask_token_id")) {
        if (!as_int(m, c.mask_token_id) || c.mask_token_id < 0 || c.mask_token_id >= c.vocab) {
            err = "dspark config: bad mask_token_id";
            return false;
        }
    }
    return true;
}

SpecChoice chosen(const DrafterDecl& d, const std::string& how) {
    SpecChoice c;
    c.enabled = true;
    c.method = d.method;
    c.drafter = d.name;
    c.k = d.block_size;
    c.log = "spec: " + d.method + ": drafter '" + d.name + "' " + how + ", k = " + std::to_string(d.block_size);
    return c;
}

bool usable(const DrafterDecl& d, const basalt::moe::PackIdentity& target) {
    return drafter_tied_to(d.target, target) && d.block_size > 0;
}

}  // namespace

bool drafter_tied_to(const basalt::moe::PackIdentity& drafter_target, const basalt::moe::PackIdentity& pack) {
    return !basalt::moe::is_unset(drafter_target) && !basalt::moe::is_unset(pack) && drafter_target == pack;
}

SpecChoice select_drafter(const SpecRequest& req, const basalt::moe::PackIdentity& target,
                          const std::vector<DrafterDecl>& found) {
    if (req.mode == SpecMode::Off) return none_choice("speculative decoding turned off");

    std::vector<DrafterDecl> sorted = found;
    std::sort(sorted.begin(), sorted.end(), [](const DrafterDecl& a, const DrafterDecl& b) { return a.name < b.name; });

    if (req.mode == SpecMode::Named) {
        const std::string found_list = sorted.empty() ? "none found" : "found: " + list_names(sorted);
        bool seen = false;
        for (const DrafterDecl& d : sorted) {
            if (d.name != req.name) continue;
            seen = true;
            if (usable(d, target)) return chosen(d, "picked explicitly");
        }
        SpecChoice c;
        if (seen) {
            c = none_choice("the drafter '" + req.name +
                            "' is not tied to this pack's identity or drafts no tokens; it was made for different"
                            " model files or is unusable. Use a matching drafter, or auto or off (" + found_list + ")");
        } else {
            c = none_choice("the drafter '" + req.name + "' was not found (" + found_list +
                            "); auto and off are the only keywords");
        }
        c.error = true;
        c.log.replace(0, std::string("spec: none:").size(), "spec: error:");
        return c;
    }

    for (const DrafterDecl& d : sorted) {
        if (!usable(d, target)) continue;
        return chosen(d, "found for this pack, used by default");
    }
    if (found.empty()) return none_choice("no drafter found for this pack");
    return none_choice("no compatible drafter for this pack (found: " + list_names(sorted) +
                       "; none is both tied to this pack's identity and drafting at least one token)");
}

bool greedy_accept(const int32_t* drafts, int k, const int32_t* picks, int n_picks, Verdict& out, std::string& err) {
    out = Verdict{};
    if (k < 0) { err = "greedy accept: negative k"; return false; }
    if (!picks) { err = "greedy accept: no target picks"; return false; }
    if ((int64_t) n_picks < (int64_t) k + 1) {
        err = "greedy accept: " + std::to_string(n_picks) + " target picks for " + std::to_string(k) +
              " drafts, need " + std::to_string(k + 1);
        return false;
    }
    if (k > 0 && !drafts) { err = "greedy accept: no drafts"; return false; }
    int a = 0;
    while (a < k && drafts[a] == picks[a]) ++a;
    out.accepted = a;
    for (int i = 0; i < a; ++i) out.committed.push_back(drafts[i]);
    out.committed.push_back(picks[a]);
    return true;
}

bool sampling_accept(const double* p, const double* q, const double* u, int k, SamplingVerdict& out, std::string& err) {
    out = SamplingVerdict{};
    if (k < 0) { err = "sampling accept: negative k"; return false; }
    if (k > 0 && (!p || !q || !u)) { err = "sampling accept: missing probabilities"; return false; }
    for (int i = 0; i < k; ++i) {
        if (!(q[i] > 0.0) || !std::isfinite(q[i]) || !(p[i] >= 0.0) || !std::isfinite(p[i])) {
            err = "sampling accept: bad probability at draft " + std::to_string(i);
            return false;
        }
        if (!(u[i] >= 0.0 && u[i] < 1.0)) {
            err = "sampling accept: u outside [0, 1] at draft " + std::to_string(i);
            return false;
        }
        if (u[i] < std::min(1.0, p[i] / q[i])) {
            ++out.accepted;
        } else {
            return true;
        }
    }
    out.all_accepted = true;
    return true;
}

bool residual_distribution(const double* p, const double* q, int vocab, std::vector<double>& out, std::string& err) {
    out.clear();
    if (!p || !q || vocab <= 0) { err = "residual: missing distribution"; return false; }
    for (int i = 0; i < vocab; ++i) {
        if (!std::isfinite(p[i]) || !std::isfinite(q[i]) || p[i] < 0.0 || q[i] < 0.0) {
            err = "residual: bad probability at entry " + std::to_string(i);
            return false;
        }
    }
    out.assign((size_t) vocab, 0.0);
    double sum = 0.0;
    for (int i = 0; i < vocab; ++i) {
        out[(size_t) i] = std::max(0.0, p[i] - q[i]);
        sum += out[(size_t) i];
    }
    if (!(sum > 0.0)) {
        sum = 0.0;
        for (int i = 0; i < vocab; ++i) {
            out[(size_t) i] = std::max(0.0, p[i]);
            sum += out[(size_t) i];
        }
    }
    if (!(sum > 0.0)) { err = "residual: the distribution is all zero"; out.clear(); return false; }
    for (double& v : out) v /= sum;
    return true;
}

bool expert_union(const int* picks, int n_tokens, int top_k, std::vector<ExpertUse>& out, std::string& err) {
    out.clear();
    if (n_tokens < 0 || top_k < 0) { err = "expert union: negative count"; return false; }
    if (n_tokens > 0 && top_k == 0) { err = "expert union: top_k is 0"; return false; }
    if (n_tokens > 0 && !picks) { err = "expert union: no picks"; return false; }
    std::map<int, std::vector<int>> by;
    for (int t = 0; t < n_tokens; ++t) {
        for (int j = 0; j < top_k; ++j) {
            const int e = picks[(size_t) t * (size_t) top_k + (size_t) j];
            if (e < 0) { err = "expert union: negative expert index"; out.clear(); return false; }
            std::vector<int>& rows = by[e];
            if (rows.empty() || rows.back() != t) rows.push_back(t);
        }
    }
    for (auto& kv : by) out.push_back(ExpertUse{kv.first, kv.second});
    return true;
}

bool kv_begin(KvWindow& w, int n_rows, std::string& err) {
    if (w.written != 0) { err = "kv window: a window is already open"; return false; }
    if (n_rows <= 0) { err = "kv window: no rows"; return false; }
    w.written = n_rows;
    return true;
}

bool kv_commit(KvWindow& w, int keep, std::string& err) {
    if (w.written == 0) { err = "kv window: no window is open"; return false; }
    if (keep < 1) { err = "kv window: the anchor row is always kept"; return false; }
    if (keep > w.written) { err = "kv window: cannot keep more rows than were written"; return false; }
    w.committed += keep;
    w.written = 0;
    return true;
}

std::string spec_csv_header() { return "spec_method,spec_k,spec_acceptance"; }

std::string spec_csv_fields(const SpecStats& s) {
    std::string method = s.method.empty() ? std::string("none") : s.method;
    for (char& ch : method)
        if (ch == ',' || ch == '\n' || ch == '\r' || ch == '"') ch = '_';
    const double rate = s.drafted ? (double) s.accepted / (double) s.drafted : 0.0;
    if (s.accepted > s.drafted)   // inconsistent counters: a visible marker, never a real-looking 0
        return method + "," + std::to_string(s.k) + ",nan";
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof buf, rate);   // always '.', never the locale's separator
    return method + "," + std::to_string(s.k) + "," +
           std::string(buf, r.ptr);
}

bool parse_dspark_config(const std::string& json, DSparkConfig& out, std::string& err) {
    out = DSparkConfig{};
    if (json.size() > kMaxConfigBytes) { err = "dspark config: larger than 1 MiB"; return false; }
    Parser p(json);
    Json root;
    if (!p.value(root, 0)) { err = "dspark config: " + p.err; return false; }
    p.ws();
    if (p.i != json.size()) { err = "dspark config: trailing text"; return false; }
    if (!is_dspark_arch(root)) { err = "dspark config: architectures does not list DSparkDraftModel"; return false; }
    const Json* df = root.get("dflash_config");
    auto field = [&](const char* k) -> const Json* {
        const Json* j = df ? df->get(k) : nullptr;
        return j ? j : root.get(k);
    };
    DSparkConfig c;
    if (!read_geometry(field, c, err)) return false;
    if (!read_taps(field("target_layer_ids"), c.decl.tap_layers)) {
        err = "dspark config: missing or bad target_layer_ids";
        return false;
    }
    if (!read_head_sizes(field, c, err)) return false;
    if (const Json* m = field("markov_head_type"); m && m->t == Json::T::Str) c.markov_type = m->str;
    if (const Json* e = field("enable_confidence_head"); e && e->t == Json::T::Bool) c.confidence_head = e->b;
    if (const Json* w = field("confidence_head_with_markov"); w && w->t == Json::T::Bool) c.confidence_with_markov = w->b;
    c.decl.method = "dspark";
    out = c;
    return true;
}

SpecRequest parse_spec_request(const std::string& value) {
    if (value.empty() || value == "auto") return SpecRequest{SpecMode::Auto, ""};
    if (value == "off") return SpecRequest{SpecMode::Off, ""};
    return SpecRequest{SpecMode::Named, value};
}

}  // namespace basalt::spec

