// SPDX-License-Identifier: MIT
// Original bounded-KV policy helper for strata-coolify. This file is not
// copied from upstream; it is compiled into Strata's HIP backend and tested
// on the CPU by tests/test_strata_kv_policy.py.
//
// Upstream target: Niko1221/Strata v0.2.20, annotated tag
// 4920a3a4be0f3951dc84678b32a37eb12999b54f -> commit
// a34979fc94f3d126b9bb8210f4ad311345688b52 (MIT). The engine package is
// 0.1.66 / BUILD 2e87c08db18a; the KV, serve, manifest and terminal files
// cited in docs/inkling-shared-kv-research.md are identical between that
// build and a34979f.
//
// Policy: with all four required variables set, slot 0 may use --max-context
// tokens; every other slot is capped at STRATA_KV_SHORT_CONTEXT tokens. The
// global pool grows/allocates only to min(P * ceil(max_ctx/64),
// ceil(budget/64)) 64-token pages. With none of the variables set, enabled is
// false and the upstream growth/allocation path is used unchanged.
#ifndef STRATA_INKLING_KV_BUDGET_HPP
#define STRATA_INKLING_KV_BUDGET_HPP

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace ink_kv_budget {

inline constexpr int kPageTokens = 64;
inline constexpr int kMaxParallelSlots = 64;
inline constexpr const char* kVersionMarker = " kv_budget_patch=1";

inline constexpr const char* kEnvTokenBudget = "STRATA_KV_TOKEN_BUDGET";
inline constexpr const char* kEnvShortContext = "STRATA_KV_SHORT_CONTEXT";
inline constexpr const char* kEnvLongSlot = "STRATA_KV_LONG_SLOT";
inline constexpr const char* kEnvStrictDevice = "STRATA_KV_STRICT_DEVICE";
inline constexpr const char* kEnvPreallocate = "STRATA_KV_PREALLOCATE";

inline const char* version_marker() noexcept { return kVersionMarker; }

struct Policy {
    bool enabled = false;
    bool strict_device = false;
    bool preallocate = false;
    int page_tokens = kPageTokens;
    int parallel = 0;
    int long_slot = 0;
    int max_ctx = 0;
    int short_ctx = 0;
    int budget_tokens = 0;
    int budget_pages = 0;
    int long_pages = 0;
    int short_pages = 0;
    int required_pages = 0;
    int global_cap_pages = 0;

    // Parse the all-or-none environment policy. A fully absent policy is a
    // valid upstream-default policy (enabled == false). A partial, malformed,
    // non-finite, overflowing or out-of-range policy fails closed. Error text
    // is static and never echoes the supplied values.
    static bool from_env(int cfg_max_ctx, int cfg_parallel, Policy& out, std::string& error);

    // Explicit, value-bearing report for the engine's stderr startup line.
    std::string summary() const;
};

namespace detail {

inline std::string failure(const char* reason) {
    return std::string("[strata-kv] ") + reason +
           "; refusing bounded KV policy (environment values are not echoed)";
}

// Canonical policy integer: ASCII decimal, non-negative, no leading zeros
// except "0", no sign/whitespace/decimal point/exponent, checked overflow.
// Valid policy integers are all non-negative; callers reject <= 0 where the
// variable requires a positive value. This never converts through a float, so
// a hostile negative token cannot reach an out-of-range float-to-int cast.
inline bool parse_int_token(const char* text, int& out) noexcept {
    if (!text || !*text) return false;
    if (text[0] < '0' || text[0] > '9') return false;
    if (text[0] == '0' && text[1] != '\0') return false;
    int value = 0;
    for (const char* p = text; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
        const int digit = *p - '0';
        if (value > (std::numeric_limits<int>::max() - digit) / 10) return false;
        value = value * 10 + digit;
    }
    out = value;
    return true;
}

inline bool parse_flag01(const char* text, bool& out) noexcept {
    if (!text) return false;
    if (std::strcmp(text, "0") == 0) {
        out = false;
        return true;
    }
    if (std::strcmp(text, "1") == 0) {
        out = true;
        return true;
    }
    return false;
}

inline long long ceil_pages(long long tokens) noexcept {
    return (tokens + kPageTokens - 1) / kPageTokens;
}

}  // namespace detail

inline bool Policy::from_env(int cfg_max_ctx, int cfg_parallel, Policy& out, std::string& error) {
    const char* env_budget = std::getenv(kEnvTokenBudget);
    const char* env_short = std::getenv(kEnvShortContext);
    const char* env_long_slot = std::getenv(kEnvLongSlot);
    const char* env_strict = std::getenv(kEnvStrictDevice);
    const char* env_preallocate = std::getenv(kEnvPreallocate);

    int present = 0;
    if (env_budget) ++present;
    if (env_short) ++present;
    if (env_long_slot) ++present;
    if (env_strict) ++present;

    if (present == 0) {
        if (env_preallocate) {
            error = detail::failure(
                "STRATA_KV_* configuration is incomplete: STRATA_KV_PREALLOCATE requires "
                "STRATA_KV_TOKEN_BUDGET, STRATA_KV_SHORT_CONTEXT, STRATA_KV_LONG_SLOT and "
                "STRATA_KV_STRICT_DEVICE");
            return false;
        }
        out = Policy{};
        return true;
    }
    if (present != 4) {
        error = detail::failure(
            "STRATA_KV_* configuration is incomplete; all four required variables must be set together");
        return false;
    }

    Policy p;
    p.enabled = true;
    p.parallel = cfg_parallel;
    p.max_ctx = cfg_max_ctx;

    if (!detail::parse_int_token(env_budget, p.budget_tokens) || p.budget_tokens <= 0) {
        error = detail::failure("invalid STRATA_KV_TOKEN_BUDGET");
        return false;
    }
    if (!detail::parse_int_token(env_short, p.short_ctx) || p.short_ctx <= 0) {
        error = detail::failure("invalid STRATA_KV_SHORT_CONTEXT");
        return false;
    }
    if (!detail::parse_int_token(env_long_slot, p.long_slot)) {
        error = detail::failure("invalid STRATA_KV_LONG_SLOT");
        return false;
    }
    if (!detail::parse_flag01(env_strict, p.strict_device)) {
        error = detail::failure("invalid STRATA_KV_STRICT_DEVICE flag (expected 0 or 1)");
        return false;
    }
    if (env_preallocate) {
        if (!detail::parse_flag01(env_preallocate, p.preallocate)) {
            error = detail::failure("invalid STRATA_KV_PREALLOCATE flag (expected 0 or 1)");
            return false;
        }
    }

    if (cfg_max_ctx <= 0) {
        error = detail::failure("invalid --max-context for bounded KV policy");
        return false;
    }
    if (cfg_parallel <= 0 || cfg_parallel > kMaxParallelSlots) {
        error = detail::failure("invalid --parallel for bounded KV policy");
        return false;
    }
    if (p.long_slot < 0 || p.long_slot >= cfg_parallel) {
        error = detail::failure("STRATA_KV_LONG_SLOT is out of range for --parallel");
        return false;
    }
    if (p.short_ctx > p.max_ctx) {
        error = detail::failure("short context exceeds the long slot's --max-context");
        return false;
    }
    if (p.budget_tokens % kPageTokens != 0) {
        error = detail::failure("STRATA_KV_TOKEN_BUDGET is not 64-token page aligned");
        return false;
    }

    const long long budget_pages = detail::ceil_pages(p.budget_tokens);
    const long long long_pages = detail::ceil_pages(p.max_ctx);
    const long long short_pages = detail::ceil_pages(p.short_ctx);
    const long long required_pages =
        long_pages + static_cast<long long>(cfg_parallel - 1) * short_pages;
    const long long upstream_max_pages = static_cast<long long>(cfg_parallel) * long_pages;

    if (budget_pages > std::numeric_limits<int>::max() ||
        required_pages > std::numeric_limits<int>::max() ||
        upstream_max_pages > std::numeric_limits<int>::max()) {
        error = detail::failure("bounded KV page arithmetic overflows int");
        return false;
    }
    if (budget_pages < required_pages) {
        error = detail::failure("STRATA_KV_TOKEN_BUDGET is too small for the configured slot caps");
        return false;
    }

    p.page_tokens = kPageTokens;
    p.budget_pages = static_cast<int>(budget_pages);
    p.long_pages = static_cast<int>(long_pages);
    p.short_pages = static_cast<int>(short_pages);
    p.required_pages = static_cast<int>(required_pages);
    p.global_cap_pages = static_cast<int>(std::min(upstream_max_pages, budget_pages));
    out = p;
    return true;
}

inline std::string Policy::summary() const {
    if (!enabled) return "bounded KV policy: disabled (upstream behavior)";
    char buffer[640];
    std::snprintf(buffer, sizeof(buffer),
                  "bounded KV policy: enabled budget_tokens=%d budget_pages=%d parallel=%d "
                  "long_slot=%d long_ctx=%d short_ctx=%d long_pages=%d short_pages=%d "
                  "required_pages=%d global_cap_pages=%d strict_device=%d preallocate=%d",
                  budget_tokens, budget_pages, parallel, long_slot, max_ctx, short_ctx,
                  long_pages, short_pages, required_pages, global_cap_pages,
                  strict_device ? 1 : 0, preallocate ? 1 : 0);
    return std::string(buffer);
}

// Per-slot logical cap in 64-token pages. Slot 0's long role is expressed by
// long_slot; every other slot is a short slot. SWA pools must not use this.
inline int role_pages(const Policy& p, int slot) noexcept {
    if (!p.enabled || slot < 0 || slot >= p.parallel) return 0;
    return slot == p.long_slot ? p.long_pages : p.short_pages;
}

// Upstream grow_pool used max(min_pages, slots * pages_per_slot), which lets a
// minimum override any physical cap. With a policy, the hard cap wins.
inline int effective_max_pages(const Policy& p, int min_pages, int upstream_max_pages) noexcept {
    if (upstream_max_pages < 0 || min_pages < 0) return -1;
    if (!p.enabled) return std::max(min_pages, upstream_max_pages);
    return std::min(upstream_max_pages, p.global_cap_pages);
}

// Mirrors grow_pool's target: doubling (or a pressure step), clamped to the
// hard cap and refused outright when the requested minimum is above it.
inline int planned_growth_pages(const Policy& p, int cap_pages, int min_pages,
                                int upstream_max_pages, int pressure_step) noexcept {
    if (cap_pages < 0) return -1;
    const int hard_max = effective_max_pages(p, min_pages, upstream_max_pages);
    if (hard_max < 0 || min_pages > hard_max) return -1;
    long long target = pressure_step > 0
                           ? static_cast<long long>(cap_pages) + pressure_step
                           : std::max(16LL, 2LL * static_cast<long long>(cap_pages));
    if (target < min_pages) target = min_pages;
    if (target > hard_max) target = hard_max;
    return static_cast<int>(target);
}

// Preallocation is bounded to min(pool's upstream page count, global cap).
// This is 64 pages for each SWA-1024 visit and the budget cap for each global
// visit in the four-slot policy.
inline int prealloc_pages(const Policy& p, int upstream_max_pages) noexcept {
    if (!p.enabled || !p.preallocate || upstream_max_pages <= 0) return 0;
    return std::min(upstream_max_pages, p.global_cap_pages);
}

// Strict device mode never asks for host-mapped KV after a GPU allocation
// failure, and it also disables 0.1.70's proactive R9700 `force_spill` path.
// The non-strict branch keeps upstream's emergency and proactive spills.
inline bool force_spill_allowed(const Policy& p) noexcept {
    return !(p.enabled && p.strict_device);
}

inline bool host_fallback_allowed(const Policy& p) noexcept {
    return force_spill_allowed(p);
}

inline bool checked_mul(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

// K + V bytes for one 64-token page (scales are extra for FP8).
inline bool page_bytes(int kv_dim, int elem_bytes, size_t& out) noexcept {
    if (kv_dim <= 0 || elem_bytes <= 0) return false;
    size_t value = 0;
    if (!checked_mul(static_cast<size_t>(kPageTokens), static_cast<size_t>(kv_dim), value)) return false;
    if (!checked_mul(value, static_cast<size_t>(elem_bytes), value)) return false;
    if (!checked_mul(value, 2u, value)) return false;
    out = value;
    return true;
}

inline bool pool_bytes(int pages, int kv_dim, int elem_bytes, size_t& out) noexcept {
    out = 0;
    if (pages < 0) return false;
    size_t per_page = 0;
    if (!page_bytes(kv_dim, elem_bytes, per_page)) return false;
    return checked_mul(static_cast<size_t>(pages), per_page, out);
}

}  // namespace ink_kv_budget

#endif  // STRATA_INKLING_KV_BUDGET_HPP
