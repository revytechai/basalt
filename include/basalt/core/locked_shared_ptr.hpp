// include/basalt/core/locked_shared_ptr.hpp - std::atomic<std::shared_ptr<T>>'s load and store for a standard library without
// it (libc++), under a mutex. Used only where __cpp_lib_atomic_shared_ptr is not defined.
#pragma once

#include <memory>
#include <mutex>
#include <utility>

namespace basalt::core {

template <class T>
class LockedSharedPtr {
public:
    std::shared_ptr<T> load() const {
        std::lock_guard<std::mutex> lock(m_);
        return p_;
    }
    /// The value replaced is released after the lock: its destructor may take its time or come back here.
    void store(std::shared_ptr<T> p) {
        std::lock_guard<std::mutex> lock(m_);
        p_.swap(p);
    }

private:
    mutable std::mutex m_;
    std::shared_ptr<T> p_;
};

}  // namespace basalt::core
