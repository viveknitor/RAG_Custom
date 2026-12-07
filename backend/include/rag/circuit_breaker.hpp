#pragma once

#include <chrono>
#include <mutex>

namespace rag {

/**
 * @brief Lightweight thread-safe circuit breaker for external LLM/Embedder/Search APIs.
 */
class CircuitBreaker {
public:
    CircuitBreaker(int failure_threshold = 5, int cooldown_seconds = 30)
        : failure_threshold_(failure_threshold), cooldown_seconds_(cooldown_seconds) {}

    bool allow_request() {
        std::lock_guard<std::mutex> lock(mu_);
        if (!open_) return true;
        const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                                 std::chrono::steady_clock::now() - opened_at_)
                                 .count();
        if (elapsed >= cooldown_seconds_) {
            // Half-open probe
            open_ = false;
            consecutive_failures_ = failure_threshold_ - 1;
            return true;
        }
        return false;
    }

    void record_success() {
        std::lock_guard<std::mutex> lock(mu_);
        consecutive_failures_ = 0;
        open_ = false;
    }

    void record_failure() {
        std::lock_guard<std::mutex> lock(mu_);
        if (++consecutive_failures_ >= failure_threshold_) {
            open_ = true;
            opened_at_ = std::chrono::steady_clock::now();
        }
    }

    bool is_open() const {
        std::lock_guard<std::mutex> lock(mu_);
        return open_;
    }

private:
    int failure_threshold_;
    int cooldown_seconds_;
    mutable std::mutex mu_;
    int consecutive_failures_ = 0;
    bool open_ = false;
    std::chrono::steady_clock::time_point opened_at_{};
};

} // namespace rag
