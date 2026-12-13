#pragma once
// Mutex with priority inheritance (PTHREAD_PRIO_INHERIT): when a low-priority thread holds it, a higher-priority
// waiter (watchdog, PFC) lends it its priority, which removes unbounded priority inversion (ARCHITECTURE_V3 §4.2).
// Same semantics as std::mutex (BasicLockable + Lockable); use std::condition_variable_any with it.
// Falls back to a normal mutex if the PI protocol is unavailable.
#include <pthread.h>

namespace rc::rt {

class PiMutex {
public:
    PiMutex() {
        pthread_mutexattr_t attr;
        pthread_mutexattr_init(&attr);
        pi_ = pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT) == 0;
        if (pthread_mutex_init(&m_, &attr) != 0) {
            pi_ = false;
            pthread_mutex_init(&m_, nullptr);
        }
        pthread_mutexattr_destroy(&attr);
    }
    ~PiMutex() { pthread_mutex_destroy(&m_); }
    PiMutex(const PiMutex&) = delete;
    PiMutex& operator=(const PiMutex&) = delete;

    void lock() { pthread_mutex_lock(&m_); }
    void unlock() { pthread_mutex_unlock(&m_); }
    bool try_lock() { return pthread_mutex_trylock(&m_) == 0; }
    bool priorityInheritance() const { return pi_; }

private:
    pthread_mutex_t m_{};
    bool pi_ = false;
};

}  // namespace rc::rt
