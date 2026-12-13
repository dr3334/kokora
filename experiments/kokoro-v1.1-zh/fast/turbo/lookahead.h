#pragma once

#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace zh11 {

// One consumer only. A full queue blocks the planner, not the audio reader.
// On either exception no further queued jobs run; finish() joins and forwards
// consumer failures. All tensors die before the owning ORT sessions.
template<class T> class Lookahead {
    const size_t limit;
    std::deque<T> queue;
    std::mutex lock;
    std::condition_variable changed;
    bool done=false;
    std::exception_ptr error;
    std::thread worker;

    void close(bool cancel) {
        {
            std::lock_guard<std::mutex> guard(lock);
            done=true;
            if(cancel) queue.clear();
        }
        changed.notify_one();
        worker.join();
    }
public:
    template<class Run> Lookahead(size_t capacity, Run consume)
        : limit(capacity ? capacity : throw std::invalid_argument("Empty lookahead")),
          worker([this,consume=std::move(consume)]() mutable {
        try {
            for(;;) {
                std::unique_lock<std::mutex> guard(lock);
                changed.wait(guard,[&]{return done || !queue.empty();});
                if(queue.empty()) return;
                T task=std::move(queue.front());
                queue.pop_front();
                guard.unlock();
                changed.notify_one();
                consume(std::move(task));
            }
        } catch(...) {
            std::lock_guard<std::mutex> guard(lock);
            error=std::current_exception();
            changed.notify_one();
        }
    }) {}
    void submit(T task) {
        std::unique_lock<std::mutex> guard(lock);
        changed.wait(guard,[&]{return error || queue.size()<limit;});
        if(error) std::rethrow_exception(error);
        queue.push_back(std::move(task));
        changed.notify_one();
    }
    void finish() {
        close(false);
        if(error) std::rethrow_exception(error);
    }
    ~Lookahead() { if(worker.joinable()) close(true); }
};

} // namespace zh11
