// src/poly/spill.hpp - memory for what the conversation cache keeps, which leaves the process between requests.
//
// A saved state or a parked conversation's rows are written to heap memory, as before.  At the first release(), after
// the request, a thread writes them to a temporary file and frees that memory; the system writes the file's pages to
// the disk and counts them as available, and a read maps the file and finds them in the file cache, or on the disk if
// another program needed the memory.  Later releases take the pages that read brought back out of the process.
// Written to a file's mapping directly, every request read its prompt 14 ms slower on the laptop (Qwen3.6's 63 MB
// state); private memory released in place stayed in use (Windows compresses it), and memory offered with
// OfferVirtualMemory may be thrown away.  Without a temporary file (a full disk, a temporary directory in RAM) it
// stays in heap memory, as before.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#ifndef _WIN32
#include <string>
#endif

namespace strata::poly {

class Spill : public std::enable_shared_from_this<Spill> {
public:
    explicit Spill(size_t bytes);
    ~Spill();
    Spill(const Spill&) = delete;
    Spill& operator=(const Spill&) = delete;

    /// Null when there was no memory for it.  The bytes are written before the first release() and only read after
    /// it; a pointer is good until the next release().
    uint8_t* data() const;
    size_t bytes() const { return n_; }

    /// Between requests, on the thread that uses data().
    void release() const;

    /// Keep bytes hot in host heap RAM so release() / background spill skips dropping them.
    bool pin_ram() const;
    void unpin_ram() const;
    bool is_pinned_ram() const;
    bool has_heap() const;

    /// Reference-counted read pin: returns a pointer guaranteed valid (neither freed nor madvise-dropped by
    /// release() or Spill::write()) until the matching unpin_read() runs. Safe to read from a background thread.
    const uint8_t* pin_read() const;
    void unpin_read() const;

    /// Move-only RAII guard holding a shared_ptr<const Spill> plus an active pin_read().
    class ReadPin {
    public:
        ReadPin() = default;
        explicit ReadPin(std::shared_ptr<const Spill> s) : spill_(std::move(s)) {
            if (spill_) ptr_ = spill_->pin_read();
            if (!ptr_) spill_.reset();
        }
        ~ReadPin() { reset(); }
        ReadPin(ReadPin&& o) noexcept : spill_(std::move(o.spill_)), ptr_(o.ptr_) { o.ptr_ = nullptr; }
        ReadPin& operator=(ReadPin&& o) noexcept {
            if (this != &o) {
                reset();
                spill_ = std::move(o.spill_);
                ptr_ = o.ptr_;
                o.ptr_ = nullptr;
            }
            return *this;
        }
        ReadPin(const ReadPin&) = delete;
        ReadPin& operator=(const ReadPin&) = delete;

        void reset() noexcept {
            if (spill_) {
                spill_->unpin_read();
                spill_.reset();
            }
            ptr_ = nullptr;
        }
        const uint8_t* data() const noexcept { return ptr_; }
        size_t bytes() const noexcept { return spill_ ? spill_->bytes() : 0; }
        explicit operator bool() const noexcept { return ptr_ != nullptr; }

    private:
        std::shared_ptr<const Spill> spill_;
        const uint8_t* ptr_ = nullptr;
    };

private:
    void write() const;   // on the writer's thread
    void map() const;
    void drop() const;

    const size_t n_;
    mutable std::mutex m_;
    mutable uint8_t* heap_ = nullptr;
    mutable uint8_t* view_ = nullptr;   // the file's mapping, once the heap is freed and data() asked for it
    mutable bool queued_ = false;       // handed to the writer: no other write follows, nor a second hand-over
    mutable bool filed_ = false;        // the file holds it
    mutable bool used_ = false;         // data() was asked since the last release()
    mutable bool cold_ = false;         // the mapping's pages are out of the process
    mutable bool pinned_ram_ = false;   // resident in host RAM: never written out or evicted by release()
    mutable int readers_ = 0;           // active pin_read() holders (prevents release()/write() from freeing/dropping)
    mutable intptr_t file_ = -1;        // the file: a handle on Windows, a descriptor elsewhere
    mutable void* mapping_ = nullptr;   // Windows: the file mapping's handle
};

#ifndef _WIN32
namespace detail {

bool otmpfile_unsupported_errno(int err);
std::string make_spill_template(const char* dir);
int open_unlinked_spill_file(const char* dir);
int open_spill_file_with_fallback(const char* dir, int (*try_otmpfile)(const char*),
                                  int (*try_unlinked)(const char*));

}  // namespace detail
#endif

}  // namespace strata::poly
