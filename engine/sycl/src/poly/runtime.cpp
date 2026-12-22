// engine/sycl/src/poly/runtime.cpp - strata::gpu on SYCL, for strata-poly's shared host sources.
//
// The shared host files call the CUDA runtime names; include/poly_compat/cuda_runtime.h (first on this build's
// include path) forwards each to the strata::gpu function of the same purpose, declared in
// metal/include/strata/gpu/runtime.hpp.  This file implements them on SYCL with CUDA's semantics:
//   - a Stream is a sycl::queue* (in order) cast to the opaque handle, so a kernel that takes `void* stream` gets the
//     queue itself (strata::q_of in engine/sycl/include/strata/sycl_queue.hpp); nullptr is dpct's default in-order
//     queue, the same one q_of(nullptr) gives the SYCL kernels;
//   - device memory is device USM; host memory is host USM (pinned, readable by the GPU at the same address);
//   - an Event is the barrier event submitted on the stream at record time;
//   - capture records the stream's commands into a sycl_ext_oneapi_graph command graph.
// One GPU: device 0 of what the SYCL runtime sees (ONEAPI_DEVICE_SELECTOR picks it).
#include "strata/gpu/runtime.hpp"

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <thread>
#include <vector>

#include <pthread.h>
#include <signal.h>
#include <unistd.h>

namespace sx = sycl::ext::oneapi::experimental;

namespace strata::gpu {

struct GraphImpl;
// An event's fields and a graph's events, home and joined are read and written with capture_mu held (engine threads
// record, wait on and query events while another ends or destroys a capture); a wait on an event's sycl::event runs
// after a copy of it is taken, with the lock let go.
struct EventImpl {
    sycl::event ev;
    bool recorded = false;
    GraphImpl* graph = nullptr;   // recorded on a stream that was being captured into this graph
    std::chrono::steady_clock::time_point host_time{};
};
struct GraphImpl {
    sx::command_graph<sx::graph_state::modifiable> g;
    size_t nodes = 0;
    sycl::queue* home = nullptr;          // the stream being captured
    std::vector<sycl::queue*> joined;     // other streams a fork brought into the capture (stream_wait_event)
    std::unordered_set<EventImpl*> events;   // the events recorded while it was captured, which point back to it
};
struct GraphExecImpl {
    sx::command_graph<sx::graph_state::executable> x;
};
struct StreamImpl {};   // never defined as an object: a Stream is a sycl::queue* (see above)

namespace {

thread_local Error g_last = kSuccess;
Error fail(Error e) { g_last = e; return e; }

// Set when a signal ends the process (ExitDrain below): from then on a thread that comes for a queue to put work on is
// held there until the process ends, so the queues only empty.
std::atomic<bool> g_ending{false};
[[noreturn]] void held() {
    for (;;) std::this_thread::sleep_for(std::chrono::hours(1));
}
sycl::queue& any_queue() { return dpct::get_in_order_queue(); }   // ExitDrain's way to it
sycl::queue& default_queue() {
    if (g_ending.load(std::memory_order_acquire)) held();
    return any_queue();
}
// A stream that joined a capture (stream_wait_event) puts its work on the captured stream until the capture ends:
// one queue in the graph, in the order the work was given.  A second queue recorded into the same graph made its
// fork and join edges between queues, which made a token of Inkling 2 Mini 9% slower with graphs than without
// (its sink's and taps' products on the side stream, Inkling2::fork()).
std::atomic<int> g_redirects{0};
std::mutex& redirect_mu() { static std::mutex m; return m; }
std::unordered_map<sycl::queue*, sycl::queue*>& redirects() {
    static std::unordered_map<sycl::queue*, sycl::queue*> r;
    return r;
}
sycl::queue& q_of(Stream s) {
    if (g_ending.load(std::memory_order_acquire)) held();
    sycl::queue* q = s ? reinterpret_cast<sycl::queue*>(s) : &any_queue();
    if (g_redirects.load(std::memory_order_acquire) > 0) {
        std::lock_guard<std::mutex> lk(redirect_mu());
        auto it = redirects().find(q);
        if (it != redirects().end()) return *it->second;
    }
    return *q;
}
}  // namespace

// the kernels' way to their queue (src/poly/dev.hpp)
sycl::queue& sycl_queue(void* stream) { return q_of(reinterpret_cast<Stream>(stream)); }

namespace {

std::mutex& streams_mu() { static std::mutex m; return m; }
std::unordered_set<sycl::queue*>& streams() { static std::unordered_set<sycl::queue*> s; return s; }

// the stream being recorded into each graph (CUDA's thread-local capture mode: one capture per stream)
std::mutex& capture_mu() { static std::mutex m; return m; }
std::unordered_map<sycl::queue*, GraphImpl*>& captures() { static std::unordered_map<sycl::queue*, GraphImpl*> c; return c; }

// With capture_mu held.  An event recorded during a capture belongs to it (EventImpl::graph); when the capture ends
// or its graph goes, the event is as never recorded, as CUDA has no use for a captured event outside its graph: a
// later wait on it does nothing, and it points at no graph that may be gone.
void forget_events(GraphImpl* g) {
    for (EventImpl* e : g->events) {
        e->graph = nullptr;
        e->recorded = false;
    }
    g->events.clear();
}
// with capture_mu held: e no longer belongs to the capture it was recorded in, if any
void detach_event(EventImpl* e) {
    if (e->graph) e->graph->events.erase(e);
    e->graph = nullptr;
}

template <class F> Error guarded(F&& f) {
    try {
        f();
        return kSuccess;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "strata-poly sycl: %s\n", e.what());
        return fail(e.code() == sycl::errc::memory_allocation ? kErrorMemoryAllocation : kErrorLaunchFailure);
    } catch (const std::bad_alloc&) {
        return fail(kErrorMemoryAllocation);
    }
}

// every stream the engine made, and the default one: CUDA's synchronous calls order against all of them
void wait_all() {
    default_queue().wait_and_throw();
    std::lock_guard<std::mutex> lk(streams_mu());
    for (sycl::queue* q : streams()) q->wait_and_throw();
}

bool integrated() {
    static const bool v = [] {
        const char* o = std::getenv("STRATA_UMA");
        if (o && o[0]) return o[0] != '0';
        return default_queue().get_device().get_info<sycl::info::device::host_unified_memory>();
    }();
    return v;
}

// /proc/meminfo's MemAvailable plus GPUReclaim (pages the xe driver keeps pooled), less a headroom for the system
// (STRATA_UMA_HEADROOM_GIB, 6 GiB unless set): the room an integrated GPU's allocations can take, as engine/sycl's uma.cpp
size_t uma_free_bytes(size_t total_b) {
    unsigned long long avail_kb = 0, reclaim_kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f)) {
            unsigned long long v = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &v) == 1) avail_kb = v;
            else if (std::sscanf(line, "GPUReclaim: %llu kB", &v) == 1) reclaim_kb = v;
        }
        std::fclose(f);
    }
    double head_gib = 6.0;
    if (const char* h = std::getenv("STRATA_UMA_HEADROOM_GIB"); h && h[0]) head_gib = std::atof(h);
    const unsigned long long room = (avail_kb + reclaim_kb) * 1024ull;
    const unsigned long long head = (unsigned long long) (head_gib * 1073741824.0);
    const unsigned long long free_b = room > head ? room - head : 0;
    return (size_t) (free_b < total_b ? free_b : total_b);
}

// SIGTERM, SIGINT and SIGHUP end the process only after the card's work. Killed outright, the engine died with copies
// still running on host memory: on the xe driver the copy engine faulted, sometimes the GT reset, and the next engine
// started got DEVICE_LOST (Arc B390, Qwen3.6-35B-A3B with MTP: bench_vs_llama.py's SIGTERM after each config, 8 faults
// in 18 ends; SIGTERM right after an answer, 3 of 3). The signals are blocked here, before main() starts any thread, so
// every thread inherits that; one thread takes them with sigwait(). It stops the other threads at their next queue
// (g_ending: an answer under way puts no more work on the card), waits until every queue is empty, then
// STRATA_SYCL_EXIT_SETTLE_MS more (default 1000), and calls _exit(128 + signal). The wait is for a copy on none of the
// engine's queues: they were empty when the signal came right after an answer, and emptying them alone still faulted
// in 3 of 5 such ends. alarm() first: past STRATA_SYCL_EXIT_WAIT_S (default 10 s), SIGALRM ends the process as the
// signal used to. STRATA_SYCL_EXIT_DRAIN=0 leaves the signals alone.
struct ExitDrain {
    ExitDrain() {
        if (const char* v = std::getenv("STRATA_SYCL_EXIT_DRAIN"); v && v[0] == '0') return;
        sigset_t set;
        sigemptyset(&set);
        sigaddset(&set, SIGTERM), sigaddset(&set, SIGINT), sigaddset(&set, SIGHUP);
        if (pthread_sigmask(SIG_BLOCK, &set, nullptr) != 0) return;
        std::thread([set] {
            int sig = 0;
            if (sigwait(&set, &sig) != 0) sig = SIGTERM;
            int wait_s = 10;
            if (const char* w = std::getenv("STRATA_SYCL_EXIT_WAIT_S"); w && w[0]) wait_s = std::max(1, std::atoi(w));
            alarm((unsigned) wait_s);
            std::fprintf(stderr, "strata-poly sycl: signal %d: ending after the card's queued work\n", sig);
            g_ending.store(true, std::memory_order_release);
            // a thread that had its queue before g_ending may still put one piece of work on it: until all are empty
            for (int round = 0; round < 8; ++round) {
                bool empty = true;
                try {
                    any_queue().wait();
                    std::lock_guard<std::mutex> lk(streams_mu());
                    for (sycl::queue* q : streams()) q->wait();
                    empty = any_queue().ext_oneapi_empty();
                    for (sycl::queue* q : streams()) empty = empty && q->ext_oneapi_empty();
                } catch (...) {
                    break;
                }
                if (empty) break;
            }
            int settle_ms = 1000;
            if (const char* m = std::getenv("STRATA_SYCL_EXIT_SETTLE_MS"); m && m[0]) settle_ms = std::max(0, std::atoi(m));
            std::this_thread::sleep_for(std::chrono::milliseconds(settle_ms));
            std::fflush(stderr);
            _exit(128 + sig);
        }).detach();
    }
};
const ExitDrain exit_drain;

}  // namespace

void* host_view(const void*) { return nullptr; }   // only the Metal branches of the host code ask

Error get_last_error() { Error e = g_last; g_last = kSuccess; return e; }
Error peek_last_error() { return g_last; }
const char* error_string(Error e) {
    switch (e) {
        case kSuccess: return "no error";
        case kNotReady: return "not ready";
        case kErrorInvalidValue: return "invalid value";
        case kErrorMemoryAllocation: return "out of memory";
        case kErrorUnsupported: return "operation not supported on SYCL";
        case kErrorLaunchFailure: return "SYCL kernel or command failed";
        default: return "SYCL runtime error";
    }
}

Error get_device(int* dev) { *dev = 0; return kSuccess; }
Error set_device(int dev) { return dev == 0 ? kSuccess : fail(kErrorInvalidValue); }
Error device_count(int* n) {
    *n = 1;
    return kSuccess;
}
Error device_synchronize() { return guarded([] { wait_all(); }); }

Error mem_get_info(size_t* free_b, size_t* total_b) {
    return guarded([&] {
        sycl::device d = default_queue().get_device();
        const size_t total = d.get_info<sycl::info::device::global_mem_size>();
        size_t fr = total;
        if (integrated()) {
            fr = uma_free_bytes(total);
        } else if (d.has(sycl::aspect::ext_intel_free_memory)) {
            fr = d.get_info<sycl::ext::intel::info::device::free_memory>();   // needs ZES_ENABLE_SYSMAN=1
        }
        if (free_b) *free_b = fr;
        if (total_b) *total_b = total;
    });
}

Error get_device_properties(DeviceProp* p, int dev) {
    if (dev != 0) return fail(kErrorInvalidValue);
    return guarded([&] {
        sycl::device d = default_queue().get_device();
        *p = DeviceProp{};
        std::snprintf(p->name, sizeof p->name, "%s", d.get_info<sycl::info::device::name>().c_str());
        p->multiProcessorCount = (int) d.get_info<sycl::info::device::max_compute_units>();
        p->totalGlobalMem = d.get_info<sycl::info::device::global_mem_size>();
        p->warpSize = 16;
        p->integrated = integrated() ? 1 : 0;
    });
}
Error device_integrated(int* v, int dev) {
    if (dev != 0) return fail(kErrorInvalidValue);
    *v = integrated() ? 1 : 0;
    return kSuccess;
}
Error device_sm_count(int* v, int dev) {
    if (dev != 0) return fail(kErrorInvalidValue);
    return guarded([&] { *v = (int) default_queue().get_device().get_info<sycl::info::device::max_compute_units>(); });
}
Error device_clock_khz(int* v, int dev) {
    if (dev != 0) return fail(kErrorInvalidValue);
    return guarded([&] { *v = (int) default_queue().get_device().get_info<sycl::info::device::max_clock_frequency>() * 1000; });
}
Error runtime_version(int* v) { *v = 0; return kSuccess; }
Error device_can_access_peer(int* v, int, int) { *v = 0; return kSuccess; }
Error device_enable_peer_access(int, unsigned) { return fail(kErrorUnsupported); }

// ---- memory
Error malloc_device_raw(void** p, size_t bytes) {
    *p = nullptr;
    if (bytes == 0) return kSuccess;
    Error e = guarded([&] { *p = sycl::malloc_device(bytes, default_queue()); });
    if (e != kSuccess) return e;
    return *p ? kSuccess : fail(kErrorMemoryAllocation);
}
Error free_device(void* p) {
    if (!p) return kSuccess;
    return guarded([&] { sycl::free(p, default_queue()); });
}
Error host_alloc_raw(void** p, size_t bytes, unsigned) {
    *p = nullptr;
    if (bytes == 0) return kSuccess;
    Error e = guarded([&] { *p = sycl::malloc_host(bytes, default_queue()); });
    if (e != kSuccess) return e;
    return *p ? kSuccess : fail(kErrorMemoryAllocation);
}
Error free_host(void* p) {
    if (!p) return kSuccess;
    return guarded([&] { sycl::free(p, default_queue()); });
}
Error host_device_pointer_raw(void** dev, void* host) { *dev = host; return kSuccess; }   // USM host memory: one address
// pageable memory the GPU may read: SYCL's copy optimization (sycl_ext_oneapi_copy_optimize) maps it for copies.
// The ranges are kept: a copy from or to one may stay asynchronous, as from CUDA's page-locked memory.
namespace {
std::mutex& registered_mu() { static std::mutex m; return m; }
std::map<uintptr_t, size_t>& registered() { static std::map<uintptr_t, size_t> r; return r; }
}  // namespace
Error host_register(void* p, size_t bytes, unsigned) {
    return guarded([&] {
        sx::prepare_for_device_copy(p, bytes, default_queue());
        std::lock_guard<std::mutex> lk(registered_mu());
        registered()[reinterpret_cast<uintptr_t>(p)] = bytes;
    });
}
Error host_unregister(void* p) {
    return guarded([&] {
        sx::release_from_device_copy(p, default_queue());
        std::lock_guard<std::mutex> lk(registered_mu());
        registered().erase(reinterpret_cast<uintptr_t>(p));
    });
}

namespace {
// Plain (pageable) host memory: neither a USM allocation nor inside a host_register() range.  cudaMemcpyAsync
// has read such a source (and written such a destination) by the time it returns; SYCL's queue::memcpy only
// enqueues the copy, so the caller may free or reuse the host buffer first.  A freed std::vector's first bytes are
// glibc's free-list pointers: Inkling 2's controller weights came out of upload()'s temporary with them, different
// in every run.
bool pageable(const void* p, sycl::queue& q) {
    if (sycl::get_pointer_type(p, q.get_context()) != sycl::usm::alloc::unknown) return false;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    std::lock_guard<std::mutex> lk(registered_mu());
    auto it = registered().upper_bound(a);
    if (it == registered().begin()) return true;
    --it;
    return a - it->first >= it->second;
}
// a copy with a pageable side ends before the call returns, as CUDA's does; not while the queue is recorded
void copy_done(sycl::event e, sycl::queue& q, const void* dst, const void* src) {
    {
        std::lock_guard<std::mutex> lk(capture_mu());
        if (captures().count(&q)) return;
    }
    if (pageable(src, q) || pageable(dst, q)) e.wait_and_throw();
}
}  // namespace
Error memset_device(void* p, int value, size_t bytes) {
    return guarded([&] { wait_all(); default_queue().memset(p, value, bytes).wait_and_throw(); });
}
Error memset_async(void* p, int value, size_t bytes, Stream s) {
    return guarded([&] {
        q_of(s).memset(p, value, bytes);
    });
}

Error memcpy_sync(void* dst, const void* src, size_t bytes, CopyKind) {
    if (bytes == 0) return kSuccess;
    return guarded([&] { wait_all(); default_queue().memcpy(dst, src, bytes).wait_and_throw(); });
}
Error memcpy_async(void* dst, const void* src, size_t bytes, CopyKind, Stream s) {
    if (bytes == 0) return kSuccess;
    return guarded([&] {
        sycl::queue& q = q_of(s);
        sycl::event e = q.memcpy(dst, src, bytes);
        copy_done(e, q, dst, src);
    });
}
Error memcpy_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, CopyKind,
                      Stream s) {
    if (width == 0 || height == 0) return kSuccess;
    return guarded([&] {
        sycl::queue& q = q_of(s);
        copy_done(q.ext_oneapi_memcpy2d(dst, dpitch, src, spitch, width, height), q, dst, src);
    });
}
Error memcpy_peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, Stream s) {
    if (dst_dev != 0 || src_dev != 0) return fail(kErrorUnsupported);
    return memcpy_async(dst, src, bytes, kDeviceToDevice, s);
}

// ---- streams
Error stream_create(Stream* s, unsigned) {
    return guarded([&] {
        sycl::queue& d = default_queue();
        auto* q = new sycl::queue(d.get_context(), d.get_device(), sycl::property::queue::in_order());
        {
            std::lock_guard<std::mutex> lk(streams_mu());
            streams().insert(q);
        }
        *s = reinterpret_cast<Stream>(q);
    });
}
Error stream_destroy(Stream s) {
    if (!s) return kSuccess;
    auto* q = reinterpret_cast<sycl::queue*>(s);
    Error e = guarded([&] { q->wait_and_throw(); });
    {
        std::lock_guard<std::mutex> lk(streams_mu());
        streams().erase(q);
    }
    delete q;
    return e;
}
Error stream_synchronize(Stream s) { return guarded([&] { q_of(s).wait_and_throw(); }); }
Error stream_query(Stream s) {
    bool empty = true;
    Error e = guarded([&] { empty = q_of(s).ext_oneapi_empty(); });
    if (e != kSuccess) return e;
    return empty ? kSuccess : kNotReady;
}
// CUDA's capture follows a fork: a stream that waits on an event recorded during a capture joins that capture, and the
// capture's end needs it joined back (Inkling2::fork() / join() on its side stream).  Here the joining stream's work
// goes on the captured queue itself (q_of()'s redirects) until the capture ends: after what was given before the
// fork, as the event asks, and before the join.
Error stream_wait_event(Stream s, Event e, unsigned) {
    if (!e) return kSuccess;
    return guarded([&] {
        sycl::queue* raw = s ? reinterpret_cast<sycl::queue*>(s) : &any_queue();
        sycl::event ev;
        {
            // e->graph is read under the lock: a capture's end or its graph's destruction on another thread clears it
            std::lock_guard<std::mutex> lk(capture_mu());
            if (!e->recorded) return;   // CUDA: waiting on a never-recorded event is a no-op
            if (e->graph && !captures().count(raw)) {
                bool added = false;
                {
                    std::lock_guard<std::mutex> rl(redirect_mu());
                    added = redirects().emplace(raw, e->graph->home).second;
                }
                if (added) {
                    e->graph->joined.push_back(raw);
                    g_redirects.fetch_add(1, std::memory_order_acq_rel);
                }
                return;   // the same in-order queue as the event's: nothing to wait for
            }
            ev = e->ev;
        }
        q_of(s).ext_oneapi_submit_barrier({ev});
    });
}
Error launch_host_func(Stream s, HostFn fn, void* arg) {
    return guarded([&] { q_of(s).submit([&](sycl::handler& h) { h.host_task([fn, arg] { fn(arg); }); }); });
}

// ---- events
Error event_create(Event* e, unsigned) {
    *e = new EventImpl();
    return kSuccess;
}
Error event_destroy(Event e) {
    if (e) {
        std::lock_guard<std::mutex> lk(capture_mu());
        detach_event(e);
    }
    delete e;
    return kSuccess;
}
Error event_record(Event e, Stream s) {
    if (!e) return fail(kErrorInvalidValue);
    return guarded([&] {
        sycl::queue& q = q_of(s);
        // the barrier goes in with the lock held, so it is in the capture exactly when the event belongs to it
        // (begin_capture() and end_capture() start and stop the recording with the lock held too)
        std::lock_guard<std::mutex> lk(capture_mu());
        auto it = captures().find(&q);
        detach_event(e);
        if (it != captures().end()) {
            e->graph = it->second;
            e->graph->events.insert(e);
        }
        e->ev = q.ext_oneapi_submit_barrier();
        e->recorded = true;
        e->host_time = std::chrono::steady_clock::now();
    });
}
// a copy of the event's state, taken with capture_mu held (event_record() on another thread writes it)
static bool recorded_ev(Event e, sycl::event* ev, std::chrono::steady_clock::time_point* t = nullptr) {
    std::lock_guard<std::mutex> lk(capture_mu());
    if (!e->recorded) return false;
    *ev = e->ev;
    if (t) *t = e->host_time;
    return true;
}
Error event_query(Event e) {
    sycl::event ev;
    if (!e || !recorded_ev(e, &ev)) return kSuccess;
    bool done = false;
    Error rc = guarded([&] {
        done = ev.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
    });
    if (rc != kSuccess) return rc;
    return done ? kSuccess : kNotReady;
}
Error event_synchronize(Event e) {
    sycl::event ev;
    if (!e || !recorded_ev(e, &ev)) return kSuccess;
    return guarded([&] { ev.wait_and_throw(); });
}
// no profiling queues: the host clock at the two records, after both completed (a coarse figure, for logs only)
Error event_elapsed_ms(float* ms, Event a, Event b) {
    sycl::event ea, eb;
    std::chrono::steady_clock::time_point ta, tb;
    if (!a || !b || !recorded_ev(a, &ea, &ta) || !recorded_ev(b, &eb, &tb)) return fail(kErrorInvalidValue);
    Error rc = guarded([&] { ea.wait_and_throw(); eb.wait_and_throw(); });
    if (rc != kSuccess) return rc;
    *ms = std::chrono::duration<float, std::milli>(tb - ta).count();
    return kSuccess;
}

// ---- graphs: the stream's commands recorded into a SYCL command graph
Error begin_capture(Stream s) {
    sycl::queue& q = q_of(s);
    if (!s) return fail(kErrorUnsupported);   // CUDA refuses to capture the legacy default stream too
    if (const char* v = std::getenv("STRATA_SYCL_GRAPHS"); v && v[0] == '0') return fail(kErrorUnsupported);
    return guarded([&] {
        auto* g = new GraphImpl{sx::command_graph<sx::graph_state::modifiable>(q.get_context(), q.get_device())};
        g->home = &q;
        std::lock_guard<std::mutex> lk(capture_mu());
        g->g.begin_recording(q);
        captures()[&q] = g;
    });
}
Error end_capture(Stream s, Graph* out) {
    sycl::queue& q = q_of(s);
    GraphImpl* g = nullptr;
    Error rc = kSuccess;
    {
        std::lock_guard<std::mutex> lk(capture_mu());
        auto it = captures().find(&q);
        if (it == captures().end()) return fail(kErrorInvalidValue);
        g = it->second;
        captures().erase(it);
        {
            std::lock_guard<std::mutex> rl(redirect_mu());
            for (sycl::queue* j : g->joined)
                if (redirects().erase(j)) g_redirects.fetch_sub(1, std::memory_order_acq_rel);
            g->joined.clear();
        }
        forget_events(g);
        // with the lock held: an event recorded on q from now on is outside the graph, and its barrier too
        rc = guarded([&] { g->g.end_recording(q); });
    }
    if (rc == kSuccess) rc = guarded([&] { g->nodes = g->g.get_nodes().size(); });
    if (rc != kSuccess) {
        delete g;
        if (out) *out = nullptr;
        return rc;
    }
    *out = g;
    return kSuccess;
}
Error graph_node_count(Graph g, size_t* n) {
    if (!g) return fail(kErrorInvalidValue);
    *n = g->nodes;
    return kSuccess;
}
Error graph_instantiate(GraphExec* x, Graph g) {
    if (!g) return fail(kErrorInvalidValue);
    return guarded([&] { *x = new GraphExecImpl{g->g.finalize()}; });
}
Error graph_launch(GraphExec x, Stream s) {
    if (!x) return fail(kErrorInvalidValue);
    return guarded([&] { q_of(s).ext_oneapi_graph(x->x); });
}
Error graph_upload(GraphExec, Stream) { return kSuccess; }
Error graph_destroy(Graph g) {
    if (g) {
        std::lock_guard<std::mutex> lk(capture_mu());
        forget_events(g);
        for (auto it = captures().begin(); it != captures().end();)   // a graph destroyed while still captured
            it = it->second == g ? captures().erase(it) : std::next(it);
        std::lock_guard<std::mutex> rl(redirect_mu());
        for (sycl::queue* j : g->joined)
            if (redirects().erase(j)) g_redirects.fetch_sub(1, std::memory_order_acq_rel);
        g->joined.clear();
    }
    delete g;
    return kSuccess;
}
Error graph_exec_destroy(GraphExec x) {
    delete x;
    return kSuccess;
}

}  // namespace strata::gpu
