// engine/sycl/poly_tests/graph_threads_test.cpp - runtime.cpp's events and captures used from two threads at once:
// one thread captures a stream, records an event into the capture, ends the capture and destroys the graph, over and
// over; the other waits on that event from a second stream all the while, so its wait reads the event's graph while
// the capture ends or the graph goes.  Every call must succeed, and the second stream must be its own afterwards (no
// capture's redirect left).  Host code over poly_compat.  Needs the GPU.
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>
static std::atomic<int> fails{0};
static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        if (fails.fetch_add(1) < 10) std::printf("FAIL %s: %d\n", w, (int) e);
    }
}
int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 77;
    const size_t n = 1 << 16;
    const int rounds = 2000;
    float *a, *b, *c;
    ck(cudaMalloc((void**) &a, n * 4), "malloc"); ck(cudaMalloc((void**) &b, n * 4), "malloc"); ck(cudaMalloc((void**) &c, n * 4), "malloc");
    std::vector<float> h(n, 2.5f), r(n);
    ck(cudaMemcpy(a, h.data(), n * 4, cudaMemcpyHostToDevice), "h2d");
    cudaStream_t s, s2;
    ck(cudaStreamCreate(&s), "stream"); ck(cudaStreamCreate(&s2), "stream2");
    cudaEvent_t ev;
    ck(cudaEventCreate(&ev), "event");
    std::atomic<bool> done{false};
    long waits = 0;
    std::thread waiter([&] {
        while (!done.load(std::memory_order_acquire)) {
            ck(cudaStreamWaitEvent(s2, ev, 0), "wait on the event from the other thread");
            ++waits;
            std::this_thread::sleep_for(std::chrono::microseconds(5));   // a few hundred thousand barriers at most
        }
    });
    for (int i = 0; i < rounds; ++i) {
        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin");
        ck(cudaMemcpyAsync(b, a, n * 4, cudaMemcpyDeviceToDevice, s), "copy in the capture");
        ck(cudaEventRecord(ev, s), "record in the capture");
        cudaGraph_t g = nullptr;
        ck(cudaStreamEndCapture(s, &g), "end");
        if (i % 2) ck(cudaEventRecord(ev, s), "record outside the capture");
        ck(cudaGraphDestroy(g), "graph destroy");
    }
    done.store(true, std::memory_order_release);
    waiter.join();
    ck(cudaStreamSynchronize(s), "sync s");
    ck(cudaStreamSynchronize(s2), "sync s2");
    // s2's own work: nothing of a capture is left to send it elsewhere, and s can go first
    ck(cudaStreamDestroy(s), "destroy s");
    ck(cudaMemsetAsync(c, 0, n * 4, s2), "clear c on s2");
    ck(cudaMemcpyAsync(c, a, n * 4, cudaMemcpyDeviceToDevice, s2), "copy on s2");
    ck(cudaStreamSynchronize(s2), "sync s2");
    ck(cudaMemcpy(r.data(), c, n * 4, cudaMemcpyDeviceToHost), "d2h");
    if (r[0] != 2.5f || r[n - 1] != 2.5f) { std::printf("FAIL s2 result %g\n", r[0]); fails.fetch_add(1); }
    ck(cudaEventDestroy(ev), "event destroy");
    ck(cudaStreamDestroy(s2), "destroy s2");
    std::printf("events across threads: %d captures, %ld waits: %s\n", rounds, waits, fails.load() ? "FAIL" : "ok");
    return fails.load() ? 1 : 0;
}
