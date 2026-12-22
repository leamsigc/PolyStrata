// engine/sycl/poly_tests/graph_events_test.cpp - the lifetimes of events and graphs in runtime.cpp: events recorded
// during a capture (a fork onto a second stream and its join), one destroyed while captured, the capture's end, the
// graph's destruction, then waits on and records of those events outside any capture, and eager work on the
// forked stream after the first is gone.  Host code over poly_compat.  Needs the GPU.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
static int fails = 0;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::printf("FAIL %s: %d\n", w, (int) e); ++fails; } }
int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 77;
    const size_t n = 1 << 20;
    float *a, *b, *c;
    ck(cudaMalloc((void**) &a, n * 4), "malloc"); ck(cudaMalloc((void**) &b, n * 4), "malloc"); ck(cudaMalloc((void**) &c, n * 4), "malloc");
    std::vector<float> h(n, 1.5f), r(n);
    ck(cudaMemcpy(a, h.data(), n * 4, cudaMemcpyHostToDevice), "h2d");
    for (int round = 0; round < 3; ++round) {
        cudaStream_t s, s2;
        ck(cudaStreamCreate(&s), "stream"); ck(cudaStreamCreate(&s2), "stream2");
        cudaEvent_t fork, join, gone, later;
        ck(cudaEventCreate(&fork), "ev"); ck(cudaEventCreate(&join), "ev"); ck(cudaEventCreate(&gone), "ev"); ck(cudaEventCreate(&later), "ev");
        // 1. a capture with a fork onto s2 and its join, an event destroyed while captured
        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin");
        ck(cudaMemcpyAsync(b, a, n * 4, cudaMemcpyDeviceToDevice, s), "copy a->b");
        ck(cudaEventRecord(fork, s), "record fork");
        ck(cudaStreamWaitEvent(s2, fork, 0), "s2 joins");
        ck(cudaMemcpyAsync(c, b, n * 4, cudaMemcpyDeviceToDevice, s2), "copy b->c on s2");
        ck(cudaEventRecord(join, s2), "record join");
        ck(cudaStreamWaitEvent(s, join, 0), "s waits join");
        ck(cudaEventRecord(gone, s), "record gone");
        ck(cudaEventDestroy(gone), "destroy mid-capture");
        cudaGraph_t g = nullptr;
        ck(cudaStreamEndCapture(s, &g), "end");
        cudaGraphExec_t x = nullptr;
        ck(cudaGraphInstantiate(&x, g, 0), "instantiate");
        ck(cudaMemset(c, 0, n * 4), "clear c");
        ck(cudaGraphLaunch(x, s), "launch");
        ck(cudaStreamSynchronize(s), "sync s");
        ck(cudaMemcpy(r.data(), c, n * 4, cudaMemcpyDeviceToHost), "d2h");
        if (r[0] != 1.5f || r[n - 1] != 1.5f) { std::printf("FAIL graph result %g\n", r[0]); ++fails; }
        // 2. the graph goes; its events are waited on and recorded again outside any capture
        ck(cudaGraphExecDestroy(x), "exec destroy");
        ck(cudaGraphDestroy(g), "graph destroy");
        ck(cudaStreamWaitEvent(s2, fork, 0), "wait on a captured event after its graph");
        ck(cudaStreamWaitEvent(s, join, 0), "wait on a captured event after its graph");
        ck(cudaEventSynchronize(fork), "sync captured event");
        ck(cudaEventQuery(join), "query captured event");
        // 3. s goes; s2's eager work must run on s2 itself (no capture's redirect left)
        ck(cudaStreamDestroy(s), "destroy s");
        ck(cudaMemsetAsync(c, 0, n * 4, s2), "clear c on s2");
        ck(cudaMemcpyAsync(c, a, n * 4, cudaMemcpyDeviceToDevice, s2), "eager copy on s2");
        ck(cudaEventRecord(later, s2), "record outside a capture");
        ck(cudaEventSynchronize(later), "sync later");
        ck(cudaMemcpy(r.data(), c, n * 4, cudaMemcpyDeviceToHost), "d2h");
        if (r[0] != 1.5f) { std::printf("FAIL eager s2 result %g\n", r[0]); ++fails; }
        ck(cudaEventDestroy(fork), "ev destroy"); ck(cudaEventDestroy(join), "ev destroy"); ck(cudaEventDestroy(later), "ev destroy");
        ck(cudaStreamDestroy(s2), "destroy s2");
    }
    std::printf("event/graph lifetimes: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
