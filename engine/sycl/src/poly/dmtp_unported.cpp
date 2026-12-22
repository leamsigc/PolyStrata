// engine/sycl/src/poly/dmtp_unported.cpp - Qwen4's DMTP drafter (src/poly/dmtp_poly.cu) is not on SYCL yet.
//
// load() refuses, so --dmtp stops at load with the reason (qwen4.cpp's load_drafter() turns a failed load into an
// error), and no other member is reached: those stop the run with their name, as unported.cpp's entry points do.
#include "poly/dmtp_poly.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::poly {
namespace {
[[noreturn]] void unported(const char* what) {
    std::fprintf(stderr, "strata-poly sycl: no SYCL code for DmtpDrafter::%s yet\n", what);
    std::fflush(stderr);
    std::_Exit(3);
}
}  // namespace

DmtpDrafter::DmtpDrafter() = default;
DmtpDrafter::~DmtpDrafter() = default;

DmtpWeightFormat DmtpDrafter::parse_weight_format(const char*, DmtpWeightFormat fallback) { return fallback; }
int DmtpDrafter::resolve_full_window(int, int, size_t) { return 0; }

bool DmtpDrafter::load(const std::string&, int, std::string& err, const LoadOptions&) {
    err = "the DMTP drafter of this model (dmtp_poly.cu) is not supported on SYCL yet";
    return false;
}
bool DmtpDrafter::bind_device_embed(const void*, uint32_t, int64_t, std::string&) { unported("bind_device_embed"); }
bool DmtpDrafter::bind_host_embed(HostEmbedFn, std::string&) { unported("bind_host_embed"); }
bool DmtpDrafter::bind_head(const void*, uint32_t, int64_t, const std::vector<int32_t>&, std::string&, float,
                            const void*) {
    unported("bind_head");
}
void DmtpDrafter::set_draft_sources(const int32_t*, const float*, const float*) { unported("set_draft_sources"); }
bool DmtpDrafter::prepare(std::string&) { unported("prepare"); }
bool DmtpDrafter::warm_commit(std::string&) { unported("warm_commit"); }
void DmtpDrafter::reset() { unported("reset"); }
bool DmtpDrafter::context(const float*, int64_t, int64_t, std::string&, bool) { unported("context"); }
bool DmtpDrafter::context_bf16(const uint16_t*, int64_t, int64_t, std::string&, bool) { unported("context_bf16"); }
bool DmtpDrafter::commit_after(void*, const float*, int, int64_t, std::string&) { unported("commit_after"); }
void DmtpDrafter::wait_early_commit(void*) { unported("wait_early_commit"); }
bool DmtpDrafter::early_commit_sync(std::string&) { unported("early_commit_sync"); }
bool DmtpDrafter::draft(int64_t, int32_t, int32_t, int32_t*, float*, int&, std::string&, void*) {
    unported("draft");
}
bool DmtpDrafter::draft_launch(int64_t, int32_t, int32_t, std::string&, void*) { unported("draft_launch"); }
bool DmtpDrafter::draft_finish(int32_t*, float*, int&, std::string&) { unported("draft_finish"); }
bool DmtpDrafter::draft_core(const float*, const float*, int64_t, float*, float*, std::string&) {
    unported("draft_core");
}
void DmtpDrafter::set_graphs_enabled(bool) { unported("set_graphs_enabled"); }
bool DmtpDrafter::loaded() const { return false; }
bool DmtpDrafter::bound() const { return false; }
bool DmtpDrafter::uses_host_embed() const { return false; }
const DmtpDrafter::Config& DmtpDrafter::config() const { unported("config"); }
DmtpWeightFormat DmtpDrafter::weight_format() const { unported("weight_format"); }
const char* DmtpDrafter::weight_format_name() const { unported("weight_format_name"); }
int DmtpDrafter::full_ring_window() const { unported("full_ring_window"); }
int DmtpDrafter::full_ring_cap() const { unported("full_ring_cap"); }
bool DmtpDrafter::l4_is_q8() const { unported("l4_is_q8"); }
bool DmtpDrafter::head_screen() const { return false; }
int DmtpDrafter::device() const { unported("device"); }
uint64_t DmtpDrafter::vram_bytes() const { return 0; }
float* DmtpDrafter::landing() const { unported("landing"); }
void* DmtpDrafter::stream() const { unported("stream"); }
void DmtpDrafter::tap_copy_rows(const float*, int64_t, float*, int64_t, int, int, void*) {
    unported("tap_copy_rows");
}
void DmtpDrafter::f32_to_bf16(const float*, uint16_t*, size_t, void*) { unported("f32_to_bf16"); }
void DmtpDrafter::gather_embed_rows(const void*, uint32_t, int64_t, const int32_t*, int, int, float*, void*) {
    unported("gather_embed_rows");
}

}  // namespace strata::poly
