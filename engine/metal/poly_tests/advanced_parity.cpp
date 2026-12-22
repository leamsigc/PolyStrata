#include "test_utils.hpp"
#include "strata/gpu/metal.hpp"
#include "../src/poly/bell_compat.hpp"
#include "strata/poly/kernels.hpp"
#include <algorithm>
#include <atomic>
#include <deque>
#include <numeric>
using namespace strata::poly;
float sigmoid(float x){return 1/(1+std::exp(-x));}
int hyper(){
    constexpr int n=96,rows=3;auto r=values(rows*4*n),fn=values(24*4*n,.02f),scale=std::vector<float>{.7f,.8f,.9f},base=values(24,.3f);
    std::vector<float> mix(rows*25),w(rows*20),out(rows*n),post=r,mean(rows*n),head(rows*n);
    for(int row=0;row<rows;++row){float rs=0,m[24]{};for(int i=0;i<4*n;++i){float v=r[row*4*n+i];rs+=v*v;for(int k=0;k<24;++k)m[k]+=v*fn[k*4*n+i];}rs=1/std::sqrt(rs/(4*n)+1e-5f);
        float pre[4],comb[16];for(int h=0;h<4;++h){pre[h]=sigmoid(m[h]*rs*scale[0]+base[h])+1e-6f;w[row*20+h]=2*sigmoid(m[4+h]*rs*scale[1]+base[4+h]);}
        for(int h=0;h<4;++h){float mx=-INFINITY,sum=0;for(int d=0;d<4;++d){int k=d+4*h;comb[k]=m[8+k]*rs*scale[2]+base[8+k];mx=std::max(mx,comb[k]);}for(int d=0;d<4;++d){comb[d+4*h]=std::exp(comb[d+4*h]-mx);sum+=comb[d+4*h];}for(int d=0;d<4;++d)comb[d+4*h]=comb[d+4*h]/sum+1e-6f;}
        for(int it=0;it<5;++it){if(it)for(int h=0;h<4;++h){float sum=1e-6f;for(int d=0;d<4;++d)sum+=comb[d+4*h];for(int d=0;d<4;++d)comb[d+4*h]/=sum;}
            for(int d=0;d<4;++d){float sum=1e-6f;for(int h=0;h<4;++h)sum+=comb[d+4*h];for(int h=0;h<4;++h)comb[d+4*h]/=sum;}}
        for(int k=0;k<16;++k)w[row*20+4+k]=comb[k];
        for(int i=0;i<n;++i){for(int h=0;h<4;++h){out[row*n+i]+=r[(row*4+h)*n+i]*pre[h];mean[row*n+i]+=r[(row*4+h)*n+i]*.25f;}head[row*n+i]=out[row*n+i];
            for(int d=0;d<4;++d){float v=out[row*n+i]*w[row*20+d];for(int h=0;h<4;++h)v+=r[(row*4+h)*n+i]*comb[d+4*h];post[(row*4+d)*n+i]=v;}}
    }
    Buffer R(r),FN(fn),SC(scale),BA(base),M(rows*25*4),W(rows*20*4),O(rows*n*4),H(rows*n*4),ME(rows*n*4);
    hc_pre(R.as(),FN.as(),SC.as(),BA.as(),M.as(),W.as(),O.as(),n,rows,1e-5f,1e-6f,5,nullptr);
    int bad=compare(W.read(rows*20),w,"HC weights")+compare(O.read(rows*n),out,"HC read");
    hc_head(R.as(),FN.as(),SC.as(),BA.as(),M.as(),H.as(),n,rows,1e-5f,1e-6f,nullptr);
    hc_mean(R.as(),ME.as(),n,rows,nullptr);
    bad+=compare(H.read(rows*n),head,"HC head")+compare(ME.read(rows*n),mean,"HC mean");
    hc_post(O.as(),W.as(),R.as(),n,rows,nullptr);return bad+compare(R.read(r.size()),post,"HC write");
}
int recurrence(int dim,int rows){
    const int heads=2,n=dim*heads,snaps=std::min(rows,4),state_n=heads*dim*dim;const size_t plane=rows*n;
    auto x=values(3*plane,.2f),state=values(9*n,.1f),wq=values(4*n,.7f),wk=values(4*n,.6f),wv=values(4*n,.8f);auto refstate=state;
    std::vector<float> conv(x.size()),conv_snap(size_t(snaps)*state.size());
    for(int c=0;c<3*n;++c){int m=c/n,d=c%n;const auto& weights=m==0?wq:m==1?wk:wv;float* st=refstate.data()+c*3;
        for(int row=0;row<rows;++row){size_t at=(size_t(m)*rows+row)*n+d;float v=st[0]*weights[4*d]+st[1]*weights[4*d+1]+st[2]*weights[4*d+2]+x[at]*weights[4*d+3];conv[at]=v*sigmoid(v);st[0]=st[1];st[1]=st[2];st[2]=x[at];if(row<snaps)std::copy(st,st+3,conv_snap.data()+size_t(row)*state.size()+c*3);}}
    Buffer X(x),ST(state),WQ(wq),WK(wk),WV(wv),CV(conv.size()*4),CS(conv_snap.size()*4);
    kda_conv(X.as(),ST.as(),WQ.as(),WK.as(),WV.as(),CV.as(),n,rows,nullptr,CS.as(),state.size(),snaps);
    int bad=compare(CV.read(conv.size()),conv,"KDA conv")+compare(ST.read(state.size()),refstate,"KDA conv state")+compare(CS.read(conv_snap.size()),conv_snap,"KDA conv snapshots");
    auto g1=values(plane,.2f),a=values(heads,.2f),beta=values(rows*heads),s=values(state_n,.02f),g2=values(plane),norm=values(dim,.7f);auto expected=s;
    std::vector<float> out(plane),snap(size_t(snaps)*state_n);
    for(int row=0;row<rows;++row)for(int h=0;h<heads;++h){std::vector<float> q(dim),k(dim),decay(dim),o(dim);float qs=0,ks=0;
        for(int j=0;j<dim;++j){size_t at=size_t(row)*n+h*dim+j;q[j]=conv[at];k[j]=conv[plane+at];qs+=q[j]*q[j];ks+=k[j]*k[j];decay[j]=std::exp(-5.f/(1+std::exp(g1[at]*a[h])));}
        for(int j=0;j<dim;++j){q[j]=q[j]/std::sqrt(qs+1e-6f)/std::sqrt(float(dim));k[j]/=std::sqrt(ks+1e-6f);}
        float os=0;for(int j=0;j<dim;++j){float* col=expected.data()+(h*dim+j)*dim;float sk=0;for(int i=0;i<dim;++i)sk=std::fma(col[i]*decay[i],k[i],sk);float delta=(conv[2*plane+size_t(row)*n+h*dim+j]-sk)*sigmoid(beta[row*heads+h]);
            for(int i=0;i<dim;++i){col[i]=std::fma(col[i],decay[i],k[i]*delta);o[j]=std::fma(col[i],q[i],o[j]);}os+=o[j]*o[j];}
        for(int j=0;j<dim;++j){size_t at=size_t(row)*n+h*dim+j;out[at]=o[j]/std::sqrt(os/dim+1e-5f)*norm[j]*sigmoid(g2[at]);}
        if(row<snaps)std::copy(expected.begin()+h*dim*dim,expected.begin()+(h+1)*dim*dim,snap.begin()+size_t(row)*state_n+h*dim*dim);
    }
    Buffer G1(g1),A(a),B(beta),S(s),G2(g2),N(norm),O(out.size()*4),SN(snap.size()*4);
    kda_step(CV.as(),G1.as(),A.as(),B.as(),S.as(),G2.as(),N.as(),O.as(),dim,heads,rows,-5,1e-5,nullptr,SN.as(),state_n,snaps);
    return bad+compare(O.read(out.size()),out,"KDA outputs",2e-4)+compare(S.read(s.size()),expected,"KDA state",2e-4)+compare(SN.read(snap.size()),snap,"KDA snapshots",2e-4);
}
int indexer(int dim,int heads){
    const int rows=5,pos=11,kpool=4,ring=20,npool=4,top=2,stride=12;
    auto keys=values(ring*dim),gates=values(ring*dim,.3f),ape=values(kpool*dim,.2f),q=values(rows*heads*dim,.2f),weight=values(rows*heads);
    std::vector<float> pools(npool*dim),scores(rows*npool),zeros(ring*2*dim),expected(rows*stride,-1);
    for(int pool=0;pool<npool;++pool)for(int d=0;d<dim;++d){float mx=-INFINITY,sum=0,v=0;for(int k=0;k<kpool;++k)mx=std::max(mx,gates[(pool*kpool+k)*dim+d]+ape[k*dim+d]);for(int k=0;k<kpool;++k){float w=std::exp(gates[(pool*kpool+k)*dim+d]+ape[k*dim+d]-mx);sum+=w;v+=w*keys[(pool*kpool+k)*dim+d];}pools[pool*dim+d]=v/sum;}
    for(int row=0;row<rows;++row)for(int p=0;p<(pos+row+1)/kpool;++p){float v=0;for(int h=0;h<heads;++h){float dot=0;for(int d=0;d<dim;++d)dot=std::fma(q[(row*heads+h)*dim+d],pools[p*dim+d],dot);v+=std::max(dot,0.f)*weight[row*heads+h]/std::sqrt(float(dim*heads));}scores[row*npool+p]=v;}
    Buffer K(keys),G(gates),APE(ape),R(zeros),P(pools.size()*4),Q(q),W(weight),SC(std::vector<float>(scores.size(),0)),SEL(rows*stride*4);
    idx_store(K.as(),G.as(),R.as(),ring,dim,0,16,nullptr);idx_pool(R.as(),ring,P.as(),APE.as(),dim,kpool,0,16,nullptr);
    idx_score(Q.as(),W.as(),P.as(),SC.as(),npool,dim,heads,kpool,pos,rows,nullptr);int bad=compare(P.read(pools.size()),pools,"GLM pools")+compare(SC.read(scores.size()),scores,"GLM indexer scores");
    idx_select(SC.as(),npool,SEL.as<int>(),stride,top,kpool,pos,rows,nullptr);auto got=SEL.read<int>(rows*stride);
    for(int row=0;row<rows;++row){std::vector<int> order((pos+row+1)/kpool);std::iota(order.begin(),order.end(),0);std::stable_sort(order.begin(),order.end(),[&](int a,int b){return scores[row*npool+a]>scores[row*npool+b];});
        for(int i=0;i<top;++i)for(int k=0;k<kpool;++k)bad+=got[row*stride+i*kpool+k]!=order[i]*kpool+k;
        for(int k=0;k<(pos+row+1)%kpool;++k)bad+=got[row*stride+top*kpool+k]!=int(order.size())*kpool+k;}
    std::printf("GLM selection: %d total mismatches\n",bad);return bad;
}
int latent_attention(){
 const int dim=256,heads=3,rows=4,pos=15,kpool=4,top=8,stride=12,dense=1,cells=32;
 auto q=values(rows*heads*dim,.2f),cache=values(cells*dim,.4f);std::vector<_Float16> half(cache.begin(),cache.end());
 std::vector<int> sel(rows*stride);for(int r=0;r<rows;++r){for(int i=0;i<top;++i)sel[r*stride+i]=(i*3)%(pos+r+1);for(int i=0;i<(pos+r+1)%kpool;++i)sel[r*stride+top+i]=(pos+r+1)/kpool*kpool+i;}
 std::vector<float> ref(q.size());for(int r=0;r<rows;++r)for(int h=0;h<heads;++h){int count=r<dense?pos+r+1:top+(pos+r+1)%kpool;std::vector<double> sum(dim);double den=0;
  for(int i=0;i<count;++i){int cell=r<dense?i:sel[r*stride+i];double dot=0;for(int d=0;d<dim;++d)dot+=q[(r*heads+h)*dim+d]*float(half[cell*dim+d]);double e=std::exp(dot/16);den+=e;for(int d=0;d<dim;++d)sum[d]+=e*float(half[cell*dim+d]);}
  for(int d=0;d<dim;++d)ref[(r*heads+h)*dim+d]=sum[d]/den;
 }
 Buffer Q(q),C(half.size()*2),SEL(sel.size()*4),O(q.size()*4);C.put(half.data(),half.size()*2);SEL.put(sel.data(),sel.size()*4);
 dsa_attend(nullptr,Q.as(),C.as<uint16_t>(),SEL.as<int>(),stride,top,kpool,pos,rows,dense,nullptr,nullptr,32,O.as(),dim,heads,1.f/16,nullptr);
 return compare(O.read(q.size()),ref,"GLM dense/sparse latent attention");
}
int metal_doorbell() {
    if constexpr (!strata::poly::metal_bell::kHasNativeBell<g::Stream>) {
        std::printf("metal_doorbell: SKIP (native Metal bell API not available)\n");
        return 0;
    }
    int bad = 0;
    g::Stream stream = nullptr;
    ck(g::stream_create(&stream));
    constexpr int n = 2, n_used = 4, n_embd = 64, n_exp = 8;
    // Experts 0, 2, 5 cached (non-null dummy pointers); 1, 3, 4, 6, 7 missing (nullptr).
    Buffer dummy_w(64);
    std::vector<const void*> tab(n_exp, nullptr);
    tab[0] = dummy_w.ptr;
    tab[2] = dummy_w.ptr;
    tab[5] = dummy_w.ptr;
    Buffer d_tab(tab.size() * sizeof(void*));
    d_tab.put(tab.data(), tab.size() * sizeof(void*));

    // Layer 0 picks: row 0 -> {0(hit), 1(miss,0.3), 3(miss,0.05), 5(hit)}
    //                row 1 -> {2(hit), 4(miss,0.2), 1(miss,0.02), 6(miss,0.04)}
    // With skip_weight=0.10: expert 1 has rel 0.3 >= 0.10 on row 0 so BOTH row 0 and row 1 uses of expert 1 are KEPT!
    // Expert 3 (rel 0.05) and expert 6 (rel 0.04) are skipped; expert 4 (rel 0.2) is kept.
    std::vector<int32_t> ids0 = {0, 1, 3, 5, 2, 4, 1, 6};
    std::vector<float> wts0 = {0.55f, 0.30f, 0.05f, 0.10f, 0.74f, 0.20f, 0.02f, 0.04f};
    // Layer 1 picks: all hits {0, 2, 5, 0, 5, 2, 0, 5}
    std::vector<int32_t> ids1 = {0, 2, 5, 0, 5, 2, 0, 5};
    std::vector<float> wts1(n * n_used, 0.25f);

    auto xn = values(n * n_embd, 0.5f);
    auto fo_init = values(n * n_embd, 1.0f);
    Buffer d_ids0(ids0.size() * 4), d_wts0(wts0), d_ids1(ids1.size() * 4), d_wts1(wts1);
    d_ids0.put(ids0.data(), ids0.size() * 4);
    d_ids1.put(ids1.data(), ids1.size() * 4);
    Buffer d_xn(xn), d_bell_ids(kMetalBellMaxJobs * 4), d_slots(2 * sizeof(MetalBellSlot));
    Buffer d_bell_x(n * n_embd * 4), d_bell_cpu(n * n_embd * 4), d_fo(fo_init);

    auto* h_slots = static_cast<MetalBellSlot*>(g::host_view(d_slots.ptr));
    auto* h_bx = static_cast<float*>(g::host_view(d_bell_x.ptr));
    auto* h_bcpu = static_cast<float*>(g::host_view(d_bell_cpu.ptr));

    // Capture a 2-slot doorbell graph (verifying ICB segmentation + MTLSharedEvent signal/wait replay)
    ck(g::begin_capture(stream));
    metal_bell_ring(d_tab.as<const void*>(), d_ids0.as<int32_t>(), d_wts0.as(), d_xn.as(),
                    d_bell_ids.as<int32_t>(), static_cast<MetalBellSlot*>(d_slots.ptr) + 0, d_bell_x.as(),
                    /*il=*/3, n, n_used, n_embd, /*tail_skip=*/0, /*skip_weight=*/0.10f, /*route_top=*/0, stream);
    ck(strata::poly::metal_bell::record_signal(stream, 1));
    ck(strata::poly::metal_bell::record_wait(stream, 2));
    metal_bell_add(static_cast<MetalBellSlot*>(d_slots.ptr) + 0, d_bell_cpu.as(), d_fo.as(), n * n_embd, stream);

    metal_bell_ring(d_tab.as<const void*>(), d_ids1.as<int32_t>(), d_wts1.as(), d_xn.as(),
                    d_bell_ids.as<int32_t>(), static_cast<MetalBellSlot*>(d_slots.ptr) + 1, d_bell_x.as(),
                    /*il=*/4, n, n_used, n_embd, /*tail_skip=*/0, /*skip_weight=*/0.10f, /*route_top=*/0, stream);
    ck(strata::poly::metal_bell::record_signal(stream, 3));
    ck(strata::poly::metal_bell::record_wait(stream, 4));
    metal_bell_add(static_cast<MetalBellSlot*>(d_slots.ptr) + 1, d_bell_cpu.as(), d_fo.as(), n * n_embd, stream);
    g::Graph gr = nullptr;
    ck(g::end_capture(stream, &gr));
    g::GraphExec ex = nullptr;
    ck(g::graph_instantiate(&ex, gr));
    ck(g::graph_destroy(gr));

    for (int rep = 0; rep < 2; ++rep) {
        d_fo.put(fo_init.data(), fo_init.size() * 4);
        const uint64_t base = strata::poly::metal_bell::begin_pass(stream, 2);
        ck(g::graph_launch(ex, stream));
        ck(g::metal::submit(stream));

        if (!strata::poly::metal_bell::wait_host(stream, base + 1, 5000)) { ++bad; break; }
        const MetalBellSlot& s0 = h_slots[0];
        if (s0.il != 3 || s0.n != n || s0.n_used != n_used || s0.n_jobs != 3 || s0.tail_skipped != 2) ++bad;
        // Expected kept jobs: (row=0, e=1), (row=1, e=4), (row=1, e=1)
        if (s0.n_jobs == 3 &&
            (s0.job_row[0] != 0 || s0.job_e[0] != 1 || s0.job_row[1] != 1 || s0.job_e[1] != 4 ||
             s0.job_row[2] != 1 || s0.job_e[2] != 1)) ++bad;
        for (int i = 0; i < n * n_embd; ++i) {
            if (h_bx[i] != xn[i]) { ++bad; break; }
            h_bcpu[i] = float(rep + 1) * 0.25f * float(i % 7);
        }
        h_slots[0].has_cpu = 1;
        strata::poly::metal_bell::signal_host(stream, base + 2);

        if (!strata::poly::metal_bell::wait_host(stream, base + 3, 5000)) { ++bad; break; }
        if (h_slots[1].il != 4 || h_slots[1].n_jobs != 0 || h_slots[1].tail_skipped != 0) ++bad;
        // Poison bell_cpu, set has_cpu = 0 -> bell_add must NOT touch fo!
        for (int i = 0; i < n * n_embd; ++i) h_bcpu[i] = 12345.0f;
        h_slots[1].has_cpu = 0;
        strata::poly::metal_bell::signal_host(stream, base + 4);

        ck(g::stream_synchronize(stream));
        std::vector<float> ref(n * n_embd);
        for (int i = 0; i < n * n_embd; ++i) ref[i] = fo_init[i] + float(rep + 1) * 0.25f * float(i % 7);
        bad += compare(d_fo.read(n * n_embd), ref, "Metal doorbell graph ping-pong", 1e-6f);
    }

    // Verify bell_unwind_host unblocks cleanly and subsequent bell_begin_pass remains monotonic.
    const uint64_t ubase = strata::poly::metal_bell::begin_pass(stream, 2);
    strata::poly::metal_bell::unwind_host(stream, ubase + 4);
    const uint64_t next_base = strata::poly::metal_bell::begin_pass(stream, 1);
    if (next_base < ubase + 4) ++bad;

    // Verify route_rows() maps host_alloc (pinned) destination buffers identically to device buffers.
    {
        const int r_exp = 16, r_used = 4, r_rows = 2;
        auto logits = values(r_rows * r_exp, 0.37f);
        Buffer d_logits(logits), d_ids_out(r_rows * r_used * 4), d_wts_out(r_rows * r_used * 4);
        int32_t* h_ids = nullptr;
        float* h_wts = nullptr;
        ck(g::host_alloc(&h_ids, r_rows * r_used * 4, g::kHostAllocMapped));
        ck(g::host_alloc(&h_wts, r_rows * r_used * 4, g::kHostAllocMapped));
        std::fill_n(h_ids, r_rows * r_used, -99);
        std::fill_n(h_wts, r_rows * r_used, -99.0f);

        route_rows(d_logits.as(), r_exp, r_used, r_rows, /*gate=*/0, 1.0f, nullptr, nullptr, true, 1.0f,
                   d_ids_out.as<int32_t>(), d_wts_out.as(), stream);
        route_rows(d_logits.as(), r_exp, r_used, r_rows, /*gate=*/0, 1.0f, nullptr, nullptr, true, 1.0f,
                   h_ids, h_wts, stream);
        ck(g::stream_synchronize(stream));

        auto ref_ids = d_ids_out.read<int32_t>(r_rows * r_used);
        auto ref_wts = d_wts_out.read(r_rows * r_used);
        for (int i = 0; i < r_rows * r_used; ++i) {
            if (h_ids[i] != ref_ids[i] || h_wts[i] != ref_wts[i]) ++bad;
        }
        ck(g::free_host(h_ids));
        ck(g::free_host(h_wts));
    }

    ck(g::graph_exec_destroy(ex));
    ck(g::stream_destroy(stream));
    std::printf("Metal doorbell: %d errors\n", bad);
    return bad;
}
int metal_doorbell_defer() {
    int bad = 0;
    g::Stream stream = nullptr;
    ck(g::stream_create(&stream));

    auto run_ring_check = [&](const char* label, int n, int n_used, int n_embd,
                              const std::vector<const void*>& tab,
                              const std::vector<int32_t>& ids,
                              const std::vector<float>& wts,
                              int tail_skip, float skip_weight, int route_top, int defer_from,
                              int want_n_jobs = -1, int want_defer_n_jobs = -1, int want_tail_skipped = -1) {
        const int rr = n * n_used;
        auto xn = values(n * n_embd, 0.31f);
        std::vector<float> sentinel_x(n * n_embd, -777.0f);
        Buffer d_tab(tab.size() * sizeof(void*));
        d_tab.put(tab.data(), tab.size() * sizeof(void*));
        Buffer d_ids(ids.size() * 4), d_wts(wts), d_xn(xn);
        d_ids.put(ids.data(), ids.size() * 4);
        Buffer d_bell_ids(kMetalBellMaxJobs * 4), d_slot(sizeof(MetalBellSlot)), d_bell_x(sentinel_x);
        auto* h_slot = static_cast<MetalBellSlot*>(g::host_view(d_slot.ptr));
        std::memset(h_slot, 0x5A, sizeof(MetalBellSlot));

        metal_bell_ring(d_tab.as<const void*>(), d_ids.as<int32_t>(), d_wts.as(), d_xn.as(),
                        d_bell_ids.as<int32_t>(), static_cast<MetalBellSlot*>(d_slot.ptr), d_bell_x.as(),
                        /*il=*/7, n, n_used, n_embd, tail_skip, skip_weight, route_top, stream, defer_from);
        ck(g::stream_synchronize(stream));

        // Build host reference following exact CUDA/host rules.
        struct Job { int row, e, k; float w, rel; };
        std::vector<int32_t> ref_all(rr, -1), ref_bell(rr, -1);
        std::vector<Job> misses;
        int ref_tail = 0;
        for (int row = 0; row < n; ++row) {
            float w_all = 0.0f;
            for (int k = 0; k < n_used; ++k) w_all += wts[row * n_used + k];
            for (int k = 0; k < n_used; ++k) {
                const int r = row * n_used + k;
                if (route_top > 0 && k >= route_top) {
                    ref_all[r] = -1;
                    ref_bell[r] = -1;
                    ++ref_tail;
                    continue;
                }
                const int e = ids[r];
                ref_all[r] = e;
                if (e >= 0 && tab[e] != nullptr) {
                    ref_bell[r] = e;
                } else {
                    ref_bell[r] = -1;
                    if (e >= 0) misses.push_back({row, e, k, wts[r], w_all > 0.0f ? wts[r] / w_all : 1.0f});
                }
            }
        }
        std::vector<Job> kept;
        if (skip_weight > 0.0f) {
            for (size_t i = 0; i < misses.size(); ++i) {
                bool low = true;
                for (size_t j = 0; j < misses.size() && low; ++j)
                    low = (misses[j].e != misses[i].e) || (misses[j].rel < skip_weight);
                if (low) ++ref_tail;
                else kept.push_back(misses[i]);
            }
        } else if (tail_skip > 0) {
            for (size_t i = 0; i < misses.size(); ++i) {
                bool low = true;
                for (size_t j = 0; j < misses.size() && low; ++j)
                    low = (misses[j].e != misses[i].e) || (misses[j].k >= tail_skip);
                if (low) ++ref_tail;
                else kept.push_back(misses[i]);
            }
        } else {
            kept = misses;
        }
        std::vector<Job> ref_imm, ref_def;
        if (defer_from >= 0 && defer_from < n_used) {
            for (size_t i = 0; i < kept.size(); ++i) {
                bool d = true;
                for (size_t j = 0; j < kept.size() && d; ++j)
                    if (kept[j].e == kept[i].e && kept[j].k < defer_from) d = false;
                if (d) ref_def.push_back(kept[i]);
                else ref_imm.push_back(kept[i]);
            }
        } else {
            ref_imm = kept;
        }

        int err = 0;
        if (h_slot->il != 7 || h_slot->n != n || h_slot->n_used != n_used) ++err;
        if (h_slot->n_jobs != int(ref_imm.size()) || h_slot->defer_n_jobs != int(ref_def.size()) ||
            h_slot->tail_skipped != ref_tail || h_slot->has_cpu != 0 || h_slot->has_def_cpu != 0) ++err;
        if (want_n_jobs >= 0 && h_slot->n_jobs != want_n_jobs) ++err;
        if (want_defer_n_jobs >= 0 && h_slot->defer_n_jobs != want_defer_n_jobs) ++err;
        if (want_tail_skipped >= 0 && h_slot->tail_skipped != want_tail_skipped) ++err;
        auto got_bell = d_bell_ids.read<int32_t>(rr);
        for (int r = 0; r < rr; ++r) {
            if (h_slot->all_ids[r] != ref_all[r] || got_bell[r] != ref_bell[r]) ++err;
        }
        for (size_t i = 0; i < ref_imm.size(); ++i) {
            if (h_slot->job_row[i] != ref_imm[i].row || h_slot->job_e[i] != ref_imm[i].e ||
                h_slot->job_k[i] != ref_imm[i].k || h_slot->job_w[i] != ref_imm[i].w) ++err;
            if (i > 0 && h_slot->job_row[i] < h_slot->job_row[i - 1]) ++err;
        }
        for (size_t i = 0; i < ref_def.size(); ++i) {
            const size_t p = ref_imm.size() + i;
            if (h_slot->job_row[p] != ref_def[i].row || h_slot->job_e[p] != ref_def[i].e ||
                h_slot->job_k[p] != ref_def[i].k || h_slot->job_w[p] != ref_def[i].w) ++err;
            if (i > 0 && h_slot->job_row[p] < h_slot->job_row[p - 1]) ++err;
        }
        auto got_x = d_bell_x.read(n * n_embd);
        const auto& exp_x = (ref_imm.empty() && ref_def.empty()) ? sentinel_x : xn;
        for (int i = 0; i < n * n_embd; ++i) {
            if (got_x[i] != exp_x[i]) { ++err; break; }
        }
        if (err) std::printf("FAIL %s: %d mismatches (n_jobs=%d/%zu defer=%d/%zu tail=%d/%d)\n",
                             label, err, h_slot->n_jobs, ref_imm.size(),
                             h_slot->defer_n_jobs, ref_def.size(), h_slot->tail_skipped, ref_tail);
        bad += err;
    };

    Buffer dummy_w(64);
    constexpr int n_exp = 32;
    std::vector<const void*> tab(n_exp, nullptr);
    // Cached experts: even numbers 0, 2, 4, ..., 30 are hits; odd numbers 1, 3, ..., 31 are misses.
    for (int e = 0; e < n_exp; e += 2) tab[e] = dummy_w.ptr;

    // 1. Multi-row n=4, n_used=8 with defer_from = 0, 4, 8.
    {
        constexpr int n = 4, n_used = 8, n_embd = 64;
        std::vector<int32_t> ids = {
            0,  2, 11,  4,  6, 13,  8, 10,  // row 0: misses (k=2,e=11), (k=5,e=13)
            0,  2,  4,  6, 19,  8, 11, 10,  // row 1: misses (k=4,e=19), (k=6,e=11)
            0,  2,  4, 17,  6,  8, 10, 13,  // row 2: misses (k=3,e=17), (k=7,e=13)
            0,  2,  4,  6, 15,  8, 19, 10,  // row 3: misses (k=4,e=15), (k=6,e=19)
        };
        std::vector<float> wts(n * n_used, 0.125f);
        run_ring_check("n=4 defer_from=0", n, n_used, n_embd, tab, ids, wts, 0, 0.0f, 0, 0, 0, 8, 0);
        run_ring_check("n=4 defer_from=4", n, n_used, n_embd, tab, ids, wts, 0, 0.0f, 0, 4, 3, 5, 0);
        run_ring_check("n=4 defer_from=8", n, n_used, n_embd, tab, ids, wts, 0, 0.0f, 0, 8, 8, 0, 0);

        std::vector<int32_t> all_hits(n * n_used, 0);
        run_ring_check("n=4 all hits", n, n_used, n_embd, tab, all_hits, wts, 0, 0.0f, 0, 0, 0, 0, 0);
    }

    // 2. Full 16-row DFlash2 batch (n=16, n_used=8, 128 == kMetalBellMaxJobs) with defer_from = 0, 4, 8.
    {
        constexpr int n = 16, n_used = 8, n_embd = 64;
        std::vector<int32_t> ids(n * n_used, 0);
        std::vector<float> wts(n * n_used, 0.125f);
        for (int row = 0; row < n; ++row) {
            for (int k = 0; k < n_used; ++k) ids[row * n_used + k] = (2 * (k % 8)) % n_exp;
        }
        ids[0 * n_used + 2] = 21;
        ids[1 * n_used + 6] = 21;
        ids[15 * n_used + 7] = 21;
        ids[3 * n_used + 5] = 23;
        ids[10 * n_used + 4] = 23;
        ids[14 * n_used + 7] = 23;
        ids[7 * n_used + 0] = 25;
        ids[15 * n_used + 5] = 27;

        run_ring_check("n=16 defer_from=0", n, n_used, n_embd, tab, ids, wts, 0, 0.0f, 0, 0, 0, 8, 0);
        run_ring_check("n=16 defer_from=4", n, n_used, n_embd, tab, ids, wts, 0, 0.0f, 0, 4, 4, 4, 0);
        run_ring_check("n=16 defer_from=8", n, n_used, n_embd, tab, ids, wts, 0, 0.0f, 0, 8, 8, 0, 0);
    }

    // 3. Combined skip_weight + defer_from, tail_skip + defer_from, and route_top + defer_from.
    {
        constexpr int n = 2, n_used = 8, n_embd = 64;
        std::vector<int32_t> ids = {
            0, 2, 1, 3, 5, 4, 7, 6,
            0, 2, 4, 6, 1, 3, 5, 7,
        };
        std::vector<float> wts = {
            0.30f, 0.25f, 0.04f, 0.04f, 0.20f, 0.10f, 0.02f, 0.05f,
            0.29f, 0.20f, 0.10f, 0.08f, 0.03f, 0.25f, 0.02f, 0.03f,
        };
        run_ring_check("skip_weight+defer", n, n_used, n_embd, tab, ids, wts,
                       /*tail_skip=*/0, /*skip_weight=*/0.10f, /*route_top=*/0, /*defer_from=*/4, 2, 2, 4);
        run_ring_check("tail_skip+defer", n, n_used, n_embd, tab, ids, wts,
                       /*tail_skip=*/6, /*skip_weight=*/0.0f, /*route_top=*/0, /*defer_from=*/4, 4, 2, 2);
        run_ring_check("route_top+defer", n, n_used, n_embd, tab, ids, wts,
                       /*tail_skip=*/0, /*skip_weight=*/0.0f, /*route_top=*/6, /*defer_from=*/4, 4, 1, 4);
    }

    // 4. poly_metal_bell_add: all 4 combinations of (has_cpu, has_def_cpu) plus prev_slot == nullptr.
    {
        constexpr int total = 320;
        auto fo_init = values(total, 1.0f);
        auto cur_cpu = values(total, 0.25f);
        auto def_cpu = values(total, -0.40f);
        std::vector<float> poison(total, 99999.0f);

        Buffer d_slots(2 * sizeof(MetalBellSlot));
        auto* h_slots = static_cast<MetalBellSlot*>(g::host_view(d_slots.ptr));
        auto* dev_slots = static_cast<MetalBellSlot*>(d_slots.ptr);
        Buffer d_cur(total * 4), d_def(total * 4), d_fo(total * 4);

        for (int has_cpu = 0; has_cpu <= 1; ++has_cpu) {
            for (int has_def = 0; has_def <= 1; ++has_def) {
                std::memset(h_slots, 0, 2 * sizeof(MetalBellSlot));
                h_slots[1].has_cpu = has_cpu;
                h_slots[0].has_def_cpu = has_def;
                d_fo.put(fo_init.data(), total * 4);
                d_cur.put(has_cpu ? cur_cpu.data() : poison.data(), total * 4);
                d_def.put(has_def ? def_cpu.data() : poison.data(), total * 4);

                metal_bell_add(dev_slots + 1, d_cur.as(), d_fo.as(), total, stream, dev_slots + 0, d_def.as());
                ck(g::stream_synchronize(stream));

                std::vector<float> ref(total);
                for (int i = 0; i < total; ++i) {
                    ref[i] = fo_init[i] + (has_cpu ? cur_cpu[i] : 0.0f) + (has_def ? def_cpu[i] : 0.0f);
                }
                bad += compare(d_fo.read(total), ref, "Metal bell_add (cur,def)", 1e-6f);
            }
            std::memset(h_slots, 0, 2 * sizeof(MetalBellSlot));
            h_slots[1].has_cpu = has_cpu;
            h_slots[0].has_def_cpu = 1;
            d_fo.put(fo_init.data(), total * 4);
            d_cur.put(has_cpu ? cur_cpu.data() : poison.data(), total * 4);
            metal_bell_add(dev_slots + 1, d_cur.as(), d_fo.as(), total, stream, nullptr, nullptr);
            ck(g::stream_synchronize(stream));
            std::vector<float> ref(total);
            for (int i = 0; i < total; ++i) ref[i] = fo_init[i] + (has_cpu ? cur_cpu[i] : 0.0f);
            bad += compare(d_fo.read(total), ref, "Metal bell_add (prev=null)", 1e-6f);
        }
    }

    // 5. Captured 3-slot ping-pong deferred Metal graph replay.
    if constexpr (!strata::poly::metal_bell::kHasNativeBell<g::Stream>) {
        std::printf("metal_doorbell_defer graph replay: SKIP (native Metal bell API not available)\n");
    } else {
    {
        constexpr int n = 2, n_used = 8, n_embd = 64, total = n * n_embd;
        std::vector<int32_t> ids0 = {0, 1, 2, 4, 6, 3, 8, 10, 0, 2, 4, 6, 8, 10, 12, 14};
        std::vector<int32_t> ids1 = {5, 0, 2, 4, 6, 8, 10, 12, 0, 2, 4, 7, 6, 8, 10, 12};
        std::vector<int32_t> ids2 = {0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 9, 12};
        std::vector<float> wts(n * n_used, 0.125f);

        auto xn0 = values(total, 0.2f), xn1 = values(total, 0.4f), xn2 = values(total, 0.6f);
        auto fo_init = values(total, 1.0f);
        Buffer d_tab(tab.size() * sizeof(void*));
        d_tab.put(tab.data(), tab.size() * sizeof(void*));
        Buffer d_ids0(ids0.size() * 4), d_ids1(ids1.size() * 4), d_ids2(ids2.size() * 4), d_wts(wts);
        d_ids0.put(ids0.data(), ids0.size() * 4);
        d_ids1.put(ids1.data(), ids1.size() * 4);
        d_ids2.put(ids2.data(), ids2.size() * 4);
        Buffer d_xn0(xn0), d_xn1(xn1), d_xn2(xn2), d_bell_ids(kMetalBellMaxJobs * 4);
        Buffer d_slots(3 * sizeof(MetalBellSlot));
        Buffer d_bx0(total * 4), d_bx1(total * 4), d_bcpu(total * 4), d_bdef0(total * 4), d_bdef1(total * 4);
        Buffer d_fo(fo_init);

        auto* h_slots = static_cast<MetalBellSlot*>(g::host_view(d_slots.ptr));
        auto* dev_slots = static_cast<MetalBellSlot*>(d_slots.ptr);
        float* h_bx[2] = {static_cast<float*>(g::host_view(d_bx0.ptr)), static_cast<float*>(g::host_view(d_bx1.ptr))};
        auto* h_bcpu = static_cast<float*>(g::host_view(d_bcpu.ptr));
        float* h_bdef[2] = {static_cast<float*>(g::host_view(d_bdef0.ptr)), static_cast<float*>(g::host_view(d_bdef1.ptr))};
        float* d_bx[2] = {d_bx0.as(), d_bx1.as()};
        float* d_bdef[2] = {d_bdef0.as(), d_bdef1.as()};

        ck(g::begin_capture(stream));
        metal_bell_ring(d_tab.as<const void*>(), d_ids0.as<int32_t>(), d_wts.as(), d_xn0.as(),
                        d_bell_ids.as<int32_t>(), dev_slots + 0, d_bx[0], 0, n, n_used, n_embd, 0, 0.0f, 0, stream, 4);
        ck(strata::poly::metal_bell::record_signal(stream, 1));
        ck(strata::poly::metal_bell::record_wait(stream, 2));
        metal_bell_add(dev_slots + 0, d_bcpu.as(), d_fo.as(), total, stream, nullptr, nullptr);

        metal_bell_ring(d_tab.as<const void*>(), d_ids1.as<int32_t>(), d_wts.as(), d_xn1.as(),
                        d_bell_ids.as<int32_t>(), dev_slots + 1, d_bx[1], 1, n, n_used, n_embd, 0, 0.0f, 0, stream, 0);
        ck(strata::poly::metal_bell::record_signal(stream, 3));
        ck(strata::poly::metal_bell::record_wait(stream, 4));
        metal_bell_add(dev_slots + 1, d_bcpu.as(), d_fo.as(), total, stream, dev_slots + 0, d_bdef[0]);

        metal_bell_ring(d_tab.as<const void*>(), d_ids2.as<int32_t>(), d_wts.as(), d_xn2.as(),
                        d_bell_ids.as<int32_t>(), dev_slots + 2, d_bx[0], 2, n, n_used, n_embd, 0, 0.0f, 0, stream, 8);
        ck(strata::poly::metal_bell::record_signal(stream, 5));
        ck(strata::poly::metal_bell::record_wait(stream, 6));
        metal_bell_add(dev_slots + 2, d_bcpu.as(), d_fo.as(), total, stream, dev_slots + 1, d_bdef[1]);

        g::Graph gr = nullptr;
        ck(g::end_capture(stream, &gr));
        g::GraphExec ex = nullptr;
        ck(g::graph_instantiate(&ex, gr));
        ck(g::graph_destroy(gr));

        for (int rep = 0; rep < 2; ++rep) {
            const float scale = float(rep + 1);
            d_fo.put(fo_init.data(), total * 4);
            const uint64_t base = strata::poly::metal_bell::begin_pass(stream, 3);
            ck(g::graph_launch(ex, stream));
            ck(g::metal::submit(stream));

            if (!strata::poly::metal_bell::wait_host(stream, base + 1, 5000)) { ++bad; break; }
            if (h_slots[0].n_jobs != 1 || h_slots[0].defer_n_jobs != 1) ++bad;
            for (int i = 0; i < total; ++i) {
                if (h_bx[0][i] != xn0[i]) { ++bad; break; }
                h_bcpu[i] = scale * 0.10f * float(i % 5);
            }
            h_slots[0].has_cpu = 1;
            strata::poly::metal_bell::signal_host(stream, base + 2);
            for (int i = 0; i < total; ++i) h_bdef[0][i] = scale * 0.20f * float(i % 7);
            h_slots[0].has_def_cpu = 1;

            if (!strata::poly::metal_bell::wait_host(stream, base + 3, 5000)) { ++bad; break; }
            if (h_slots[1].n_jobs != 0 || h_slots[1].defer_n_jobs != 2) ++bad;
            for (int i = 0; i < total; ++i) {
                if (h_bx[1][i] != xn1[i]) { ++bad; break; }
                h_bcpu[i] = 99999.0f;
            }
            h_slots[1].has_cpu = 0;
            strata::poly::metal_bell::signal_host(stream, base + 4);
            for (int i = 0; i < total; ++i) h_bdef[1][i] = scale * 0.30f * float(i % 11);
            h_slots[1].has_def_cpu = 1;

            if (!strata::poly::metal_bell::wait_host(stream, base + 5, 5000)) { ++bad; break; }
            if (h_slots[2].n_jobs != 1 || h_slots[2].defer_n_jobs != 0) ++bad;
            for (int i = 0; i < total; ++i) {
                if (h_bx[0][i] != xn2[i]) { ++bad; break; }
                h_bcpu[i] = scale * 0.40f * float(i % 13);
            }
            h_slots[2].has_cpu = 1;
            strata::poly::metal_bell::signal_host(stream, base + 6);
            h_slots[2].has_def_cpu = 0;

            ck(g::stream_synchronize(stream));
            std::vector<float> ref(total);
            for (int i = 0; i < total; ++i) {
                ref[i] = fo_init[i]
                       + scale * 0.10f * float(i % 5)
                       + scale * 0.20f * float(i % 7)
                       + scale * 0.30f * float(i % 11)
                       + scale * 0.40f * float(i % 13);
            }
            bad += compare(d_fo.read(total), ref, "Metal doorbell deferred 3-slot graph", 1e-5f);
        }
        ck(g::graph_exec_destroy(ex));
    }

    // 6. Multi-chunk Metal Doorbell CBs (10 slots split into 3 chunks [0,4), [4,8), [8,10)) with cross-chunk
    //    --defer-rank ping-pong deferral + mid-pass bell_unwind_host recovery.
    {
        constexpr int kSlots = 10, n = 2, n_used = 8, n_embd = 64, total = n * n_embd;
        const std::pair<int, int> chunks[3] = {{0, 4}, {4, 8}, {8, 10}};
        std::vector<float> wts(n * n_used, 0.125f);
        auto fo_init = values(total, 1.0f);
        Buffer d_tab(tab.size() * sizeof(void*));
        d_tab.put(tab.data(), tab.size() * sizeof(void*));
        Buffer d_wts(wts), d_bell_ids(kMetalBellMaxJobs * 4), d_slots(kSlots * sizeof(MetalBellSlot));
        Buffer d_bx0(total * 4), d_bx1(total * 4), d_bcpu(total * 4), d_bdef0(total * 4), d_bdef1(total * 4);
        Buffer d_fo(fo_init);

        auto* h_slots = static_cast<MetalBellSlot*>(g::host_view(d_slots.ptr));
        auto* dev_slots = static_cast<MetalBellSlot*>(d_slots.ptr);
        float* h_bx[2] = {static_cast<float*>(g::host_view(d_bx0.ptr)), static_cast<float*>(g::host_view(d_bx1.ptr))};
        auto* h_bcpu = static_cast<float*>(g::host_view(d_bcpu.ptr));
        float* h_bdef[2] = {static_cast<float*>(g::host_view(d_bdef0.ptr)), static_cast<float*>(g::host_view(d_bdef1.ptr))};
        float* d_bx[2] = {d_bx0.as(), d_bx1.as()};
        float* d_bdef[2] = {d_bdef0.as(), d_bdef1.as()};

        std::deque<Buffer> d_ids, d_xns;
        std::vector<std::vector<float>> xns;
        xns.reserve(kSlots);
        for (int s = 0; s < kSlots; ++s) {
            std::vector<int32_t> ids(n * n_used, 0);
            for (int r = 0; r < n; ++r)
                for (int k = 0; k < n_used; ++k) ids[r * n_used + k] = (2 * k) % n_exp;
            ids[0 * n_used + 1] = (2 * s + 1) % n_exp;
            ids[1 * n_used + 5] = (2 * s + 3) % n_exp;
            d_ids.emplace_back(ids.size() * 4);
            d_ids.back().put(ids.data(), ids.size() * 4);
            xns.push_back(values(total, 0.1f * float(s + 1)));
            d_xns.emplace_back(xns.back());
        }

        g::GraphExec chunk_ex[3] = {};
        for (int c = 0; c < 3; ++c) {
            ck(g::begin_capture(stream));
            for (int s = chunks[c].first; s < chunks[c].second; ++s) {
                const int defer_from = (s + 1 < kSlots) ? 4 : n_used;
                metal_bell_ring(d_tab.as<const void*>(), d_ids[s].as<int32_t>(), d_wts.as(), d_xns[s].as(),
                                d_bell_ids.as<int32_t>(), dev_slots + s, d_bx[s & 1], s, n, n_used, n_embd,
                                0, 0.0f, 0, stream, defer_from);
                ck(strata::poly::metal_bell::record_signal(stream, uint64_t(2 * s + 1)));
                ck(strata::poly::metal_bell::record_wait(stream, uint64_t(2 * s + 2)));
                const MetalBellSlot* prev_slot = s > 0 ? dev_slots + (s - 1) : nullptr;
                const float* prev_def = s > 0 ? d_bdef[(s - 1) & 1] : nullptr;
                metal_bell_add(dev_slots + s, d_bcpu.as(), d_fo.as(), total, stream, prev_slot, prev_def);
            }
            g::Graph gr = nullptr;
            ck(g::end_capture(stream, &gr));
            ck(g::graph_instantiate(&chunk_ex[c], gr));
            ck(g::graph_destroy(gr));
        }

        auto run_chunked_pass = [&](float scale) {
            d_fo.put(fo_init.data(), total * 4);
            const uint64_t base = strata::poly::metal_bell::begin_pass(stream, kSlots);
            for (int c = 0; c < 3; ++c) {
                ck(g::graph_launch(chunk_ex[c], stream));
                ck(g::metal::submit(stream));
                for (int s = chunks[c].first; s < chunks[c].second; ++s) {
                    if (!strata::poly::metal_bell::wait_host(stream, base + uint64_t(2 * s + 1), 5000)) {
                        strata::poly::metal_bell::unwind_host(stream, base + uint64_t(2 * kSlots));
                        ++bad;
                        return;
                    }
                    const int want_imm = (s + 1 < kSlots) ? 1 : 2;
                    const int want_def = (s + 1 < kSlots) ? 1 : 0;
                    if (h_slots[s].il != s || h_slots[s].n_jobs != want_imm || h_slots[s].defer_n_jobs != want_def) ++bad;
                    for (int i = 0; i < total; ++i) {
                        if (h_bx[s & 1][i] != xns[s][i]) { ++bad; break; }
                        h_bcpu[i] = scale * 0.05f * float(s + 1) * float((i % 7) + 1);
                    }
                    h_slots[s].has_cpu = 1;
                    strata::poly::metal_bell::signal_host(stream, base + uint64_t(2 * s + 2));
                    if (want_def > 0) {
                        for (int i = 0; i < total; ++i)
                            h_bdef[s & 1][i] = scale * 0.03f * float(s + 1) * float((i % 5) + 1);
                        h_slots[s].has_def_cpu = 1;
                    } else {
                        h_slots[s].has_def_cpu = 0;
                    }
                    std::atomic_thread_fence(std::memory_order_release);
                }
            }
            ck(g::stream_synchronize(stream));
            std::vector<float> ref = fo_init;
            for (int s = 0; s < kSlots; ++s) {
                for (int i = 0; i < total; ++i) {
                    ref[i] += scale * 0.05f * float(s + 1) * float((i % 7) + 1);
                    if (s + 1 < kSlots) ref[i] += scale * 0.03f * float(s + 1) * float((i % 5) + 1);
                }
            }
            bad += compare(d_fo.read(total), ref, "Metal doorbell chunked 10-slot deferred pass", 1e-4f);
        };

        run_chunked_pass(1.0f);
        run_chunked_pass(2.0f);

        {
            const uint64_t abase = strata::poly::metal_bell::begin_pass(stream, kSlots);
            ck(g::graph_launch(chunk_ex[0], stream));
            ck(g::metal::submit(stream));
            if (!strata::poly::metal_bell::wait_host(stream, abase + 1, 5000)) ++bad;
            h_slots[0].has_cpu = 0;
            strata::poly::metal_bell::unwind_host(stream, abase + uint64_t(2 * kSlots));
            ck(g::stream_synchronize(stream));
            run_chunked_pass(3.0f);
        }

        for (int c = 0; c < 3; ++c) ck(g::graph_exec_destroy(chunk_ex[c]));
    }

    }

    ck(g::stream_destroy(stream));
    std::printf("Metal doorbell defer: %d errors\n", bad);
    return bad;
}

int metal_doorbell_tail_renorm() {
    int bad = 0;
    g::Stream stream = nullptr;
    ck(g::stream_create(&stream));

    auto run_renorm_case = [&](const char* label, int n, int n_used,
                               const std::vector<const void*>& tab,
                               const std::vector<int32_t>& ids,
                               const std::vector<float>& wts,
                               int tail_skip, float skip_weight, int route_top, int defer_from,
                               bool tail_renorm, const std::vector<float>* escale = nullptr) {
        const int rr = n * n_used;
        const int n_embd = 64;
        auto xn = values(n * n_embd, 0.23f);
        std::vector<float> sentinel_x(n * n_embd, -555.0f);
        Buffer d_tab(tab.size() * sizeof(void*));
        d_tab.put(tab.data(), tab.size() * sizeof(void*));
        Buffer d_ids(ids.size() * 4), d_wts(wts), d_xn(xn);
        d_ids.put(ids.data(), ids.size() * 4);
        Buffer d_bell_ids(kMetalBellMaxJobs * 4), d_slot(sizeof(MetalBellSlot)), d_bell_x(sentinel_x);
        Buffer d_esc(escale ? escale->size() * 4 : 4);
        if (escale) d_esc.put(escale->data(), escale->size() * 4);
        auto* h_slot = static_cast<MetalBellSlot*>(g::host_view(d_slot.ptr));
        std::memset(h_slot, 0x5A, sizeof(MetalBellSlot));

        metal_bell_ring(d_tab.as<const void*>(), d_ids.as<int32_t>(), d_wts.as(), d_xn.as(),
                        d_bell_ids.as<int32_t>(), static_cast<MetalBellSlot*>(d_slot.ptr), d_bell_x.as(),
                        /*il=*/9, n, n_used, n_embd, tail_skip, skip_weight, route_top, stream, defer_from,
                        tail_renorm, escale ? d_esc.as() : nullptr);
        ck(g::stream_synchronize(stream));

        // Build exact host reference matching Engine::moe()/moe_defer() + poly_metal_bell_ring.
        auto raw_prob = [&](int e, float wk) -> float {
            if (escale && e >= 0 && e < (int) escale->size()) {
                const float s = (*escale)[(size_t) e];
                return (s != 0.0f && std::isfinite(s)) ? (wk / s) : 0.0f;
            }
            return wk;
        };
        struct Job { int row, e, k; float w, raw, rel; };
        std::vector<int32_t> ref_bell(rr, -1);
        std::vector<float> ref_wts = wts;
        std::vector<float> w_orig(n, 0.0f), w_kept(n, 0.0f);
        std::vector<bool> pruned(n, false);
        std::vector<Job> misses;
        int ref_tail = 0;
        for (int row = 0; row < n; ++row) {
            float w_all = 0.0f;
            for (int k = 0; k < n_used; ++k) w_all += raw_prob(ids[row * n_used + k], wts[row * n_used + k]);
            w_orig[row] = w_all;
            for (int k = 0; k < n_used; ++k) {
                const int r = row * n_used + k;
                if (route_top > 0 && k >= route_top) {
                    ref_bell[r] = -1;
                    ++ref_tail;
                    pruned[row] = true;
                    continue;
                }
                const int e = ids[r];
                const float rk = raw_prob(e, wts[r]);
                if (e >= 0 && tab[e] != nullptr) {
                    ref_bell[r] = e;
                    w_kept[row] += rk;
                } else {
                    ref_bell[r] = -1;
                    if (e >= 0) misses.push_back({row, e, k, wts[r], rk, w_all > 0.0f ? rk / w_all : 1.0f});
                }
            }
        }
        std::vector<Job> kept;
        if (skip_weight > 0.0f) {
            for (size_t i = 0; i < misses.size(); ++i) {
                bool low = true;
                for (size_t j = 0; j < misses.size() && low; ++j)
                    low = (misses[j].e != misses[i].e) || (misses[j].rel < skip_weight);
                if (low) { ++ref_tail; pruned[misses[i].row] = true; }
                else kept.push_back(misses[i]);
            }
        } else if (tail_skip > 0) {
            for (size_t i = 0; i < misses.size(); ++i) {
                bool low = true;
                for (size_t j = 0; j < misses.size() && low; ++j)
                    low = (misses[j].e != misses[i].e) || (misses[j].k >= tail_skip);
                if (low) { ++ref_tail; pruned[misses[i].row] = true; }
                else kept.push_back(misses[i]);
            }
        } else {
            kept = misses;
        }
        if (tail_renorm) {
            for (const auto& jb : kept) w_kept[jb.row] += jb.raw;
            std::vector<float> scale(n, 1.0f);
            bool any_scale = false;
            for (int row = 0; row < n; ++row) {
                if (pruned[row] && std::isfinite(w_orig[row]) && std::isfinite(w_kept[row]) &&
                    w_orig[row] > 0.0f && w_kept[row] > 0.0f) {
                    const float denom = std::max(w_kept[row], 6.103515625e-5f * w_orig[row]);
                    const float ratio = w_orig[row] / denom;
                    if (std::isfinite(ratio) && ratio > 0.0f) {
                        scale[row] = ratio;
                        any_scale = true;
                    }
                }
            }
            if (any_scale) {
                for (int row = 0; row < n; ++row) {
                    if (scale[row] == 1.0f) continue;
                    for (int k = 0; k < n_used; ++k) {
                        const int r = row * n_used + k;
                        if (ref_bell[r] >= 0) ref_wts[r] *= scale[row];
                    }
                }
                for (auto& jb : kept) {
                    if (scale[jb.row] != 1.0f) jb.w *= scale[jb.row];
                }
            }
        }
        std::vector<Job> ref_imm, ref_def;
        if (defer_from >= 0 && defer_from < n_used) {
            for (size_t i = 0; i < kept.size(); ++i) {
                bool d = true;
                for (size_t j = 0; j < kept.size() && d; ++j)
                    if (kept[j].e == kept[i].e && kept[j].k < defer_from) d = false;
                if (d) ref_def.push_back(kept[i]);
                else ref_imm.push_back(kept[i]);
            }
        } else {
            ref_imm = kept;
        }

        int err = 0;
        if (h_slot->n_jobs != int(ref_imm.size()) || h_slot->defer_n_jobs != int(ref_def.size()) ||
            h_slot->tail_skipped != ref_tail) ++err;
        auto got_wts = d_wts.read(rr);
        if (!tail_renorm) {
            // Default off MUST leave d_wts bit-for-bit identical.
            if (std::memcmp(got_wts.data(), wts.data(), (size_t) rr * sizeof(float)) != 0) ++err;
        } else {
            for (int r = 0; r < rr; ++r) {
                if (std::isnan(ref_wts[r])) {
                    if (!std::isnan(got_wts[r])) ++err;
                } else if (std::fabs(got_wts[r] - ref_wts[r]) > 1e-5f * std::max(1.0f, std::fabs(ref_wts[r]))) {
                    ++err;
                }
            }
        }
        for (size_t i = 0; i < ref_imm.size(); ++i) {
            const float got = h_slot->job_w[i], want = ref_imm[i].w;
            if (std::isnan(want)) {
                if (!std::isnan(got)) ++err;
            } else if (std::fabs(got - want) > 1e-5f * std::max(1.0f, std::fabs(want))) {
                ++err;
            }
        }
        for (size_t i = 0; i < ref_def.size(); ++i) {
            const float got = h_slot->job_w[ref_imm.size() + i], want = ref_def[i].w;
            if (std::isnan(want)) {
                if (!std::isnan(got)) ++err;
            } else if (std::fabs(got - want) > 1e-5f * std::max(1.0f, std::fabs(want))) {
                ++err;
            }
        }
        auto got_x = d_bell_x.read(n * n_embd);
        const auto& exp_x = (ref_imm.empty() && ref_def.empty()) ? sentinel_x : xn;
        for (int i = 0; i < n * n_embd; ++i) {
            if (got_x[i] != exp_x[i]) { ++err; break; }
        }
        if (err) std::printf("FAIL renorm %s: %d mismatches\n", label, err);
        bad += err;
    };

    Buffer dummy_w(64);
    constexpr int n_exp = 32;
    std::vector<const void*> tab(n_exp, nullptr);
    for (int e = 0; e < n_exp; e += 2) tab[e] = dummy_w.ptr;

    // 1. skip_weight + defer_from with tail_renorm off (bit-identical) vs on (scales GPU hits + imm + def CPU jobs)
    {
        std::vector<int32_t> ids = {
            0, 2, 1, 3, 5, 4, 7, 6,
            0, 2, 4, 6, 1, 3, 5, 7,
        };
        std::vector<float> wts = {
            0.30f, 0.25f, 0.04f, 0.04f, 0.20f, 0.10f, 0.02f, 0.05f,
            0.29f, 0.20f, 0.10f, 0.08f, 0.03f, 0.25f, 0.02f, 0.03f,
        };
        run_renorm_case("skip_weight+defer off", 2, 8, tab, ids, wts, 0, 0.10f, 0, 4, false);
        run_renorm_case("skip_weight+defer on", 2, 8, tab, ids, wts, 0, 0.10f, 0, 4, true);
        run_renorm_case("tail_skip+defer on", 2, 8, tab, ids, wts, 6, 0.0f, 0, 4, true);
        run_renorm_case("route_top+defer on", 2, 8, tab, ids, wts, 0, 0.0f, 6, 4, true);
    }

    // 2. All misses skipped (n_jobs=0, defer_n_jobs=0): GPU hit weights MUST still be renormalized & bell_x untouched!
    {
        std::vector<int32_t> ids = {0, 2, 4, 6, 1, 3, 5, 7};
        std::vector<float> wts = {0.35f, 0.25f, 0.15f, 0.15f, 0.03f, 0.03f, 0.02f, 0.02f};
        run_renorm_case("all misses skipped, hits renormed", 1, 8, tab, ids, wts, 0, 0.05f, 0, 0, true);
    }

    // 3. Adversarial safety: all-experts-skipped (w_kept=0), zero weight sum, NaN, and subnormal w_kept
    {
        std::vector<const void*> all_miss(n_exp, nullptr);
        std::vector<int32_t> ids = {
            1, 3, 5, 7,   // row 0: all cold & rel=0.25 < 0.50 -> all skipped (w_kept == 0)
            1, 3, 5, 7,   // row 1: all zero weights (w_orig == 0)
            0, 1, 3, 5,   // row 2: NaN weight
            0, 1, 3, 5,   // row 3: tiny surviving weight (1e-38) vs 1.0 skipped -> bounded finite renorm
        };
        std::vector<const void*> tab_mix(n_exp, nullptr);
        tab_mix[0] = dummy_w.ptr;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> wts = {
            0.25f, 0.25f, 0.25f, 0.25f,
            0.0f,  0.0f,  0.0f,  0.0f,
            0.5f,  qnan,  0.2f,  0.3f,
            1e-38f, 0.4f, 0.3f,  0.3f,
        };
        run_renorm_case("adversarial all-skip/zero/NaN/subnormal", 4, 4, tab_mix, ids, wts, 1, 0.0f, 0, 4, true);
        // Also all-miss with skip_weight > 0.25 -> every expert skipped -> w_kept == 0, zero NaNs.
        std::vector<int32_t> ids_allskip = {1, 3, 5, 7};
        std::vector<float> wts_allskip = {0.25f, 0.25f, 0.25f, 0.25f};
        run_renorm_case("all-skipped skip_weight", 1, 4, all_miss, ids_allskip, wts_allskip, 0, 0.50f, 0, 4, true);
    }

    // 4. Gemma 4 non-uniform + negative escale parity: weak cold expert with huge escale=100 is still pruned,
    //    and surviving negative/tiny escale experts preserve sign & exact pre-scale renorm factor.
    {
        std::vector<float> escale(n_exp, 1.0f);
        escale[0] = 3.7f;    // hit, positive
        escale[2] = -2.5f;   // hit, negative
        escale[1] = 100.0f;  // weak cold miss with huge scale -> MUST be pruned!
        escale[3] = -0.05f;  // strong cold miss with tiny negative scale -> MUST be kept!
        std::vector<int32_t> ids = {0, 2, 3, 1};
        // Pre-scale probs: [0.45, 0.30, 0.20, 0.05] -> post-scale wts = prob * escale
        std::vector<float> wts = {0.45f * escale[0], 0.30f * escale[2], 0.20f * escale[3], 0.05f * escale[1]};
        run_renorm_case("gemma4 escale skip_weight+renorm", 1, 4, tab, ids, wts, 0, 0.10f, 0, 2, true, &escale);
    }

    ck(g::stream_destroy(stream));
    std::printf("Metal doorbell tail_renorm: %d errors\n", bad);
    return bad;
}

int metal_doorbell_q4_defer() {
    int bad = 0;
    g::Stream stream = nullptr;
    ck(g::stream_create(&stream));

    auto check_abs = [&](const std::vector<float>& got, const std::vector<float>& ref, const char* label) {
        int err = 0;
        float max_abs = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            const float d = std::abs(got[i] - ref[i]);
            if (d > max_abs) max_abs = d;
            if (!std::isfinite(got[i]) || d >= 1e-6f) ++err;
        }
        std::printf("%s: %d mismatches, max abs error %g\n", label, err, max_abs);
        bad += err;
    };

    constexpr int hc = 4, n_embd = 512;
    for (int rows : {1, 4}) {
        const size_t fo_n = (size_t) rows * (size_t) n_embd;
        const size_t r_n = (size_t) rows * (size_t) hc * (size_t) n_embd;
        const size_t inj_n = (size_t) rows * (size_t) hc;

        auto fo_init = values(fo_n, 1.0f);
        auto cur_cpu = values(fo_n, 0.25f);
        auto def_cpu = values(fo_n, -0.40f);
        auto r_init = values(r_n, 0.75f);
        auto prev_inj = values(inj_n, 1.3f);
        std::vector<float> poison_cur(fo_n, 99999.0f);
        std::vector<float> poison_def(fo_n, -88888.0f);

        Buffer d_slots(2 * sizeof(MetalBellSlot));
        auto* h_slots = static_cast<MetalBellSlot*>(g::host_view(d_slots.ptr));
        auto* dev_slots = static_cast<MetalBellSlot*>(d_slots.ptr);
        Buffer d_cur(fo_n * 4), d_def(fo_n * 4), d_fo(fo_n * 4), d_r(r_n * 4), d_inj(inj_n * 4);
        d_inj.put(prev_inj.data(), inj_n * 4);

        for (int has_cpu = 0; has_cpu <= 1; ++has_cpu) {
            for (int has_def = 0; has_def <= 1; ++has_def) {
                std::memset(h_slots, 0, 2 * sizeof(MetalBellSlot));
                h_slots[1].has_cpu = has_cpu;
                h_slots[0].has_def_cpu = has_def;
                d_fo.put(fo_init.data(), fo_n * 4);
                d_r.put(r_init.data(), r_n * 4);
                d_cur.put(has_cpu ? cur_cpu.data() : poison_cur.data(), fo_n * 4);
                d_def.put(has_def ? def_cpu.data() : poison_def.data(), fo_n * 4);

                metal_bell_add_q4_defer(dev_slots + 1, d_cur.as(), d_fo.as(),
                                        dev_slots + 0, d_def.as(), d_r.as(), d_inj.as(),
                                        n_embd, hc, rows, stream);
                ck(g::stream_synchronize(stream));

                std::vector<float> ref_fo = fo_init;
                if (has_cpu) {
                    for (size_t i = 0; i < fo_n; ++i) ref_fo[i] += cur_cpu[i];
                }
                std::vector<float> ref_r = r_init;
                if (has_def) {
                    for (int row = 0; row < rows; ++row) {
                        for (int c = 0; c < hc; ++c) {
                            const float gw = 2.0f * (1.0f / (1.0f + std::exp(-(prev_inj[(size_t) row * hc + c] / float(hc)))));
                            const size_t bo_off = (size_t) row * n_embd;
                            const size_t r_off = ((size_t) row * hc + c) * n_embd;
                            for (int i = 0; i < n_embd; ++i) {
                                ref_r[r_off + i] = std::fma(def_cpu[bo_off + i], gw, ref_r[r_off + i]);
                            }
                        }
                    }
                }
                char lbl_fo[96], lbl_r[96];
                std::snprintf(lbl_fo, sizeof(lbl_fo), "Metal bell_add_q4_defer fo rows=%d (%d,%d)", rows, has_cpu, has_def);
                std::snprintf(lbl_r, sizeof(lbl_r), "Metal bell_add_q4_defer r  rows=%d (%d,%d)", rows, has_cpu, has_def);
                check_abs(d_fo.read(fo_n), ref_fo, lbl_fo);
                check_abs(d_r.read(r_n), ref_r, lbl_r);
            }

            // prev_slot == nullptr fallback: must add cur_cpu to fo (if has_cpu) and leave r untouched.
            std::memset(h_slots, 0, 2 * sizeof(MetalBellSlot));
            h_slots[1].has_cpu = has_cpu;
            h_slots[0].has_def_cpu = 1;
            d_fo.put(fo_init.data(), fo_n * 4);
            d_r.put(r_init.data(), r_n * 4);
            d_cur.put(has_cpu ? cur_cpu.data() : poison_cur.data(), fo_n * 4);
            d_def.put(poison_def.data(), fo_n * 4);

            metal_bell_add_q4_defer(dev_slots + 1, d_cur.as(), d_fo.as(),
                                    nullptr, d_def.as(), d_r.as(), d_inj.as(),
                                    n_embd, hc, rows, stream);
            ck(g::stream_synchronize(stream));

            std::vector<float> ref_fo = fo_init;
            if (has_cpu) {
                for (size_t i = 0; i < fo_n; ++i) ref_fo[i] += cur_cpu[i];
            }
            char lbl_fo[96], lbl_r[96];
            std::snprintf(lbl_fo, sizeof(lbl_fo), "Metal bell_add_q4_defer fo rows=%d (prev=null,%d)", rows, has_cpu);
            std::snprintf(lbl_r, sizeof(lbl_r), "Metal bell_add_q4_defer r  rows=%d (prev=null,%d)", rows, has_cpu);
            check_abs(d_fo.read(fo_n), ref_fo, lbl_fo);
            check_abs(d_r.read(r_n), r_init, lbl_r);
        }
    }

    ck(g::stream_destroy(stream));
    std::printf("Metal doorbell q4_defer: %d errors\n", bad);
    return bad;
}

int main(){try{return hyper()+recurrence(32,3)+recurrence(128,33)+recurrence(256,2)+indexer(128,3)+indexer(256,64)+latent_attention()+metal_doorbell()+metal_doorbell_defer()+metal_doorbell_tail_renorm()+metal_doorbell_q4_defer()?1:0;}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 2;}}
