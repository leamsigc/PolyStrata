// Synthetic two-layer topologies for engine smoke checks, not language-model
// weights or quality evidence. No network or external model assets are used.
#include "ggml.h"
#include "gguf.h"
#include <cmath>
#include <string>
#include <vector>
int main(int argc,char** argv){
    if(argc<2 || argc>3)return 2;
    const std::string requested=argc==3?argv[2]:"lfm2moe";
    const bool fp16_only=requested=="qwen35moe-fp16";
    const bool qwen4tree=requested=="qwen4exp-tree"||requested=="qwen4exp-tree256";
    const bool qwen4tree256=requested=="qwen4exp-tree256";
    const bool qwen4_merged=requested=="qwen4exp-merged";
    auto* ctx=ggml_init({size_t(qwen4tree?64:32)*1024*1024,nullptr,false});auto* file=gguf_init_empty();
    const std::string arch=fp16_only?"qwen35moe":((qwen4tree||qwen4_merged)?"qwen4exp":requested);
    const int head_dim=fp16_only?48:64;
    const bool lfm=arch=="lfm2moe",qwen=arch=="qwen35moe",qwen4=arch=="qwen4exp",gemma=arch=="gemma4",glm=arch=="glm5-next",deep=arch=="deepseek4",
               ink=arch=="inkling2_loop";
    if(!lfm && !qwen && !qwen4 && !gemma && !glm && !deep && !ink)return 2;
    gguf_set_val_str(file,"general.architecture",arch.c_str());
    auto integer=[&](const char* key,int v){gguf_set_val_u32(file,(arch+"."+key).c_str(),v);};
    auto real=[&](const char* key,float v){gguf_set_val_f32(file,(arch+"."+key).c_str(),v);};
    auto tensor=[&](std::string name,std::vector<int64_t> shape,bool quant=false,bool norm=false){
        auto* t=ggml_new_tensor(ctx,quant?GGML_TYPE_Q8_0:GGML_TYPE_F32,shape.size(),shape.data());ggml_set_name(t,name.c_str());
        std::vector<float> values(ggml_nelements(t));
        for(size_t i=0;i<values.size();++i)values[i]=norm?1.f:.03f*std::sin(float(i)*.079f+float(name.size()));
        if(quant)ggml_quantize_chunk(GGML_TYPE_Q8_0,values.data(),t->data,0,values.size()/shape[0],shape[0],nullptr);
        else std::copy(values.begin(),values.end(),static_cast<float*>(t->data));
        gguf_add_tensor(file,t);
    };
    if(qwen4tree){
        // Synthetic 3-layer Qwen4 topology (n_embd=512) matching DFlash2 geometry for full-graph + batch DFlash2 E2E tests.
        // Uses deterministic non-periodic weights (realistic logit margins) so greedy argmax does not flip on 1e-6 Q8_1 ties.
        auto tree_tensor=[&](std::string name,std::vector<int64_t> shape,bool quant=false,bool norm=false,float amp=0.05f){
            auto* t=ggml_new_tensor(ctx,quant?GGML_TYPE_Q8_0:GGML_TYPE_F32,shape.size(),shape.data());ggml_set_name(t,name.c_str());
            std::vector<float> values(ggml_nelements(t));
            uint64_t h=0x9e3779b97f4a7c15ULL;
            for(unsigned char ch:name) h=(h^ch)*0xbf58476d1ce4e5b9ULL;
            for(size_t i=0;i<values.size();++i){
                if(norm){values[i]=1.f;continue;}
                uint64_t z=(h+=0x9e3779b97f4a7c15ULL);
                z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
                z=(z^(z>>27))*0x94d049bb133111ebULL;
                z^=(z>>31);
                const float u=float(z>>40)*(1.0f/16777216.0f)*2.0f-1.0f;
                values[i]=amp*u;
            }
            if(quant)ggml_quantize_chunk(GGML_TYPE_Q8_0,values.data(),t->data,0,values.size()/shape[0],shape[0],nullptr);
            else std::copy(values.begin(),values.end(),static_cast<float*>(t->data));
            gguf_add_tensor(file,t);
        };
        constexpr int kEmbd=512,kHc=4,kHcDim=kEmbd*kHc,kHcLr=256,kVocab=256,kExp=4,kUsed=2,kFf=512;
        integer("block_count",3);integer("embedding_length",kEmbd);integer("vocab_size",kVocab);
        integer("expert_count",kExp);integer("expert_used_count",kUsed);
        integer("expert_feed_forward_length",kFf);integer("expert_shared_feed_forward_length",kFf);
        integer("expert_gating_func",2);real("attention.layer_norm_rms_epsilon",1e-5f);real("rope.freq_base",10000);
        integer("hyper_connection.count",kHc);integer("hyper_connection.low_rank",kHcLr);
        const int t_hd=qwen4tree256?256:64;
        integer("attention.head_count",4);integer("attention.head_count_kv",1);
        integer("attention.key_length",t_hd);integer("attention.value_length",t_hd);integer("rope.dimension_count",64);
        integer("ssm.state_size",128);integer("ssm.group_count",2);integer("ssm.time_step_rank",4);
        integer("ssm.inner_size",512);integer("ssm.conv_kernel",4);
        uint32_t rec[]={1,0,0},ratios[]={0,4,4},ple_layers[]={1},mult[]={131,257,521},offs[]={0,16,32,48},vocs[]={16,16,16,16};
        gguf_set_arr_data(file,"qwen4exp.attention.recurrent_layers",GGUF_TYPE_UINT32,rec,3);
        gguf_set_arr_data(file,"qwen4exp.attention.compress_ratios",GGUF_TYPE_UINT32,ratios,3);
        integer("attention.indexer.head_count",4);integer("attention.indexer.key_length",128);integer("attention.indexer.top_k",16);
        gguf_set_arr_data(file,"qwen4exp.ple.layers",GGUF_TYPE_UINT32,ple_layers,1);
        integer("ple.ngram_size",3);integer("ple.heads_per_ngram",2);integer("ple.conv_kernel",4);
        integer("embedding_length_per_layer_input",128);integer("ple.eos_token_id",0);
        gguf_set_arr_data(file,"qwen4exp.ple.layer_multipliers",GGUF_TYPE_UINT32,mult,3);
        gguf_set_arr_data(file,"qwen4exp.ple.head_offsets",GGUF_TYPE_UINT32,offs,4);
        gguf_set_arr_data(file,"qwen4exp.ple.head_vocab_sizes",GGUF_TYPE_UINT32,vocs,4);
        tree_tensor("token_embd.weight",{kEmbd,kVocab},true,false,0.20f);
        tree_tensor("output_hc_norm.weight",{kHcDim},false,true);
        tree_tensor("output_hc_down.weight",{kHcDim,kHcLr},true);
        tree_tensor("output_hc_up.weight",{kHcLr,kHcDim},true);
        tree_tensor("per_layer_token_embd.weight",{128,64},true,false,0.10f);
        tree_tensor("output.weight",{kEmbd,kVocab},true,false,0.35f);
        for(int layer=0;layer<3;++layer){
            std::string p="blk."+std::to_string(layer)+".";
            for(auto part:{"attn","ffn"}){
                std::string h=p+"hc_"+part+"_";
                tree_tensor(h+"norm.weight",{kHcDim},false,true);
                tree_tensor(h+"down.weight",{kHcDim,kHcLr},true);
                tree_tensor(h+"inject.weight",{kHcDim,kHc},true);
                tree_tensor(h+"up.weight",{kHcLr,kHcDim},true);
            }
            if(layer==1){
                tree_tensor(p+"ple_key.weight",{kEmbd,kHcDim},true);tree_tensor(p+"ple_value.weight",{kEmbd,kEmbd},true);
                for(auto nm:{"ple_norm_key.weight","ple_norm_query.weight","ple_norm_conv.weight"})tree_tensor(p+nm,{kHcDim},false,true);
                tree_tensor(p+"ple_conv1d.weight",{4,kHcDim});
            }
            if(layer==0){
                tree_tensor(p+"attn_qkv_gate.weight",{kEmbd,1536},true);
                tree_tensor(p+"ssm_beta_alpha.weight",{kEmbd,8},true);
                tree_tensor(p+"ssm_conv1d.weight",{4,1024});tree_tensor(p+"ssm_dt.bias",{4});tree_tensor(p+"ssm_a",{4});
                tree_tensor(p+"ssm_norm.weight",{128},false,true);tree_tensor(p+"ssm_out.weight",{kEmbd,kEmbd},true);
            }else{
                tree_tensor(p+"indexer.q_proj.weight",{kEmbd,512},true);tree_tensor(p+"indexer.k_proj.weight",{kEmbd,128},true);
                tree_tensor(p+"indexer.q_norm.weight",{128},false,true);tree_tensor(p+"indexer.k_norm.weight",{128},false,true);
                const float attn_sc=qwen4tree256?0.015f:0.03f;
                tree_tensor(p+"attn_q.weight",{kEmbd,8*t_hd},true,false,attn_sc);tree_tensor(p+"attn_k.weight",{kEmbd,t_hd},true,false,attn_sc);tree_tensor(p+"attn_v.weight",{kEmbd,t_hd},true,false,attn_sc);
                tree_tensor(p+"attn_output.weight",{4*t_hd,kEmbd},true,false,attn_sc);tree_tensor(p+"attn_q_norm.weight",{t_hd},false,true);tree_tensor(p+"attn_k_norm.weight",{t_hd},false,true);
            }
            tree_tensor(p+"ffn_gate_shexp.weight",{kEmbd,kFf},true);tree_tensor(p+"ffn_up_shexp.weight",{kEmbd,kFf},true);
            tree_tensor(p+"ffn_down_shexp.weight",{kFf,kEmbd},true);tree_tensor(p+"ffn_gate_inp_shexp.weight",{kEmbd});
            tree_tensor(p+"ffn_gate_inp.weight",{kEmbd,kExp});
            tree_tensor(p+"ffn_gate_up_exps.weight",{kEmbd,2*kFf,kExp},true);
            tree_tensor(p+"ffn_down_exps.weight",{kFf,kEmbd,kExp},true);
        }
        bool ok=gguf_write_to_file(file,argv[1],false);gguf_free(file);ggml_free(ctx);return ok?0:1;
    }
    if(ink){
        constexpr int kLayers=4,kEmbd=256,kVocab=64,kFfExp=256,kExp=4,kUsed=2,kHead=2,kKv=1,kDim=128,kRel=16,kTaps=4,kWin=16,kRank=32;
        const uint32_t swa[kLayers]={1u,1u,0u,1u};
        integer("block_count",kLayers);integer("embedding_length",kEmbd);integer("vocab_size",kVocab);
        real("attention.layer_norm_rms_epsilon",1e-6f);
        integer("expert_count",kExp);integer("expert_used_count",kUsed);integer("expert_feed_forward_length",kFfExp);
        integer("attention.head_count",kHead);integer("attention.head_count_kv",kKv);
        integer("attention.key_length",kDim);integer("attention.value_length",kDim);
        integer("attention.relative_length",kRel);real("attention.qk_clip",1.0f);real("attention.relative_clip",1.0f);
        integer("attention.log_scale_floor",1);real("attention.log_scale_alpha",0.0f);
        integer("attention.sliding_window",kWin);integer("shortconv.l_cache",kTaps);
        integer("attn_res.block_size",1);real("activation.situ_beta",1.0f);real("activation.situ_linear_beta",0.0f);
        integer("loop.start",1);integer("loop.end",3);integer("loop.count",2);integer("loop.gate_rank",kRank);
        gguf_set_arr_data(file,"inkling2_loop.attention.sliding_window_pattern",GGUF_TYPE_UINT32,swa,kLayers);
        tensor("token_embd.weight",{kEmbd,kVocab},true);
        tensor("token_embd_norm.weight",{kEmbd},false,true);
        tensor("output_res_query.weight",{kEmbd});
        tensor("output_norm.weight",{kEmbd},false,true);
        const char* ctrl_names[4]={"q","k","v","ffn"};
        for(int il=0;il<kLayers;++il){
            const std::string p="blk."+std::to_string(il)+".";
            const int hq=kHead*kDim,kv=kKv*kDim;
            tensor(p+"attn_q.weight",{kEmbd,hq},true);
            tensor(p+"attn_k.weight",{kEmbd,kv},true);
            tensor(p+"attn_v.weight",{kEmbd,kv},true);
            tensor(p+"attn_output.weight",{hq,kEmbd},true);
            tensor(p+"attn_gate.weight",{kEmbd,hq},true);
            tensor(p+"attn_rel.weight",{kEmbd,kRel*kHead},true);
            tensor(p+"attn_sink_proj.weight",{kEmbd,kHead},true);
            tensor(p+"attn_q_clip.weight",{kDim,kHead},false,true);
            tensor(p+"attn_rel_clip.weight",{kRel,kHead},false,true);
            tensor(p+"attn_rel_bias.weight",{kRel,kWin});
            tensor(p+"attn_k_conv.weight",{kTaps,kv});
            tensor(p+"attn_v_conv.weight",{kTaps,kv});
            tensor(p+"attn_post_conv.weight",{kTaps,kEmbd});
            tensor(p+"ffn_post_conv.weight",{kTaps,kEmbd});
            if(swa[il]){
                tensor(p+"attn_norm.weight",{kEmbd},false,true);
            }else{
                tensor(p+"attn_q_inp_norm.weight",{kEmbd},false,true);
                tensor(p+"attn_k_inp_norm.weight",{kEmbd},false,true);
                tensor(p+"attn_v_inp_norm.weight",{kEmbd},false,true);
                tensor(p+"attn_k_conv_proj.weight",{kEmbd,kTaps*kKv},true);
                tensor(p+"attn_v_conv_proj.weight",{kEmbd,kTaps*kKv},true);
            }
            if(il>0)tensor(p+"attn_res_query.weight",{kEmbd,swa[il]?1:3});
            tensor(p+"ffn_res_query.weight",{kEmbd});
            tensor(p+"ffn_norm.weight",{kEmbd},false,true);
            if(il>=1 && il<3){
                tensor(p+"loop_msg_query.weight",{kEmbd,4});
                for(const char* cn:ctrl_names){
                    const std::string pre=p+"loop_"+cn+"_ctrl_";
                    tensor(pre+"down.weight",{2*kEmbd,kRank});
                    tensor(pre+"gain.weight",{kRank,kEmbd});
                    tensor(pre+"forget.weight",{kRank,kEmbd});
                }
            }
            tensor(p+"ffn_gate_inp.weight",{kEmbd,kExp});
            tensor(p+"ffn_gate_up_exps.weight",{kEmbd,2*kFfExp,kExp},true);
            tensor(p+"ffn_down_exps.weight",{kFfExp,kEmbd,kExp},true);
        }
        bool ok=gguf_write_to_file(file,argv[1],false);gguf_free(file);ggml_free(ctx);return ok?0:1;
    }
    integer("block_count",(qwen||qwen4||deep||glm)?3:2);if(qwen||qwen4||glm)integer("nextn_predict_layers",1);integer("embedding_length",256);integer("vocab_size",256);integer("expert_count",4);
    integer("expert_used_count",2);integer("expert_feed_forward_length",256);integer("attention.head_count",4);
    integer("shortconv.l_cache",3);integer("expert_gating_func",2);real("attention.layer_norm_rms_epsilon",1e-5f);real("rope.freq_base",10000);
    if(qwen4){
        integer("expert_shared_feed_forward_length",256);integer("hyper_connection.count",4);integer("hyper_connection.low_rank",256);
        integer("attention.head_count_kv",1);integer("attention.key_length",64);integer("attention.value_length",64);integer("rope.dimension_count",64);
        integer("ssm.state_size",128);integer("ssm.group_count",1);integer("ssm.time_step_rank",2);integer("ssm.inner_size",256);integer("ssm.conv_kernel",4);
        uint32_t rec[]={1,0,0},ratios[]={0,4,0},ple_layers[]={1},mult[]={131,257,521},offs[]={0,16,32,48},vocs[]={16,16,16,16};
        gguf_set_arr_data(file,"qwen4exp.attention.recurrent_layers",GGUF_TYPE_UINT32,rec,3);
        gguf_set_arr_data(file,"qwen4exp.attention.compress_ratios",GGUF_TYPE_UINT32,ratios,3);
        integer("attention.indexer.head_count",2);integer("attention.indexer.key_length",128);integer("attention.indexer.top_k",8);
        gguf_set_arr_data(file,"qwen4exp.ple.layers",GGUF_TYPE_UINT32,ple_layers,1);
        integer("ple.ngram_size",3);integer("ple.heads_per_ngram",2);integer("ple.conv_kernel",4);
        integer("embedding_length_per_layer_input",64);integer("ple.eos_token_id",0);
        gguf_set_arr_data(file,"qwen4exp.ple.layer_multipliers",GGUF_TYPE_UINT32,mult,3);
        gguf_set_arr_data(file,"qwen4exp.ple.head_offsets",GGUF_TYPE_UINT32,offs,4);
        gguf_set_arr_data(file,"qwen4exp.ple.head_vocab_sizes",GGUF_TYPE_UINT32,vocs,4);
    }
    if(lfm){uint32_t kv[]={0,1};gguf_set_arr_data(file,"lfm2moe.attention.head_count_kv",GGUF_TYPE_UINT32,kv,2);}
    else if(qwen||gemma) {
        integer("attention.head_count_kv",1);integer("attention.key_length",head_dim);integer("attention.value_length",head_dim);
        if(qwen){integer("ssm.state_size",64);integer("ssm.group_count",1);integer("ssm.time_step_rank",2);integer("ssm.inner_size",128);integer("ssm.conv_kernel",4);
            uint32_t section=head_dim/4,sections[]={section,section,section};gguf_set_arr_data(file,"qwen35moe.rope.dimension_sections",GGUF_TYPE_UINT32,sections,3);}
        else {integer("attention.sliding_window",7);integer("attention.key_length_swa",64);integer("attention.value_length_swa",64);
            uint32_t pattern[]={1,0};gguf_set_arr_data(file,"gemma4.attention.sliding_window_pattern",GGUF_TYPE_UINT32,pattern,2);real("final_logit_softcapping",30);}
    }
    if(glm||deep){
        integer("feed_forward_length",256);integer("expert_shared_count",1);real("expert_weights_scale",1);integer("expert_weights_norm",1);
        integer("hyper_connection.count",4);integer("hyper_connection.sinkhorn_iterations",8);real("hyper_connection.epsilon",1e-6f);
        integer("attention.q_lora_rank",256);integer("attention.indexer.head_count",2);integer("attention.indexer.key_length",128);integer("attention.indexer.top_k",8);
        if(glm){integer("kda.head_dim",64);real("kda.gate_lower_bound",-5);integer("ssm.conv_kernel",4);integer("attention.kv_lora_rank",256);
            integer("attention.key_length_mla",64);integer("attention.value_length_mla",64);integer("attention.indexer.kpool",4);}
        else{integer("attention.key_length",128);integer("attention.value_length",128);integer("attention.head_count_kv",1);integer("rope.dimension_count",64);
            integer("attention.sliding_window",7);integer("attention.output_group_count",2);integer("attention.output_lora_rank",128);integer("hash_layer_count",0);
            integer("expert_gating_func",4);real("attention.compress_rope_freq_base",10000);
            uint32_t ratios[]={0,4,128};gguf_set_arr_data(file,"deepseek4.attention.compress_ratios",GGUF_TYPE_UINT32,ratios,3);}
    }
    tensor("token_embd.weight",{256,256},true);
    if(qwen4){
        tensor("output_hc_norm.weight",{1024},false,true);tensor("output_hc_down.weight",{1024,256},true);tensor("output_hc_up.weight",{256,1024},true);
        tensor("per_layer_token_embd.weight",{64,64},true);
    }else{
        tensor(lfm?"token_embd_norm.weight":"output_norm.weight",{256},false,true);
    }
    if(gemma)tensor("rope_freqs.weight",{32},false,true);tensor("output.weight",{256,256},true);
    for(int layer=0;layer<((qwen||qwen4||deep||glm)?3:2);++layer){std::string p="blk."+std::to_string(layer)+".";
        if(!qwen4){tensor(p+"attn_norm.weight",{256},false,true);tensor(p+(qwen?"post_attention_norm.weight":"ffn_norm.weight"),{256},false,true);}
        if(qwen4){
            for(auto part:{"attn","ffn"}){std::string h=p+"hc_"+part+"_";tensor(h+"norm.weight",{1024},false,true);tensor(h+"down.weight",{1024,256},true);tensor(h+"inject.weight",{1024,4},true);tensor(h+"up.weight",{256,1024},true);}
            if(layer==1){
                tensor(p+"ple_key.weight",{256,1024},true);tensor(p+"ple_value.weight",{256,256},true);
                for(auto nm:{"ple_norm_key.weight","ple_norm_query.weight","ple_norm_conv.weight"})tensor(p+nm,{1024},false,true);
                tensor(p+"ple_conv1d.weight",{4,1024});
                tensor(p+"indexer.q_proj.weight",{256,256},true);tensor(p+"indexer.k_proj.weight",{256,128},true);
                tensor(p+"indexer.q_norm.weight",{128},false,true);tensor(p+"indexer.k_norm.weight",{128},false,true);
            }
            if(layer==0){
                if(qwen4_merged){
                    tensor(p+"attn_qkv_gate.weight",{256,768},true);
                    tensor(p+"ssm_beta_alpha.weight",{256,4},true);
                }else{
                    tensor(p+"attn_qkv.weight",{256,512},true);tensor(p+"attn_gate.weight",{256,256},true);
                    tensor(p+"ssm_alpha.weight",{256,2},true);tensor(p+"ssm_beta.weight",{256,2},true);
                }
                tensor(p+"ssm_conv1d.weight",{4,512});tensor(p+"ssm_dt.bias",{2});tensor(p+"ssm_a",{2});
                tensor(p+"ssm_norm.weight",{128},false,true);tensor(p+"ssm_out.weight",{256,256},true);
            }else{
                tensor(p+"attn_q.weight",{256,512},true);tensor(p+"attn_k.weight",{256,64},true);tensor(p+"attn_v.weight",{256,64},true);
                tensor(p+"attn_output.weight",{256,256},true);tensor(p+"attn_q_norm.weight",{64},false,true);tensor(p+"attn_k_norm.weight",{64},false,true);
            }
        }
        else if(glm||deep){
            for(auto part:{"attn","ffn"}){std::string h=p+"hc_"+part+"_";tensor(h+"fn.weight",{1024,24});tensor(h+"scale.weight",{3});tensor(h+"base.weight",{24});}
            if(glm && layer==0){
                for(auto name:{"attn_q.weight","attn_k.weight","attn_v.weight","attn_output.weight","ssm_f_a.weight","ssm_f_b.weight","ssm_g_a.weight","ssm_g_b.weight"})tensor(p+name,{256,256},true);
                for(auto name:{"ssm_conv1d_q.weight","ssm_conv1d_k.weight","ssm_conv1d_v.weight"})tensor(p+name,{4,256});
                tensor(p+"ssm_dt.bias",{256});tensor(p+"ssm_beta.weight",{256,4});tensor(p+"ssm_a",{4});tensor(p+"ssm_norm.weight",{64},false,true);
            }else{
                tensor(p+"attn_q_a.weight",{256,256},true);tensor(p+"attn_q_a_norm.weight",{256},false,true);
                tensor(p+"attn_q_b.weight",{256,deep?512:256},true);tensor(p+"attn_kv_a_norm.weight",{deep?128:256},false,true);
                if(glm){tensor(p+"attn_kv_a_mqa.weight",{256,256},true);tensor(p+"attn_k_b.weight",{64,1024});tensor(p+"attn_v_b.weight",{256,256});tensor(p+"attn_output.weight",{256,256},true);
                    tensor(p+"indexer.attn_k.weight",{256,128},true);tensor(p+"indexer.k_norm.weight",{128},false,true);tensor(p+"indexer.k_norm.bias",{128});
                    tensor(p+"indexer_compressor_gate.weight",{256,128},true);tensor(p+"indexer_compressor_ape.weight",{128,4});
                }else{
                    tensor(p+"attn_kv.weight",{256,128},true);tensor(p+"attn_output_a.weight",{256,256},true);tensor(p+"attn_output_b.weight",{256,256},true);tensor(p+"attn_sinks.weight",{4});
                    if(layer){int ratio=layer==1?4:128,width=layer==1?256:128;
                        for(auto part:{"attn","indexer"}){if(layer==2 && std::string(part)=="indexer")continue;std::string c=p+part+"_compressor_";
                            tensor(c+"kv.weight",{256,width},true);tensor(c+"gate.weight",{256,width},true);tensor(c+"ape.weight",{width,ratio});tensor(c+"norm.weight",{128},false,true);}
                    }
                }
                if(glm||layer==1){tensor(p+"indexer.attn_q_b.weight",{256,256},true);tensor(p+"indexer.proj.weight",{256,2});}
            }
        }
        else if(layer==0 && lfm){tensor(p+"shortconv.in_proj.weight",{256,768},true);tensor(p+"shortconv.conv.weight",{3,256});tensor(p+"shortconv.out_proj.weight",{256,256},true);}
        else if(layer==0 && qwen){tensor(p+"attn_qkv.weight",{256,256},true);tensor(p+"attn_gate.weight",{256,128},true);
            tensor(p+"ssm_conv1d.weight",{4,256});tensor(p+"ssm_dt.bias",{2});tensor(p+"ssm_a",{2});tensor(p+"ssm_alpha.weight",{256,2});tensor(p+"ssm_beta.weight",{256,2});tensor(p+"ssm_norm.weight",{64},false,true);tensor(p+"ssm_out.weight",{128,256},true);}
        else{tensor(p+"attn_q.weight",{256,qwen?8*head_dim:256},true);tensor(p+"attn_k.weight",{256,head_dim},true);tensor(p+"attn_v.weight",{256,head_dim},true);tensor(p+"attn_output.weight",{4*head_dim,256},true);tensor(p+"attn_q_norm.weight",{head_dim},false,true);tensor(p+"attn_k_norm.weight",{head_dim},false,true);}
        if(qwen||qwen4||glm||deep){tensor(p+"ffn_gate_shexp.weight",{256,256},true);tensor(p+"ffn_up_shexp.weight",{256,256},true);tensor(p+"ffn_down_shexp.weight",{256,256},true);tensor(p+"ffn_gate_inp_shexp.weight",{256});}
        if(gemma){for(const char* name:{"post_attention_norm.weight","post_ffw_norm.weight","ffn_gate_inp.scale","post_ffw_norm_1.weight","pre_ffw_norm_2.weight","post_ffw_norm_2.weight"})tensor(p+name,{256},false,true);
            tensor(p+"ffn_gate.weight",{256,256},true);tensor(p+"ffn_up.weight",{256,256},true);tensor(p+"ffn_down.weight",{256,256},true);tensor(p+"ffn_down_exps.scale",{4},false,true);}
        tensor(p+"ffn_gate_inp.weight",{256,4});tensor(p+"ffn_gate_up_exps.weight",{256,512,4},true);tensor(p+"ffn_down_exps.weight",{256,256,4},true);if(!qwen4)tensor(p+"exp_probs_b.bias",{4});
    }
    if(qwen||glm){tensor("blk.2.nextn.eh_proj.weight",{512,256},true);tensor("blk.2.nextn.enorm.weight",{256},false,true);tensor("blk.2.nextn.hnorm.weight",{256},false,true);}
    if(qwen4){
        tensor("blk.2.nextn.eh_proj.weight",{512,256},true);tensor("blk.2.nextn.enorm.weight",{256},false,true);tensor("blk.2.nextn.hnorm.weight",{1024},false,true);
        tensor("blk.2.nextn.hc_head_norm.weight",{1024},false,true);tensor("blk.2.nextn.hc_head_down.weight",{1024,256},true);tensor("blk.2.nextn.hc_head_up.weight",{256,1024},true);
    }
    if(deep){tensor("output_hc_fn.weight",{1024,4});tensor("output_hc_scale.weight",{1});tensor("output_hc_base.weight",{4});}
    bool ok=gguf_write_to_file(file,argv[1],false);gguf_free(file);ggml_free(ctx);return ok?0:1;
}
