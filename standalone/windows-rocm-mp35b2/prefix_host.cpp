// Local b13056 worker. The parent owns the exact model, HIP DLLs and input JPEGs.
// Sequence 0 stays at the end of the text prefix. Sequence 1 is disposable.
#include "llama.h"
#include "mtmd-helper.h"
#include "ggml-backend.h"
#include <nlohmann/json.hpp>
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<llama_token>;
constexpr int batch_size = 1024;
constexpr int action_end = 248078;
constexpr int max_prediction = 56;

static void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now()-t).count();
}
static void send(const json &data) {
    const auto text = data.dump(-1, ' ', false, json::error_handler_t::replace);
    check(std::printf("%s\n", text.c_str()) > 0 && std::fflush(stdout)==0, "pipe closed");
}
static std::string packet(unsigned limit) {
    uint32_t n = 0;
    if (!std::fread(&n,sizeof(n),1,stdin)) return {};
    check(n <= limit, "packet limit");
    std::string buf(n,'\0');
    check(std::fread(buf.data(),1,n,stdin)==n, "incomplete packet");
    return buf;
}
template<class T, void(*Free)(T*)>
using object = std::unique_ptr<T,decltype(Free)>;

struct Session {
    llama_context *ctx;
    mtmd_context *vision;
    const llama_vocab *vocab;
    llama_memory_t memory;
    llama_batch_ext *batch;
    Tokens saved;
    bool joint;

    // The image occupies 880 rows but advances the text position by only 40.
    // Keep the same temporal, height, width and reserved coordinates as mtmd.
    void together(const mtmd_input_chunk *image, const float *emb, const Tokens &tail, int &pos) {
        check(mtmd_decode_use_mrope(vision) && !mtmd_decode_use_non_causal(vision,image),
              "joint prefill requires causal M-RoPE");
        auto grid=mtmd_input_chunk_get_tokens_image(image);
        int stride=llama_model_n_embd_inp(llama_get_model(ctx));
        check(grid && stride==4096 && mtmd_input_chunk_get_n_pos(image)==40, "image layout");
        llama_batch_ext_clear(batch);
        for (int i=0;i<880;++i) {
            llama_embd e{emb+size_t(i)*stride,1,size_t(stride)};
            int idx=llama_batch_ext_add_embd(batch,1,e);
            auto p=mtmd_image_tokens_get_decoder_pos(grid,pos,i);
            const llama_pos coords[]={int(p.t),int(p.y),int(p.x),int(p.z)};
            check(idx==i && llama_batch_ext_set_pos(batch,idx,coords),"joint image row");
        }
        pos+=mtmd_input_chunk_get_n_pos(image);
        int idx=-1;
        for (auto token : tail) {
            idx=llama_batch_ext_add_token(batch,1,token);
            check(idx>=880 && llama_batch_ext_set_pos(batch,idx,&pos),"joint text row");
            ++pos;
        }
        check(idx==886 && llama_batch_ext_set_output_logits(batch,idx,true),"joint logits");
        check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"joint decode");
        std::fprintf(stderr,"B2_JOINT rows=%d next=%d\n",idx+1,pos);
    }

    void text(int seq, const Tokens &tokens, int pos, bool logits) {
        check(!tokens.empty() && tokens.size()<=batch_size, "text batch length");
        llama_batch_ext_clear(batch);
        int last = -1;
        for (auto token : tokens) {
            last = llama_batch_ext_add_token(batch, seq, token);
            check(last >= 0 && llama_batch_ext_set_pos(batch,last,&pos), "text batch position");
            ++pos;
        }
        if (logits) check(llama_batch_ext_set_output_logits(batch,last,true), "logits");
        check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0, "decode");
    }

    json run(const std::string &prompt, const std::string &bytes, bool reuse) {
        auto start = Clock::now(), tick = start;
        auto stage = [&]() {
            llama_synchronize(ctx);
            const double ms = elapsed(tick);
            tick = Clock::now();
            return ms;
        };
        auto wrapper = mtmd_helper_bitmap_init_from_buf(vision,
            reinterpret_cast<const unsigned char *>(bytes.data()),bytes.size(),false,mtmd_helper_init_opt_default());
        object<mtmd_bitmap,mtmd_bitmap_free> bitmap(wrapper.bitmap,mtmd_bitmap_free);
        check(bitmap && !wrapper.video_ctx, "JPEG decode");
        object<mtmd_input_chunks,mtmd_input_chunks_free> chunks(mtmd_input_chunks_init(),mtmd_input_chunks_free);
        mtmd_input_text input{prompt.data(),prompt.size(),true,true};
        const mtmd_bitmap *frame = bitmap.get();
        check(mtmd_tokenize(vision,chunks.get(),&input,&frame,1)==0, "multimodal tokenize");
        Tokens prefix, tail;
        const mtmd_input_chunk *image = nullptr;
        for (size_t i=0;i<mtmd_input_chunks_size(chunks.get());++i) {
            auto chunk = mtmd_input_chunks_get(chunks.get(),i);
            if (mtmd_input_chunk_get_type(chunk)==MTMD_INPUT_CHUNK_TYPE_TEXT) {
                size_t count=0;
                auto data=mtmd_input_chunk_get_tokens_text(chunk,&count);
                auto &group = image ? tail : prefix;
                if (count) group.insert(group.end(),data,data+count);
            } else {
                check(!image && mtmd_input_chunk_get_type(chunk)==MTMD_INPUT_CHUNK_TYPE_IMAGE,"expected one image");
                image=chunk;
            }
        }
        check(image && mtmd_input_chunk_get_n_tokens(image)==880, "expected 880 image tokens");
        check(!prefix.empty() && prefix.back()==248053 && tail.size()==7 &&
              tail.front()==248054 && tail.back()==248077, "prompt boundary");
        check(prefix.size()+880+tail.size()+max_prediction<=4096, "context overflow");
        int pos = int(prefix.size());
        const double prepare_ms=stage();
        check(llama_memory_seq_rm(memory,1,0,-1), "discard previous working state");
        const bool hit = reuse && saved==prefix;
        if (!hit) {
            check(llama_memory_seq_rm(memory,0,0,-1), "discard previous prefix");
            text(0,prefix,0,false);
            llama_synchronize(ctx);
            saved=prefix;
        }
        check(llama_memory_seq_pos_max(memory,0)==pos-1, "prefix length");
        llama_memory_seq_cp(memory,0,1,0,-1);
        check(llama_memory_seq_pos_max(memory,1)==pos-1, "copy prefix");
        const double prefix_ms=stage();
        check(mtmd_encode_chunk(vision,image)==0,"vision encode");
        auto embeddings=mtmd_get_output_embd(vision);
        check(embeddings!=nullptr,"vision embeddings");
        const double vision_ms=stage();
        json image_ms=nullptr, tail_ms=nullptr, joint_ms=nullptr;
        if (joint) {
            together(image,embeddings,tail,pos);
            joint_ms=stage();
        } else {
            int next=pos;
            check(mtmd_helper_decode_image_chunk(vision,ctx,image,embeddings,pos,1,batch_size,
                                                 &next,nullptr,nullptr)==0,"image prefill");
            check(next==pos+mtmd_input_chunk_get_n_pos(image), "image position");
            image_ms=stage();
            text(1,tail,next,true);
            pos=next+int(tail.size());
            tail_ms=stage();
        }
        Tokens generated;
        std::string content;
        const int n_vocab=llama_vocab_n_tokens(vocab);
        for (int i=0;i<max_prediction;++i) {
            auto logits=llama_get_logits_ith(ctx,-1);
            check(logits!=nullptr,"missing logits");
            auto best=std::max_element(logits,logits+n_vocab);
            check(std::isfinite(*best),"invalid logits");
            auto token=llama_token(best-logits);
            generated.push_back(token);
            if (token==action_end) break;
            char piece[512];
            int n=llama_token_to_piece(vocab,token,piece,sizeof(piece),0,true);
            check(n>=0,"invalid token piece");
            content.append(piece,n);
            if (llama_vocab_is_eog(vocab,token) || i==max_prediction-1) break;
            text(1,{token},pos++,true);
        }
        const double decode_ms=stage();
        check(llama_memory_seq_pos_max(memory,0)==int(prefix.size())-1,"image leaked into saved prefix");
        return {{"tokens",generated},{"content",content},{"prefix_tokens",prefix.size()},
                {"image_tokens",mtmd_input_chunk_get_n_tokens(image)},{"image_positions",mtmd_input_chunk_get_n_pos(image)},
                {"tail_tokens",tail.size()},{"cache_n",hit ? prefix.size():0},{"prepare_ms",prepare_ms},
                {"prefix_ms",prefix_ms},{"vision_ms",vision_ms},{"image_ms",image_ms},{"tail_ms",tail_ms},{"joint_ms",joint_ms},
                {"decode_ms",decode_ms},{"worker_ms",elapsed(start)}};
    }
};

int main(int argc, char **argv) try {
    const bool joint=argc==5 && std::string(argv[4])=="joint";
    check(argc==4 || joint, "expected runtime directory and language/vision model paths");
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
    ggml_backend_load_all_from_path(argv[1]);
    llama_backend_init();
    auto dev = ggml_backend_dev_by_name("ROCm0");
    check(dev && std::string(ggml_backend_dev_description(dev))=="AMD Radeon RX 7800M","wrong adapter");
    ggml_backend_dev_t devices[]={dev,nullptr};
    auto vp=mtmd_context_params_default();
    vp.use_gpu=true;
    vp.device=dev;
    vp.warmup=false;
    vp.n_threads=16;
    vp.image_min_tokens=32;
    vp.image_max_tokens=880;
    vp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    vp.print_timings=false;
    // Match b13056 server memory planning before allocating the language model.
    const auto plan=mtmd_get_memory_usage(argv[3],vp);
    check(plan.image_max_tokens==880 && plan.backend_mem_usage.count(dev), "projection memory plan");
    std::fprintf(stderr,"B2_PLAN %zu bytes on ROCm0\n",plan.backend_mem_usage.at(dev));
    auto mp=llama_model_default_params();
    mp.devices=devices;
    mp.n_gpu_layers=999;
    mp.use_extra_bufts=false;
    mp.split_mode=LLAMA_SPLIT_MODE_NONE;
    mp.load_mtp=false;
    object<llama_model,llama_model_free> model(llama_model_load_from_file(argv[2],mp),llama_model_free);
    check(bool(model),"model load");
    auto cp=llama_context_default_params();
    cp.n_ctx=4096;
    cp.n_seq_max=2;
    cp.n_outputs_max=2;
    cp.n_outputs_max_per_seq=1;
    cp.kv_unified=true;
    cp.n_batch=cp.n_ubatch=batch_size;
    cp.n_threads=cp.n_threads_batch=16;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    object<llama_context,llama_free> ctx(llama_init_from_model(model.get(),cp),llama_free);
    check(bool(ctx),"context");
    object<mtmd_context,mtmd_free> vision(mtmd_init_from_file(argv[3],model.get(),vp),mtmd_free);
    check(bool(vision),"vision model");
    object<llama_batch_ext,llama_batch_ext_free> batch(llama_batch_ext_init(ctx.get()),llama_batch_ext_free);
    check(bool(batch),"batch");
    Session session{ctx.get(),vision.get(),llama_model_get_vocab(model.get()),llama_get_memory(ctx.get()),batch.get(),{},joint};
    send({{"ready",true},{"marker",mtmd_default_marker()}});
    for (;;) {
        auto prompt=packet(65536);
        if (prompt.empty()) break;
        const bool reuse=prompt.front()=='1';
        check(reuse || prompt.front()=='0',"invalid cache mode");
        auto jpeg=packet(4u<<20);
        check(!jpeg.empty(),"missing image");
        send(session.run(prompt.substr(1),jpeg,reuse));
    }
    return 0;
} catch (const std::exception &err) {
    std::fprintf(stderr,"B2 worker failed: %s\n",err.what());
    return 1;
}
