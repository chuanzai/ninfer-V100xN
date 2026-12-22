#include "ninfer/ops/argmax_packet.h"
#include "core/decode_graph.h"
#include "ninfer/ops/allreduce.h"
#include "ops/op_tester.h"

#include "core/arena.h"
#include <bit>
#include <numeric>
#include <atomic>
#include <array>
#include <cstddef>
#include <limits>
#include <memory>

using namespace ninfer;
using namespace ninfer::test;

namespace {
constexpr int width = 6;
constexpr int rows = 124160;
constexpr std::array widths{1, 5, 6, 1, 4};
struct Slot {
    std::array<float,width> values;
    std::array<int,width> indices;
};
using Inputs = std::array<Slot,widths.size()>;
using Outputs = std::array<std::array<int,width>,widths.size()>;

struct RankStorage {
    GuardedDeviceBuffer input{sizeof(Inputs)};
    GuardedDeviceBuffer output{sizeof(Outputs)};
    GuardedDeviceBuffer mail{width*2*2*sizeof(std::uint64_t)};
    GuardedDeviceBuffer epoch{sizeof(unsigned)};
};
}

int test_fused_tp2(const ExecutionContext& execution,const ops::PeerEvents& events,
                   const std::array<Tensor,2>& mail,const std::array<Tensor,2>& epoch){
    constexpr int size=8192;
    CUDA_CHECK(cudaSetDevice(0));
    std::vector<int> ids(2*size);
    std::iota(ids.begin(),ids.end(),0);
    const auto mapping=to_device(ids);
    Tensor map(mapping.p,DType::I32,{2*size});
    PinnedHostBuffer publication(sizeof(unsigned),true);
    auto* host=std::construct_at(static_cast<unsigned*>(publication.data()),0U);
    void* device=nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&device,host,0));
    auto counter=to_device(std::vector<unsigned>{0});
    std::array<DeviceBuffer,2> input,result,context,counts;
    std::array<Tensor,2> logits,winners;
    std::array<ops::ProposalRerankShard,2> rerank;
    for(int r=0;r<2;++r){
        CUDA_CHECK(cudaSetDevice(r));
        input[r]=DeviceBuffer(size*2);
        result[r]=DeviceBuffer(4);
        // Suffix 2,3 has one previous continuation, token 17.
        context[r]=to_device(std::vector<int>{2,3,17,2,0,4,3});
        std::vector<int> frequencies(2*size,0);
        frequencies[17]=1;
        counts[r]=to_device(frequencies);
        logits[r]=Tensor(input[r].p,DType::BF16,{size});
        winners[r]=Tensor(result[r].p,DType::I32,{1});
        auto* ptr=static_cast<int*>(context[r].p);
        rerank[r]={Tensor(ptr,DType::I32,{5}),Tensor(counts[r].p,DType::I32,{2*size}),
            Tensor(ptr+5,DType::I32,{1}),Tensor(ptr+6,DType::I32,{1}),{},{}};
    }
    int failures=0;
    unsigned round=0;
    for(int i=0;i<12;++i){
        const bool publish=i%3!=0;
        const bool boost=i%4==0;
        const int score=i%4==1?5:i%4==2?2:3;
        for(int r=0;r<2;++r){
            CUDA_CHECK(cudaSetDevice(r));
            std::vector<std::uint16_t> values(size,0);
            values[17]=std::bit_cast<unsigned>(float(r?score:2))>>16;
            input[r].copy_from_host(values.data(),values.size()*2);
        }
        ops::fused_rerank_proposal(logits,map,rerank,boost?4.F:0.F,winners,mail,epoch,1.8125F,
            publish?ops::Mtp4WidthPublication{static_cast<unsigned*>(counter.p),static_cast<unsigned*>(device)}:
                ops::Mtp4WidthPublication{},execution,events);
        for(int r=0;r<2;++r){
            CUDA_CHECK(cudaSetDevice(r));
            CUDA_CHECK(cudaStreamSynchronize(execution.dev[r]->stream));
            const int expected=boost || score==2?17:size+17;
            failures+=from_device<int>(result[r].p,1)[0]!=expected;
            failures+=from_device<unsigned>(epoch[r].data,1)[0]!=unsigned((i+1)%2);
            for(auto word:from_device<std::uint64_t>(mail[r].data,width*2*2))
                failures+=word!=~std::uint64_t{0};
        }
        // Boosted logit = 2+4*log(1+1/sqrt(2)), so its margin over 3 is below threshold.
        if(publish)failures+=std::atomic_ref<unsigned>(*host).load()!=((++round<<1)|unsigned(score==5));
    }
    std::cout<<(failures?"FAIL":"PASS")<<" TP2 fused proposal, mapped winner and MTP4 width\n";
    return failures;
}

int main() {
    int count;
    if(cudaGetDeviceCount(&count)!=cudaSuccess || count<2)return 77;
    const ExecutionContext execution({0,1});
    const ops::PeerEvents events(execution,ops::enable_peer_access(execution));
    if(!events.packet_storage(0) || !events.direct_peer_access())return 77;

    std::vector<int> map(rows*2);
    for(int i=0;i<rows*2;++i)map[i]=rows*2-1-i;
    CUDA_CHECK(cudaSetDevice(0));
    const auto mapping=to_device(map);
    std::array<std::unique_ptr<RankStorage>,2> storage;
    std::array<Tensor,2> mail,epoch;
    std::array<DecodeGraphDefinition,2> definitions;
    std::array<DecodeGraphExecutable,2> graphs;
    std::array<DecodeGraphDeviceCapture,2> captures;
    const std::array device_ids{0,1};
    DecodeGraphDeviceLauncher launcher(device_ids);
    for(int rank=0;rank<2;++rank){
        const auto& local=*execution.dev[rank];
        CUDA_CHECK(cudaSetDevice(local.device));
        storage[rank]=std::make_unique<RankStorage>();
        auto& tensors=*storage[rank];
        tensors.mail.fill(0xff);
        tensors.epoch.fill(0);
        mail[rank]=Tensor(tensors.mail.data(),DType::I64,{width,2,2});
        epoch[rank]=Tensor(tensors.epoch.data(),DType::I32,{1});
        captures[rank]={local.device,local.stream,&definitions[rank]};
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    if(test_fused_tp2(execution,events,mail,epoch))return 1;
    const auto body=[&] {
        for(std::size_t phase=0;phase<widths.size();++phase){
            const int columns=widths[phase];
            std::array<Tensor,2> values,indices,output;
            for(int rank=0;rank<2;++rank){
                auto* slot=static_cast<std::byte*>(storage[rank]->input.data())+phase*sizeof(Slot);
                auto* used=static_cast<int*>(storage[rank]->output.data())+phase*width;
                values[rank]=Tensor(slot+offsetof(Slot,values),DType::FP32,{1,columns});
                indices[rank]=Tensor(slot+offsetof(Slot,indices),DType::I32,{1,columns});
                output[rank]=Tensor(used,DType::I32,{columns});
            }
            const bool global=phase>=3;
            const auto* remap=phase%2 && !global?static_cast<const int*>(mapping.p):nullptr;
            ops::argmax_packet_tp2(values,indices,output,mail,epoch,global?0:rows,execution,events,remap);
        }
    };
    capture_device_graphs(captures,body);
    for(int rank=0;rank<2;++rank){
        CUDA_CHECK(cudaSetDevice(execution.dev[rank]->device));
        graphs[rank].instantiate(definitions[rank]);
        graphs[rank].upload(execution.dev[rank]->stream);
    }

    constexpr int replays=31;
    std::array<PinnedHostBuffer,2> input{
        PinnedHostBuffer(replays*sizeof(Inputs)), PinnedHostBuffer(replays*sizeof(Inputs))};
    std::vector<Outputs> expected(replays);
    for(int replay=0;replay<replays;++replay){
        for(auto& pinned:input)
            std::construct_at(static_cast<Inputs*>(pinned.data())+replay);
        for(std::size_t phase=0;phase<widths.size();++phase){
            for(int c=0;c<widths[phase];++c){
                std::array<float,2> scores;
                std::array<int,2> indices;
                for(int rank=0;rank<2;++rank){
                    const int selector=(replay+phase+c)%5;
                    const std::array score{0.F,-0.F,std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity(),float(rank)*(replay%2?1.F:-1.F)};
                    scores[rank]=selector<2?score[(rank+selector)%2]:score[selector];
                    const int index=(replay*1447+rank*98737+phase*271+c*149)%rows;
                    indices[rank]=phase>=3?(replay%2?rank:1-rank)*rows+index:index;
                    auto* batches=static_cast<Inputs*>(input[rank].data());
                    batches[replay][phase].values[c]=scores[rank];
                    batches[replay][phase].indices[c]=indices[rank];
                }
                if(phase>=3){
                    const bool second_wins=scores[1]>scores[0] || (scores[0]==scores[1] && indices[1]<indices[0]);
                    expected[replay][phase][c]=indices[second_wins];
                }else{
                    const int winner=scores[1]>scores[0]?rows+indices[1]:indices[0];
                    expected[replay][phase][c]=phase%2?map[winner]:winner;
                }
            }
        }
    }
    int failures=0;
    for(int replay=0;replay<replays;++replay){
        std::array<DecodeGraphDeviceLaunch,2> launches;
        for(int rank=0;rank<2;++rank){
            const auto& local=*execution.dev[rank];
            auto* source=static_cast<const Inputs*>(input[rank].data())+replay;
            launches[rank]={&graphs[rank],local.stream,storage[rank]->input.data(),source,sizeof(Inputs)};
        }
        if(replay==0){
            for(int rank=0;rank<2;++rank){
                const auto& local=*execution.dev[rank];
                const auto& launch=launches[rank];
                CUDA_CHECK(cudaSetDevice(local.device));
                CUDA_CHECK(cudaMemcpyAsync(launch.device_input,launch.host_input,launch.input_bytes,
                                           cudaMemcpyHostToDevice,local.stream));
            }
            body();
        }else{
            launcher.launch(launches);
        }
        if(replay!=0 && replay%5!=0)continue;
        for(int rank=0;rank<2;++rank){
            const auto& local=*execution.dev[rank];
            CUDA_CHECK(cudaSetDevice(local.device));
            local.synchronize();
            for(std::size_t phase=0;phase<widths.size();++phase){
                const int columns=widths[phase];
                const auto* result=static_cast<const int*>(storage[rank]->output.data())+phase*width;
                const auto& reference=expected[replay][phase];
                failures+=verify_exact("TP2 packet lower-row argmax",from_device<int>(result,columns),
                    std::vector<int>(reference.begin(),reference.begin()+columns));
            }
            const auto observed=from_device<unsigned>(epoch[rank].data,1);
            failures+=observed[0]!=static_cast<unsigned>(((replay+1)*widths.size())%2);
            const auto messages=from_device<std::uint64_t>(mail[rank].data,width*2*2);
            failures+=!std::all_of(messages.begin(),messages.end(),[](auto word){return word==~std::uint64_t{0};});
            failures+=storage[rank]->input.verify_guards("TP2 independent graph ingress");
            failures+=storage[rank]->output.verify_guards("TP2 packet output");
            failures+=storage[rank]->mail.verify_guards("TP2 packet mailbox");
            failures+=storage[rank]->epoch.verify_guards("TP2 packet epoch");
        }
    }
    std::cout<<(failures?"FAIL":"PASS")
        <<" exact TP2 packet argmax, ordering before map, changed independent Graph, repeated widths and guards\n";
    return failures?1:0;
}
