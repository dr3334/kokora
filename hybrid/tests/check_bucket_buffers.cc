#include "../bucket_buffers.h"

#include <cassert>
#include <vector>

int main() {
    constexpr int cap=4;
    kokora::BucketInputs<float> inputs(cap);
    const std::vector<float> a(512*8,2.f), b(22*481,3.f), style(128,.25f);
    auto full=inputs.prepare(4,a.data(),b.data(),style.data());
    assert(full[0].data==a.data() && full[1].data==b.data() && full[2].data==style.data());
    assert(full[0].bytes==512*8*4 && full[1].bytes==22*481*4 && full[3].bytes==563*4);

    const std::vector<float> a3(512*6,4.f), b3(22*361,5.f);
    auto large=inputs.prepare(3,a3.data(),b3.data(),style.data());
    const std::vector<float> a2(512*4,6.f), b2(22*241,7.f);
    auto small=inputs.prepare(2,a2.data(),b2.data(),style.data());
    assert(large[0].data==small[0].data && large[1].data==small[1].data && large[3].data==small[3].data);
    const auto* pa=static_cast<const float*>(small[0].data);
    const auto* pb=static_cast<const float*>(small[1].data);
    for(int ch=0;ch<512;++ch) for(int i=0;i<8;++i) assert(pa[8*ch+i]==(i<4?6.f:0.f));
    for(int ch=0;ch<22;++ch) for(int i=0;i<481;++i) assert(pb[481*ch+i]==(i<241?7.f:0.f));
    const auto* meta=static_cast<const float*>(small[3].data);
    assert(meta[0]==2.f && meta[1]==481.f/241);
    for(int i=0;i<80;++i) assert(meta[2+i]==(i<40?1.f:0.f));
    for(int i=0;i<481;++i) assert(meta[82+i]==(i<241?1.f:0.f));
    for(size_t d:{4,1,3,2}) {
        auto p=inputs.prepare_separate(d,a.data(),b.data(),style.data());
        assert(p[3].bytes==sizeof(float) && p[4].bytes==sizeof(float));
        assert(*static_cast<float*>(p[3].data)==float(cap)/d);
        assert(*static_cast<float*>(p[4].data)==481.f/(120*d+1));
        assert(p[5].bytes==80*sizeof(float) && p[6].bytes==481*sizeof(float));
        for(size_t j=0;j<80;++j) assert(static_cast<float*>(p[5].data)[j]==(j<20*d?1.f:0.f));
        for(size_t j=0;j<481;++j) assert(static_cast<float*>(p[6].data)[j]==(j<120*d+1?1.f:0.f));
    }
    kokora::BucketInputs<float> early(cap,true);
    std::vector<float> low(514*cap);
    for(size_t i=0;i<low.size();++i) low[i]=float(i+1);
    for(size_t d:{4,1,3,2}) {
        auto p=early.prepare_separate(d,low.data(),b.data(),style.data());
        assert(p[0].bytes==514*cap*sizeof(float));
        if(d==cap) assert(p[0].data==low.data());
        auto padded=static_cast<const float*>(p[0].data);
        for(int c=0;c<514;++c) for(size_t t=0;t<cap;++t)
            assert(padded[c*cap+t]==(t<d?low[c*d+t]:0.f));
    }
    auto exact=early.prepare_full(cap,low.data(),b.data(),style.data());
    assert(exact[0].data==low.data() && exact[0].bytes==low.size()*sizeof(float));
    assert(exact[1].data==b.data() && exact[1].bytes==b.size()*sizeof(float));
    assert(exact[2].data==style.data() && exact[2].bytes==style.size()*sizeof(float));
    for(size_t d:{0,1,3,5}) {
        try {
            early.prepare_full(d,low.data(),b.data(),style.data());
            assert(false);
        } catch(const std::invalid_argument&) {}
    }
    try {
        inputs.prepare_full(cap,a.data(),b.data(),style.data());
        assert(false);
    } catch(const std::invalid_argument&) {}
}

