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
}

