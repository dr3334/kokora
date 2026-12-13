#include "plans.h"
#include <cassert>
#include <iostream>

template<class F>
void rejects(F fn) {
    try { fn(); assert(false); }
    catch(const std::runtime_error&) {}
}

int main(int argc,char** argv) {
    zh11::Plans p;
    assert(p.choose(33).file()=="generator_65.dla");
    const char* caps="32 48 65 80 100 116 128 144 160 176 192 200";
    for(auto bad:{"","33 33 200","1 1e2 200","-1 200","100 20 200","0 200","99999999999999999"}) {
        rejects([&]{ zh11::Plans().configure(bad,nullptr); });
        rejects([&]{ zh11::Plans().configure(caps,bad); });
    }
    rejects([&]{ zh11::Plans().configure("180",nullptr); });
    rejects([&]{ zh11::Plans().configure(nullptr,"3 32"); });
    rejects([&]{ p.choose(0); });
    rejects([&]{ p.choose(201); });
    p.configure(caps,"31 32 33 34 35 36 37 38 39 40");
    for(int d=1;d<=200;++d) {
        auto plan=p.choose(d);
        if(d>=31 && d<=40) {
            assert(plan.full && plan.cap==d);
            assert(plan.file()=="full_"+std::to_string(d)+".dla");
        } else {
            int expected=0;
            for(int k:{32,48,65,80,100,116,128,144,160,176,192,200})
                if(k>=d) { expected=k; break; }
            assert(!plan.full && plan.cap==expected);
            assert(plan.file()=="generator_"+std::to_string(expected)+".dla");
        }
    }
    for(auto wrong:{"200 215 240","201","200 241","200 240"})
        rejects([&]{ zh11::Plans().configure(wrong,nullptr); });
    rejects([&]{ zh11::Plans().configure("200 216 240","201"); });
    p.configure("200 216 240",nullptr);
    for(int d=201;d<=240;++d) assert(p.choose(d).cap==(d<=216?216:240));
    rejects([&]{ p.choose(241); });
    if(argc>=2) {
        p.configure(argv[1],argc>2?argv[2]:nullptr);
        for(int d=1;d<=p.limit();++d) std::cout<<p.choose(d).file()<<"\n";
    }
}
