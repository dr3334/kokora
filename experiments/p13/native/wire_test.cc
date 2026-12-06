#include "wire.h"
#include <cassert>
#include <limits>
#include <sys/socket.h>

static uint32_t header(p13::Fd& rx) {
    uint32_t length;
    assert(recv(rx.get(),&length,sizeof(length),MSG_WAITALL)==sizeof(length));
    return ntohl(length);
}
static std::vector<uint8_t> data(p13::Fd& rx,size_t length) {
    std::vector<uint8_t> b(length);
    assert(recv(rx.get(),b.data(),length,MSG_WAITALL)==static_cast<ssize_t>(length));
    return b;
}
int main() {
    int pair[2];
    assert(socketpair(AF_UNIX,SOCK_STREAM,0,pair)==0);
    p13::Fd tx(pair[0]),rx(pair[1]);
    assert(p13::valid_token("abc_123-c"));
    assert(!p13::valid_token("abc\n123"));
    assert(p13::fixture("abc_123-c short","abc_123-c")==p13::Fixture::Short);
    assert(p13::fixture("abc_123-c long","abc_123-c")==p13::Fixture::Long);
    assert(p13::fixture("abc_123-c ../long","abc_123-c")==p13::Fixture::Invalid);
    assert(p13::fixture("different long","abc_123-c")==p13::Fixture::Invalid);
    assert(p13::fixture("abc_123-c short extra","abc_123-c")==p13::Fixture::Invalid);

    static const char request[]="abc_123-c short\n";
    assert(send(tx.get(),request,sizeof(request)-1,0)==sizeof(request)-1);
    assert(p13::fixture(p13::read_line(rx.get()),"abc_123-c")==p13::Fixture::Short);

    static const char long_request[256]={};
    assert(send(tx.get(),long_request,sizeof(long_request),0)==sizeof(long_request));
    bool rejected=false;
    try { (void)p13::read_line(rx.get()); }
    catch(const std::invalid_argument&) {rejected=true;}
    assert(rejected);

    p13::Reply reply(tx.get());
    reply.pcm({0.0f,1.0f,-1.0f,2.0f,-2.0f,0.5f});
    assert(header(rx)==12);
    assert(data(rx,12)==std::vector<uint8_t>({0,0,255,127,1,128,255,127,1,128,0,64}));
    bool nonfinite=false;
    try { reply.pcm({std::numeric_limits<float>::quiet_NaN()}); }
    catch(const std::runtime_error&) {nonfinite=true;}
    assert(nonfinite && reply.can_trailer());
    reply.trailer("{\"ok\":false}");
    assert(header(rx)==0);
    assert(header(rx)==12);
    const auto json=data(rx,12);
    assert(std::string(json.begin(),json.end())=="{\"ok\":false}");
    assert(!reply.can_trailer());

    // A disconnected peer must not get an error trailer appended to PCM.
    assert(shutdown(rx.get(),SHUT_RD)==0);
    p13::Reply interrupted(tx.get());
    bool broken=false;
    try { interrupted.pcm({1.f}); }
    catch(const std::runtime_error&) {broken=true;}
    assert(broken && !interrupted.can_trailer());
}
