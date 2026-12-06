// Titan 1 experiment: one resident CLI, local fork/exec pipes, local f32 consumption.
#include <unistd.h>
#include <sys/wait.h>
#include <sys/resource.h>
#include <fcntl.h>
#include <signal.h>
#include <cstdio>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock=std::chrono::steady_clock;
int main(int argc,char** argv) {
    if(argc!=8) return 2; // lab input out measured warm threads prefixes (unused flag prohibited)
    const std::string client=argv[1], dir=argv[2], out=argv[3];
    const int count=std::stoi(argv[4]), warm=std::stoi(argv[5]);
    if(count<1 || warm<0 || std::string(argv[7])!="local-pipe") return 2;
    int input[2], output[2];
    if(pipe2(input,O_CLOEXEC) || pipe2(output,O_CLOEXEC)) return 3;
    const pid_t child=fork();
    if(child<0) return 3;
    if(!child) {
        if(dup2(input[0],STDIN_FILENO)<0 || dup2(output[1],STDOUT_FILENO)<0) _exit(126);
        execl(client.c_str(),client.c_str(),"smart","@-","-","1","0",argv[6],(char*)nullptr);
        _exit(127);
    }
    close(input[0]); close(output[1]);
    signal(SIGPIPE,SIG_IGN);
    FILE* send=fdopen(input[1],"w");
    FILE* receive=fdopen(output[0],"r");
    if(!send||!receive) return 4;
    char* buffer=nullptr;
    size_t capacity=0;
    int rc=0;
    try {
        for(int i=-warm;i<count;++i) {
            auto start=Clock::now();
            if(fprintf(send,"%s\t%s\n",dir.c_str(),out.c_str())<0 || fflush(send))
                throw std::runtime_error("IPC request failed");
            std::string row;
            for(;;) {
                if(getline(&buffer,&capacity,receive)<0) throw std::runtime_error("IPC reply EOF");
                row=buffer;
                if(row.find("\"iteration\":0")!=std::string::npos) break;
                std::cout<<row;
            }
            // Read all produced PCM32 bytes on this device; do not time an adb pull.
            std::ifstream pcm(out,std::ios::binary);
            if(!pcm) throw std::runtime_error("IPC wave open failed");
            char data[4096]; size_t bytes=0;
            while(pcm) { pcm.read(data,sizeof(data)); bytes+=pcm.gcount(); }
            if(!bytes || !pcm.eof()) throw std::runtime_error("IPC wave read failed");
            const double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            if(i>=0) {
                row.erase(row.rfind('}'));
                std::cout<<row<<",\"ipc_ms\":"<<ms<<",\"ipc_pcm_bytes\":"<<bytes<<"}"<<std::endl;
            }
        }
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; rc=1; }
    free(buffer);
    fclose(send);
    fclose(receive);
    int status=0;
    if(waitpid(child,&status,0)<0 || !WIFEXITED(status) || WEXITSTATUS(status)) rc=1;
    struct rusage usage{};
    if(!getrusage(RUSAGE_CHILDREN,&usage)) std::cout<<"{\"child_hwm_kib\":"<<usage.ru_maxrss<<"}\n";
    return rc;
}
