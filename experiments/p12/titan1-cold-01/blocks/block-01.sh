set -eu
cd /data/local/tmp/kokora.p12.J6YttA
echo '{"round":4,"arm":"baseline"}'
cat /sys/class/power_supply/battery/temp
env LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin taskset f0 ./p12-synth fixture sample-baseline verified.onnx
cmp -s reference.f32 sample-baseline.f32 && cmp -s reference.pcm16 sample-baseline.pcm16
echo exact
echo '{"round":4,"arm":"mmap"}'
cat /sys/class/power_supply/battery/temp
env LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin taskset f0 ./p12-synth fixture sample-mmap verified.onnx --ort-mmap verified.ort
cmp -s reference.f32 sample-mmap.f32 && cmp -s reference.pcm16 sample-mmap.pcm16
echo exact
echo '{"round":4,"arm":"both"}'
cat /sys/class/power_supply/battery/temp
env LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin taskset f0 ./p12-synth fixture sample-both verified.onnx --ort-mmap verified.ort --stream-pcm
cmp -s reference.f32 sample-both.f32 && cmp -s reference.pcm16 sample-both.pcm16
echo exact
echo '{"round":4,"arm":"stream"}'
cat /sys/class/power_supply/battery/temp
env LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin taskset f0 ./p12-synth fixture sample-stream verified.onnx --stream-pcm
cmp -s reference.f32 sample-stream.f32 && cmp -s reference.pcm16 sample-stream.pcm16
echo exact
echo '{"round":5,"arm":"mmap"}'
cat /sys/class/power_supply/battery/temp
env LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin taskset f0 ./p12-synth fixture sample-mmap verified.onnx --ort-mmap verified.ort
cmp -s reference.f32 sample-mmap.f32 && cmp -s reference.pcm16 sample-mmap.pcm16
echo exact
echo '{"round":5,"arm":"stream"}'
cat /sys/class/power_supply/battery/temp
env LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin taskset f0 ./p12-synth fixture sample-stream verified.onnx --stream-pcm
cmp -s reference.f32 sample-stream.f32 && cmp -s reference.pcm16 sample-stream.pcm16
echo exact
echo '{"round":5,"arm":"baseline"}'
cat /sys/class/power_supply/battery/temp
env LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin taskset f0 ./p12-synth fixture sample-baseline verified.onnx
cmp -s reference.f32 sample-baseline.f32 && cmp -s reference.pcm16 sample-baseline.pcm16
echo exact
echo '{"round":5,"arm":"both"}'
cat /sys/class/power_supply/battery/temp
env LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin taskset f0 ./p12-synth fixture sample-both verified.onnx --ort-mmap verified.ort --stream-pcm
cmp -s reference.f32 sample-both.f32 && cmp -s reference.pcm16 sample-both.pcm16
echo exact
echo '{"round":6,"arm":"stream"}'
cat /sys/class/power_supply/battery/temp
env LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin taskset f0 ./p12-synth fixture sample-stream verified.onnx --stream-pcm
cmp -s reference.f32 sample-stream.f32 && cmp -s reference.pcm16 sample-stream.pcm16
echo exact
echo '{"round":6,"arm":"both"}'
cat /sys/class/power_supply/battery/temp
env LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin taskset f0 ./p12-synth fixture sample-both verified.onnx --ort-mmap verified.ort --stream-pcm
cmp -s reference.f32 sample-both.f32 && cmp -s reference.pcm16 sample-both.pcm16
echo exact
echo '{"round":6,"arm":"mmap"}'
cat /sys/class/power_supply/battery/temp
env LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin taskset f0 ./p12-synth fixture sample-mmap verified.onnx --ort-mmap verified.ort
cmp -s reference.f32 sample-mmap.f32 && cmp -s reference.pcm16 sample-mmap.pcm16
echo exact
echo '{"round":6,"arm":"baseline"}'
cat /sys/class/power_supply/battery/temp
env LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin taskset f0 ./p12-synth fixture sample-baseline verified.onnx
cmp -s reference.f32 sample-baseline.f32 && cmp -s reference.pcm16 sample-baseline.pcm16
echo exact
echo '{"round":7,"arm":"both"}'
cat /sys/class/power_supply/battery/temp
env LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin taskset f0 ./p12-synth fixture sample-both verified.onnx --ort-mmap verified.ort --stream-pcm
cmp -s reference.f32 sample-both.f32 && cmp -s reference.pcm16 sample-both.pcm16
echo exact
echo '{"round":7,"arm":"baseline"}'
cat /sys/class/power_supply/battery/temp
env LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin taskset f0 ./p12-synth fixture sample-baseline verified.onnx
cmp -s reference.f32 sample-baseline.f32 && cmp -s reference.pcm16 sample-baseline.pcm16
echo exact
echo '{"round":7,"arm":"stream"}'
cat /sys/class/power_supply/battery/temp
env LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin taskset f0 ./p12-synth fixture sample-stream verified.onnx --stream-pcm
cmp -s reference.f32 sample-stream.f32 && cmp -s reference.pcm16 sample-stream.pcm16
echo exact
echo '{"round":7,"arm":"mmap"}'
cat /sys/class/power_supply/battery/temp
env LD_LIBRARY_PATH=. KOKORA_VOICE=./af_heart.bin taskset f0 ./p12-synth fixture sample-mmap verified.onnx --ort-mmap verified.ort
cmp -s reference.f32 sample-mmap.f32 && cmp -s reference.pcm16 sample-mmap.pcm16
echo exact
