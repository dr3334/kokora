#!/system/bin/sh
set -eu
stage=${0%/*}
export CLASSPATH="$stage/lib/bench.jar:$DEMO_APK"
export LD_LIBRARY_PATH="$stage/lib"
exec app_process "-Djava.library.path=$stage/lib:/system/lib64:/vendor/lib64" /system/bin Bench "$@"
