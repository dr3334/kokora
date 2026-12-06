package kokoro.p13;

import android.app.Service;
import android.content.Intent;
import android.os.Binder;
import android.os.IBinder;
import android.os.Process;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import org.json.JSONObject;

/** Private bound Android service: one playback job at a time, no public synthesis endpoint. */
public final class TtsService extends Service {
    public final class Local extends Binder {
        Future<JSONObject> speak(int port,String token,String fixture,String lifecycle,long startNs) {
            if (!(fixture.equals("short") || fixture.equals("long")) || !token.matches("[0-9a-f]{32}"))
                throw new IllegalArgumentException("Bad fixture or experiment token");
            if (port<1 || port>65535) throw new IllegalArgumentException("Bad loopback port");
            return executor.submit(() -> play(port, token, fixture, lifecycle, startNs));
        }
    }
    private ExecutorService executor;
    private final Local local = new Local();
    @Override public void onCreate() { super.onCreate(); executor=Executors.newSingleThreadExecutor(); }
    @Override public IBinder onBind(Intent intent) { return local; }
    @Override public void onDestroy() { executor.shutdownNow(); super.onDestroy(); }

    private JSONObject play(int port, String token, String fixture, String lifecycle, long start)
            throws Exception {
        final long serviceEntry=System.nanoTime();
        int bytes=0, chunks=0;
        JSONObject nativeResult;
        JSONObject result;
        byte[] submitted;
        try (TrackSink track=new TrackSink(this, start); Socket socket=new Socket()) {
            socket.connect(new InetSocketAddress(InetAddress.getByAddress(new byte[]{127,0,0,1}),port),3000);
            socket.setSoTimeout(18000);
            BufferedOutputStream req=new BufferedOutputStream(socket.getOutputStream());
            req.write((token+" "+fixture+"\n").getBytes(StandardCharsets.US_ASCII));
            req.flush();
            DataInputStream input=new DataInputStream(new BufferedInputStream(socket.getInputStream()));
            for(;;) {
                final int size=input.readInt();
                if(size==0) break;
                if(size<0 || size>240000 || size%2!=0 || bytes+size>2*24_000*20)
                    throw new IOException("Invalid PCM frame");
                byte[] pcm=new byte[size];
                input.readFully(pcm);
                track.accept(pcm);
                bytes+=size; ++chunks;
            }
            final int trailer=input.readInt();
            if(trailer<2 || trailer>32768) throw new IOException("Invalid trailer length");
            byte[] json=new byte[trailer];
            input.readFully(json);
            nativeResult=new JSONObject(new String(json,StandardCharsets.UTF_8));
            if(!nativeResult.getBoolean("ok")) throw new IOException(nativeResult.optString("error","Worker failed"));
            if(nativeResult.getInt("samples")*2!=bytes || nativeResult.getInt("npu_runs")!=chunks)
                throw new IOException("Worker/TTS PCM accounting differs");
            result=track.finish(bytes/2);
            submitted=track.submittedPcm();
        }
        // It is the actual successful AudioTrack writes that must match, not a pre-write copy.
        final byte[] reference=readAll(getAssets().open(fixture+".pcm16"));
        if(!Arrays.equals(reference,submitted))
            throw new IOException("AudioTrack PCM differs byte-for-byte from P0 reference");
        try(FileOutputStream save=new FileOutputStream(new File(getFilesDir(),fixture+"-"+lifecycle+".pcm16"))) {
            save.write(submitted);
        }
        result.put("fixture",fixture).put("lifecycle",lifecycle)
            .put("app_pid",Process.myPid()).put("java_entry_ms",(serviceEntry-start)/1e6)
            .put("pcm_bit_exact",true).put("pcm_bytes",submitted.length)
            .put("app_peak_rss_kib",status("/proc/self/status","VmHWM"))
            .put("app_pss_kib",status("/proc/self/smaps_rollup","Pss"))
            .put("native",nativeResult);
        return result;
    }

    private static byte[] readAll(InputStream input) throws IOException {
        try(InputStream in=input; ByteArrayOutputStream out=new ByteArrayOutputStream()) {
            byte[] b=new byte[4096];
            int n;
            while((n=in.read(b))!=-1) out.write(b,0,n);
            return out.toByteArray();
        }
    }

    private static int status(String file,String key) throws IOException {
        try(java.io.BufferedReader in=new java.io.BufferedReader(new java.io.FileReader(file))) {
            for(String line;(line=in.readLine())!=null;) {
                if(line.startsWith(key+":")) return Integer.parseInt(line.substring(key.length()+1).trim().split("\\s+",2)[0]);
            }
        }
        return -1;
    }
}
