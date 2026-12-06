package kokoro.listen;

import android.app.Activity;
import android.app.Instrumentation;
import android.content.Context;
import android.content.Intent;
import android.os.Bundle;
import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.FutureTask;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import kokoro.p13.TrackSink;
import org.json.JSONObject;

public final class Listen extends Instrumentation {
    private Bundle args;

    @Override public void onCreate(Bundle arguments) {
        super.onCreate(arguments);
        args = arguments;
        start();
    }

    @Override public void onStart() {
        Bundle result = new Bundle();
        int code = Activity.RESULT_CANCELED;
        try {
            Context context = getTargetContext();
            int port = Integer.parseInt(args.getString("port"));
            String token = args.getString("token");
            Activity player = startActivitySync(
                    new Intent(context, Player.class).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
            try {
                waitForIdleSync();
                result.putString("listen_result", speak(context, port, token).toString());
                code = Activity.RESULT_OK;
            } finally {
                runOnMainSync(player::finish);
            }
        } catch (Exception e) {
            result.putString("listen_error", android.util.Log.getStackTraceString(e));
        }
        finish(code, result);
    }

    private static JSONObject speak(Context context, int port, String token) throws Exception {
        try (Socket socket = new Socket()) {
            socket.connect(new InetSocketAddress("127.0.0.1", port), 5_000);
            socket.setSoTimeout(45_000);
            DataInputStream input = new DataInputStream(new BufferedInputStream(socket.getInputStream()));
            long request = System.nanoTime();
            try (TrackSink sink = new TrackSink(context, request)) {
                LinkedBlockingQueue<byte[]> pending = new LinkedBlockingQueue<>();
                FutureTask<JSONObject> receiver = new FutureTask<>(() -> receive(input, pending));
                Thread reader = new Thread(receiver, "kokoro-pcm");
                reader.setDaemon(true);
                socket.getOutputStream().write((token + " long\n").getBytes(StandardCharsets.US_ASCII));
                reader.start();
                int frames = 0, segments = 0;
                while (!receiver.isDone() || !pending.isEmpty()) {
                    byte[] pcm = pending.poll(50, TimeUnit.MILLISECONDS);
                    if (pcm != null) {
                        sink.accept(pcm);
                        frames += pcm.length / 2;
                        segments++;
                    }
                }
                JSONObject nativeResult = receiver.get();
                if (!nativeResult.getBoolean("ok"))
                    throw new IOException(nativeResult.optString("error", "NP7 inference failed"));
                if (nativeResult.getInt("samples") != frames || nativeResult.getInt("npu_runs") != segments)
                    throw new IOException("Incomplete NP7 PCM stream");
                JSONObject audio = sink.finish(frames);
                return new JSONObject()
                        .put("backend", nativeResult.getString("backend"))
                        .put("session_ms", nativeResult.getDouble("session_ms"))
                        .put("first_pcm_ms", audio.get("first_pcm_ms"))
                        .put("onset_ms", audio.get("onset_present_ms"))
                        .put("done_ms", audio.get("head_eos_observed_ms"))
                        .put("audio_seconds", frames / 24_000.0)
                        .put("segments", segments)
                        .put("underruns", audio.getInt("underruns_during_content"))
                        .put("muted", audio.getBoolean("stream_muted") || audio.getInt("stream_volume") == 0);
            }
        }
    }

    private static JSONObject receive(DataInputStream input, LinkedBlockingQueue<byte[]> pending)
            throws Exception {
        int total = 0;
        for (int size; (size = input.readInt()) != 0; ) {
            if (size < 0 || size > 240_000 || (size & 1) != 0 || total + size > 180 * 24_000 * 2)
                throw new IOException("Invalid NP7 PCM block length or more than 180 seconds of audio");
            byte[] pcm = new byte[size];
            input.readFully(pcm);
            pending.add(pcm);
            total += size;
        }
        int length = input.readInt();
        if (length <= 0 || length > 65_536) throw new IOException("Invalid NP7 result length");
        byte[] metadata = new byte[length];
        input.readFully(metadata);
        return new JSONObject(new String(metadata, StandardCharsets.UTF_8));
    }
}
