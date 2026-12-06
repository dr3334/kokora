package kokoro.p13;

import android.content.Context;
import android.media.AudioAttributes;
import android.media.AudioDeviceInfo;
import android.media.AudioFormat;
import android.media.AudioManager;
import android.media.AudioTimestamp;
import android.media.AudioTrack;
import android.os.Build;
import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;

/** One request, one real AudioTrack. Successful writes are not a playback clock. */
public final class TrackSink implements AutoCloseable {
    private static final int RATE = 24_000;
    private static final int FRAME_BYTES = 2;
    private static final int GATE_FRAMES = RATE / 20; // Nominal 50 ms, capped by AudioTrack.
    private static final int EDGE_ANCHOR_FRAMES = RATE / 4;
    private static final int ONSET_ANCHOR_FRAMES = RATE / 20;
    private static final int ONSET_ABS_SAMPLE = 328; // About 1% FS, not an acoustic detector.
    private static final long NS_MS = 1_000_000L;

    private final AudioTrack track;
    private final AudioManager audio;
    private final long requestNs;
    private final int requestedBufferBytes;
    private final ByteBuffer writeBuffer = ByteBuffer.allocateDirect(8192);
    private final ByteArrayOutputStream submitted = new ByteArrayOutputStream();
    private final AudioTimestamp sample = new AudioTimestamp();
    private final List<Underrun> underruns = new ArrayList<>();

    // One producer (Service thread). The only other participant samples playback.
    private int startThreshold;
    private Thread sampler;
    private volatile boolean observing;
    private boolean closed;
    private long playNs;
    private long firstPcmNs;
    private long firstWriteNs;
    private long lastWriteNs;
    private int framesWritten;
    private long headFrames;
    private int startUnderruns;
    private int observedUnderruns;
    private int segmentsWritten;
    private boolean writingSegment;
    private int routeType;
    private int routeDeviceId = -1;
    private boolean routeChanged;
    private int onsetFrame = -1;
    private Stamp firstStamp;
    private Stamp lastStamp;
    private Stamp onsetBefore;
    private Stamp onsetAfter;
    private long stampCount;
    private int headPolls;

    private static final class Stamp {
        final long frame;
        final long ns;

        Stamp(long frame, long ns) {
            this.frame = frame;
            this.ns = ns;
        }

        JSONObject json() throws Exception {
            return new JSONObject().put("frame", frame).put("time_mono_ns", ns);
        }
    }

    private static final class Underrun {
        final int delta;
        final long ns;
        final long head;
        final int written;
        final int segments;
        final boolean writerInAccept;

        Underrun(int delta, long ns, long head, int written, int segments, boolean writerInAccept) {
            this.delta = delta;
            this.ns = ns;
            this.head = head;
            this.written = written;
            this.segments = segments;
            this.writerInAccept = writerInAccept;
        }
    }

    public TrackSink(Context context, long startNs) {
        requestNs = startNs;
        audio = context.getSystemService(AudioManager.class);
        int minimum = AudioTrack.getMinBufferSize(RATE, AudioFormat.CHANNEL_OUT_MONO,
                AudioFormat.ENCODING_PCM_16BIT);
        if (minimum <= 0) throw new IllegalStateException("PCM16 AudioTrack unavailable: " + minimum);
        requestedBufferBytes = Math.max(minimum, RATE * FRAME_BYTES / 8);
        track = new AudioTrack.Builder()
                .setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
                .setAudioFormat(new AudioFormat.Builder().setSampleRate(RATE)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT).build())
                .setTransferMode(AudioTrack.MODE_STREAM)
                .setBufferSizeInBytes(requestedBufferBytes)
                .build();
        try {
            if (track.getState() != AudioTrack.STATE_INITIALIZED)
                throw new IllegalStateException("AudioTrack not initialized");
            startThreshold = Math.min(GATE_FRAMES, track.getBufferSizeInFrames());
            if (Build.VERSION.SDK_INT >= 31)
                startThreshold = track.setStartThresholdInFrames(startThreshold);
        } catch (RuntimeException ex) {
            track.release();
            throw ex;
        }
    }

    /** Feed one engine segment. Accepted bytes, including partial writes, are recorded exactly. */
    public void accept(byte[] pcm) throws Exception {
        if (closed || pcm.length == 0 || pcm.length % FRAME_BYTES != 0)
            throw new IllegalArgumentException("Expected non-empty aligned PCM16");
        synchronized (this) {
            if (firstPcmNs == 0) {
                firstPcmNs = System.nanoTime();
                int desired = Math.min(startThreshold, pcm.length / FRAME_BYTES);
                if (Build.VERSION.SDK_INT >= 31)
                    startThreshold = track.setStartThresholdInFrames(desired);
                else
                    startThreshold = desired;
            }
            writingSegment = true;
        }
        long deadline = System.nanoTime() + frameNs(pcm.length / FRAME_BYTES) + 5_000 * NS_MS;
        try {
            int offset = 0;
            while (offset < pcm.length) {
                int count = Math.min(writeBuffer.capacity(), pcm.length - offset);
                if (playNs == 0) count = Math.min(count, (startThreshold - framesWritten) * FRAME_BYTES);
                writeBuffer.clear();
                writeBuffer.put(pcm, offset, count);
                writeBuffer.flip();
                int accepted;
                synchronized (this) {
                    accepted = track.write(writeBuffer, count, AudioTrack.WRITE_NON_BLOCKING);
                    if (accepted < 0 || accepted > count || accepted % FRAME_BYTES != 0)
                        throw new IllegalStateException("AudioTrack write returned " + accepted);
                    if (accepted > 0) {
                        lastWriteNs = System.nanoTime();
                        if (firstWriteNs == 0) firstWriteNs = lastWriteNs;
                        findOnset(pcm, offset, accepted);
                        submitted.write(pcm, offset, accepted);
                        framesWritten += accepted / FRAME_BYTES;
                        if (playNs == 0 && framesWritten >= startThreshold) startPlayback();
                    }
                }
                offset += accepted;
                if (System.nanoTime() > deadline && offset < pcm.length)
                    throw new IllegalStateException("AudioTrack did not consume PCM before write deadline");
                if (accepted == 0) Thread.sleep(2);
            }
            synchronized (this) { segmentsWritten++; }
        } finally {
            synchronized (this) { writingSegment = false; }
        }
    }

    private void findOnset(byte[] b, int offset, int count) {
        if (onsetFrame >= 0) return;
        for (int i = 0; i < count; i += FRAME_BYTES) {
            short value = (short) ((b[offset + i] & 0xff) | ((b[offset + i + 1] & 0xff) << 8));
            if (Math.abs((int) value) >= ONSET_ABS_SAMPLE) {
                onsetFrame = framesWritten + i / FRAME_BYTES;
                rememberOnsetAnchor(lastStamp);
                return;
            }
        }
    }

    private void startPlayback() {
        startUnderruns = track.getUnderrunCount();
        observedUnderruns = startUnderruns;
        playNs = System.nanoTime();
        track.play();
        observing = true;
        sampler = new Thread(() -> {
            while (observing) {
                observe();
                try { Thread.sleep(5); }
                catch (InterruptedException ignored) { break; }
            }
        }, "p13-audio-clock");
        sampler.start();
    }

    private synchronized void observe() {
        if (closed || playNs == 0) return;
        long now = System.nanoTime();
        headFrames = Math.max(headFrames, Integer.toUnsignedLong(track.getPlaybackHeadPosition()));
        headPolls++;
        AudioDeviceInfo route = track.getRoutedDevice();
        if (route != null) {
            if (routeDeviceId != -1 && routeDeviceId != route.getId()) routeChanged = true;
            routeType = route.getType();
            routeDeviceId = route.getId();
        }
        int count = track.getUnderrunCount();
        if (count > observedUnderruns) {
            underruns.add(new Underrun(count - observedUnderruns, now, headFrames,
                    framesWritten, segmentsWritten, writingSegment));
            observedUnderruns = count;
        }
        if (track.getTimestamp(sample)) {
            long f = sample.framePosition & 0xffffffffL;
            long t = sample.nanoTime;
            if (f > 0 && f <= framesWritten && t >= playNs - 5 * NS_MS && t <= now + 300 * NS_MS &&
                    (lastStamp == null || (f > lastStamp.frame && t > lastStamp.ns))) {
                Stamp stamp = new Stamp(f, t);
                if (firstStamp == null) firstStamp = stamp;
                lastStamp = stamp;
                rememberOnsetAnchor(stamp);
                stampCount++;
            }
        }
    }

    private void rememberOnsetAnchor(Stamp stamp) {
        if (stamp == null || onsetFrame < 0 || Math.abs(stamp.frame - onsetFrame) > ONSET_ANCHOR_FRAMES)
            return;
        if (stamp.frame <= onsetFrame) onsetBefore = stamp;
        else if (onsetAfter == null) onsetAfter = stamp;
    }

    private Stamp onsetAnchor(int expectedFrames) {
        if (routeChanged) return null;
        Stamp best = null;
        for (Stamp candidate : new Stamp[]{onsetBefore, onsetAfter}) {
            long time = estimate(candidate, onsetFrame);
            if (time == 0) continue;
            long loFrame = Math.min(candidate.frame, onsetFrame);
            long hiFrame = Math.max(candidate.frame, onsetFrame);
            long loTime = Math.min(time, candidate.ns);
            long hiTime = Math.max(time, candidate.ns);
            boolean crossesGap = false;
            if (loFrame != hiFrame) {
                for (Underrun event : underruns) {
                    if (event.written >= expectedFrames) continue;
                    // Use the queue boundary and playback head as well as the counter poll time.
                    if ((event.written >= loFrame && event.written <= hiFrame) ||
                            (event.head >= loFrame && event.head <= hiFrame) ||
                            (event.ns >= loTime && event.ns <= hiTime + 10 * NS_MS)) {
                        crossesGap = true;
                        break;
                    }
                }
            }
            if (!crossesGap && (best == null ||
                    Math.abs(candidate.frame - onsetFrame) < Math.abs(best.frame - onsetFrame))) best = candidate;
        }
        return best;
    }

    private long estimate(Stamp stamp, long frame) {
        if (stamp == null || Math.abs(frame - stamp.frame) > EDGE_ANCHOR_FRAMES) return 0;
        long t = stamp.ns + frameNs(frame - stamp.frame);
        return t >= playNs - 5 * NS_MS ? t : 0;
    }

    private static long frameNs(long frames) { return frames * 1_000_000_000L / RATE; }
    private double ms(long ns) { return (ns - requestNs) / 1_000_000.0; }
    private Object timeOrNull(long ns) { return ns != 0 ? ms(ns) : JSONObject.NULL; }

    /** Wait for the playback head and, if available, the final audio presentation time. */
    public JSONObject finish(int expectedFrames) throws Exception {
        if (expectedFrames <= 0 || framesWritten != expectedFrames || playNs == 0)
            throw new IllegalStateException("Expected " + expectedFrames + " frames, accepted " + framesWritten);
        long drainStart = System.nanoTime();
        long deadline = drainStart + frameNs(Math.max(0, expectedFrames - playedFrames())) + 3_000 * NS_MS;
        long firstHeadEos = 0;
        while (System.nanoTime() < deadline) {
            observe();
            long now = System.nanoTime();
            synchronized (this) {
                if (headFrames >= expectedFrames) {
                    if (firstHeadEos == 0) firstHeadEos = now;
                    long last = estimate(lastStamp, expectedFrames - 1L);
                    if (last != 0 && now >= last) break;
                    if (last == 0 && now >= firstHeadEos + 300 * NS_MS) break;
                }
            }
            Thread.sleep(5);
        }
        stopSampler();
        synchronized (this) {
            if (headFrames < expectedFrames)
                throw new IllegalStateException("AudioTrack drain timed out at " + headFrames +
                        " / " + expectedFrames);
            long now = System.nanoTime();
            int interior = 0;
            JSONArray events = new JSONArray();
            long firstInteriorNs = Long.MAX_VALUE;
            for (Underrun e : underruns) {
                boolean beforeEnd = e.written < expectedFrames;
                if (beforeEnd) {
                    interior += e.delta;
                    firstInteriorNs = Math.min(firstInteriorNs, e.ns);
                }
                events.put(new JSONObject().put("delta", e.delta).put("at_ms", ms(e.ns))
                        .put("played_frames", e.head).put("written_frames", e.written)
                        .put("completed_segment_writes", e.segments).put("in_segment_write", e.writerInAccept)
                        .put("before_final_write", beforeEnd));
            }
            long first = estimate(firstStamp, 0);
            if (routeChanged || (firstStamp != null && firstInteriorNs <= firstStamp.ns)) first = 0;
            long last = routeChanged ? 0 : estimate(lastStamp, expectedFrames - 1L);
            if (last > now || (first != 0 && last != 0 && last < first)) last = 0;
            Stamp anchor = onsetAnchor(expectedFrames);
            long onset = estimate(anchor, onsetFrame);
            return new JSONObject()
                    .put("first_pcm_ms", timeOrNull(firstPcmNs)).put("first_write_ms", timeOrNull(firstWriteNs))
                    .put("last_write_ms", timeOrNull(lastWriteNs)).put("first_play_ms", timeOrNull(playNs))
                    .put("first_present_ms", timeOrNull(first)).put("last_present_ms", timeOrNull(last))
                    .put("onset_present_ms", timeOrNull(onset)).put("onset_frame_1pct", onsetFrame)
                    .put("onset_timestamp", anchor == null ? JSONObject.NULL : anchor.json())
                    .put("timestamp_valid", first != 0 && last != 0).put("timestamp_count", stampCount)
                    .put("first_timestamp", firstStamp == null ? JSONObject.NULL : firstStamp.json())
                    .put("last_timestamp", lastStamp == null ? JSONObject.NULL : lastStamp.json())
                    .put("request_start_mono_ns", requestNs).put("head_eos_observed_ms", timeOrNull(firstHeadEos))
                    .put("underruns_during_content", interior)
                    .put("underruns_including_end", observedUnderruns - startUnderruns)
                    .put("underruns_after_final_write", observedUnderruns - startUnderruns - interior)
                    .put("underrun_events", events).put("frames_written", framesWritten)
                    .put("frames_played", headFrames).put("head_polls", headPolls)
                    .put("route_type", routeType).put("route_changed", routeChanged)
                    .put("route_device_id", routeDeviceId)
                    .put("stream_volume", audio.getStreamVolume(AudioManager.STREAM_MUSIC))
                    .put("max_stream_volume", audio.getStreamMaxVolume(AudioManager.STREAM_MUSIC))
                    .put("stream_muted", audio.isStreamMute(AudioManager.STREAM_MUSIC))
                    .put("buffer_capacity_frames", track.getBufferCapacityInFrames())
                    .put("buffer_size_frames", track.getBufferSizeInFrames())
                    .put("requested_buffer_bytes", requestedBufferBytes)
                    .put("start_threshold_frames", startThreshold);
        }
    }

    private synchronized long playedFrames() { return headFrames; }

    public synchronized byte[] submittedPcm() { return submitted.toByteArray(); }

    private void stopSampler() {
        observing = false;
        Thread thread = sampler;
        if (thread == null) return;
        thread.interrupt();
        boolean interrupted = false;
        for (;;) {
            try { thread.join(); break; }
            catch (InterruptedException ex) { interrupted = true; }
        }
        sampler = null;
        if (interrupted) Thread.currentThread().interrupt();
    }

    @Override public void close() {
        stopSampler();
        synchronized (this) {
            if (closed) return;
            closed = true;
            try {
                if (track.getPlayState() != AudioTrack.PLAYSTATE_STOPPED) track.stop();
            } finally { track.release(); }
        }
    }
}
