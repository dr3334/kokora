package kokoro.p13;

import android.app.Activity;
import android.app.Instrumentation;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.os.Bundle;
import android.os.IBinder;
import android.os.SystemClock;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;
import org.json.JSONObject;

public final class Bench extends Instrumentation {
    private Bundle args;
    private static native String probeVendor();
    @Override public void onCreate(Bundle arguments) {
        super.onCreate(arguments);
        args=arguments;
        start();
    }
    @Override public void onStart() {
        final Bundle result=new Bundle();
        int code=Activity.RESULT_OK;
        try {
            if("1".equals(args.getString("probe"))) {
                System.loadLibrary("p13probe");
                status("p13_probe",probeVendor());
            } else {
                pair();
            }
        } catch(Throwable err) {
            code=Activity.RESULT_CANCELED;
            result.putString("p13_error",android.util.Log.getStackTraceString(err));
        }
        finish(code,result);
    }

    private void pair() throws Exception {
        final Context context=getTargetContext();
        final int port=Integer.parseInt(args.getString("port"));
        final String token=args.getString("token");
        final String fixture=args.getString("fixture");
        final boolean fallback="1".equals(args.getString("expect_fallback"));
        final Intent show=new Intent(context,BenchActivity.class).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        final Activity activity=startActivitySync(show);
        // Activity visibility is a precondition; release/finish does not stop existing app audio.
        waitForIdleSync();
        ArrayBlockingQueue<TtsService.Local> binder=new ArrayBlockingQueue<>(1);
        ServiceConnection conn=new ServiceConnection() {
            @Override public void onServiceConnected(ComponentName name,IBinder bound) {
                binder.offer((TtsService.Local)bound);
            }
            @Override public void onServiceDisconnected(ComponentName name) { }
        };
        boolean bound=false;
        try {
            final long prebindUptime=SystemClock.uptimeMillis()-android.os.Process.getStartUptimeMillis();
            final long first=System.nanoTime();
            bound=context.bindService(new Intent(context,TtsService.class),conn,Context.BIND_AUTO_CREATE);
            if(!bound) throw new IllegalStateException("Could not bind P13 experimental service");
            TtsService.Local service=binder.poll(5,TimeUnit.SECONDS);
            if(service==null) throw new IllegalStateException("Service bind timed out");
            final double bindMs=(System.nanoTime()-first)/1e6;
            JSONObject cold=service.speak(port,token,fixture,"cold",first).get(40,TimeUnit.SECONDS);
            check(cold,true,fallback);
            cold.put("binding_ms",bindMs).put("prebind_app_uptime_ms",prebindUptime);
            status("p13_json",cold.toString());
            JSONObject warm=service.speak(port,token,fixture,"resident",System.nanoTime()).get(40,TimeUnit.SECONDS);
            check(warm,false,fallback);
            status("p13_json",warm.toString());
        } finally {
            if(bound) context.unbindService(conn);
            runOnMainSync(activity::finish);
        }
    }

    private static void check(JSONObject sample,boolean cold,boolean fallback) throws Exception {
        JSONObject n=sample.getJSONObject("native");
        if(n.getBoolean("session_created")!=cold || n.getBoolean("fallback")!=fallback ||
           !n.getString("backend").equals(fallback?"onnx":"ort_mmap"))
            throw new IllegalStateException("Requested lifecycle or backend was not used: "+n);
    }

    private void status(String key,String text) {
        Bundle b=new Bundle();
        b.putString(key,text);
        sendStatus(0,b);
    }
}
