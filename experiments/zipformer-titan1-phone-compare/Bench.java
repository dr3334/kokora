import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** Reuses the installed QwenASR Demo's Sherpa recognizer without opening the app. */
public final class Bench {
    static final int RATE=16000, CHUNK=1600;
    static final float[] TAIL=new float[4800];
    static final String PREFIX="com.k2fsa.sherpa.mnn.";

    static Class<?> type(String name) throws Exception {
        return Class.forName(PREFIX+name);
    }
    static Object make(String name) throws Exception {
        return type(name).getDeclaredConstructor().newInstance();
    }
    static void set(Object obj,String name,Class<?> type,Object value) throws Exception {
        obj.getClass().getMethod(name,type).invoke(obj,value);
    }
    static final class Sherpa implements AutoCloseable {
        final Object recognizer;
        final Method newStream,ready,decode,accept,finish,result,text,releaseStream,releaseRecognizer;
        Sherpa(String[] args,int threads) throws Exception {
            Object model=make("OnlineModelConfig"), cfg=make("OnlineRecognizerConfig"), feat=make("FeatureConfig");
            Class<?> transducer=type("OnlineTransducerModelConfig");
            set(model,"setTransducer",transducer,transducer.getConstructor(
                String.class,String.class,String.class).newInstance(args[0],args[1],args[2]));
            set(model,"setModelType",String.class,"zipformer");
            set(model,"setTokens",String.class,args[3]);
            set(model,"setNumThreads",int.class,threads);
            set(model,"setProvider",String.class,"cpu");
            set(model,"setDebug",boolean.class,false);
            set(feat,"setSampleRate",int.class,RATE);
            set(feat,"setFeatureDim",int.class,80);
            set(cfg,"setFeatConfig",feat.getClass(),feat);
            set(cfg,"setModelConfig",model.getClass(),model);
            set(cfg,"setEnableEndpoint",boolean.class,false);
            set(cfg,"setDecodingMethod",String.class,"greedy_search");
            Class<?> r=type("OnlineRecognizer"), s=type("OnlineStream");
            newStream=r.getMethod("createStream",String.class);
            ready=r.getMethod("isReady",s); decode=r.getMethod("decode",s);
            result=r.getMethod("getResult",s); text=type("OnlineRecognizerResult").getMethod("getText");
            accept=s.getMethod("acceptWaveform",float[].class,int.class); finish=s.getMethod("inputFinished");
            releaseStream=s.getMethod("release"); releaseRecognizer=r.getMethod("release");
            recognizer=r.getConstructor(Class.forName("android.content.res.AssetManager"),cfg.getClass())
                .newInstance(null,cfg);
        }
        void run(Wave w,String kind,int index) throws Exception {
            long start=System.nanoTime();
            Object s=newStream.invoke(recognizer,"");
            int steps=0;
            String hyp;
            try {
                for (float[] chunk:w.chunks) {
                    accept.invoke(s,chunk,RATE);
                    while ((Boolean)ready.invoke(recognizer,s)) { decode.invoke(recognizer,s); ++steps; }
                }
                accept.invoke(s,TAIL,RATE);
                finish.invoke(s);
                while ((Boolean)ready.invoke(recognizer,s)) { decode.invoke(recognizer,s); ++steps; }
                hyp=(String)text.invoke(result.invoke(recognizer,s));
            } finally { releaseStream.invoke(s); }
            double ms=(System.nanoTime()-start)/1e6;
            if (steps==0) throw new IllegalStateException("No decode steps for "+w.name);
            System.out.printf(Locale.ROOT,
                "{\"kind\":\"%s\",\"round\":%d,\"wav\":%s,\"samples\":%d,\"steps\":%d,\"ms\":%.6f,\"text\":%s}%n",
                kind,index,quote(w.name),w.samples,steps,ms,quote(hyp));
            System.out.flush();
        }
        public void close() throws Exception { releaseRecognizer.invoke(recognizer); }
    }
    static final class Wave {
        final String name;
        final int samples;
        final List<float[]> chunks=new ArrayList<>();
        Wave(String name) throws Exception {
            this.name=name;
            byte[] w=Files.readAllBytes(Paths.get(name));
            if (w.length<12 || !tag(w,0,"RIFF") || !tag(w,8,"WAVE")) throw new IllegalArgumentException(name);
            boolean format=false;
            int start=-1,size=0;
            for (int i=12;i<=w.length-8;) {
                int n=le(w,i+4,4), d=i+8;
                if (n<0 || n>w.length-d) throw new IllegalArgumentException("Short WAV "+name);
                if (tag(w,i,"fmt ") && n>=16) format=le(w,d,2)==1 && le(w,d+2,2)==1 &&
                    le(w,d+4,4)==RATE && le(w,d+14,2)==16;
                if (tag(w,i,"data")) { start=d; size=n; }
                i=d+n+(n&1);
            }
            if (!format || start<0 || size<2 || (size&1)!=0)
                throw new IllegalArgumentException("Expected 16 kHz PCM16 mono "+name);
            samples=size/2;
            for (int s=0;s<samples;s+=CHUNK) {
                float[] f=new float[Math.min(CHUNK,samples-s)];
                for (int i=0;i<f.length;i++) f[i]=(short)le(w,start+2*(s+i),2)/32768.0f;
                chunks.add(f);
            }
        }
    }
    static int le(byte[] b,int p,int n) {
        int x=0;
        for(int i=0;i<n;i++) x|=(b[p+i]&255)<<(8*i);
        return x;
    }
    static boolean tag(byte[] b,int at,String s) {
        for(int i=0;i<s.length();i++) if (b[at+i]!=s.charAt(i)) return false;
        return true;
    }
    static String quote(String s) {
        StringBuilder b=new StringBuilder("\"");
        for(int i=0;i<s.length();i++) {
            char c=s.charAt(i);
            if(c=='"' || c=='\\') b.append('\\').append(c);
            else if(c<32) b.append(String.format(Locale.ROOT,"\\u%04x",(int)c));
            else b.append(c);
        }
        return b.append('"').toString();
    }
    static long memory(String file,String field) {
        try {
            for(String line:Files.readAllLines(Paths.get(file),StandardCharsets.US_ASCII))
                if(line.startsWith(field+":")) return Long.parseLong(line.split("\\s+")[1]);
        } catch (Exception ignored) {} // Android may restrict smaps; report unavailable.
        return -1;
    }
    public static void main(String[] args) throws Exception {
        if(args.length!=7) throw new IllegalArgumentException("encoder decoder joiner tokens wav-list threads warmups");
        int threads=Integer.parseInt(args[5]), warmups=Integer.parseInt(args[6]);
        if(threads<1 || warmups<0) throw new IllegalArgumentException("Invalid run settings");
        List<Wave> waves=new ArrayList<>();
        for(String f:Files.readAllLines(Paths.get(args[4]),StandardCharsets.UTF_8)) waves.add(new Wave(f));
        if(waves.isEmpty()) throw new IllegalArgumentException("Empty WAV list");
        long start=System.nanoTime();
        try (Sherpa asr=new Sherpa(args,threads)) {
            System.out.printf(Locale.ROOT,
                "{\"kind\":\"load\",\"ms\":%.6f,\"threads\":%d,\"provider\":\"cpu\",\"mode\":\"fast\",\"version\":\"qwen-asr-demo-sherpa-mnn\"}%n",
                (System.nanoTime()-start)/1e6,threads);
            for(int i=0;i<warmups;i++) asr.run(waves.get(i%waves.size()),"warmup",i);
            for(Wave w:waves) asr.run(w,"wav",0);
            System.out.printf(Locale.ROOT,"{\"kind\":\"memory\",\"peak_rss_kib\":%d,\"end_pss_kib\":%d}%n",
                memory("/proc/self/status","VmHWM"),memory("/proc/self/smaps_rollup","Pss"));
        }
    }
}
