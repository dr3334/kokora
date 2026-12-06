package kokoro.listen;

import android.app.Activity;
import android.media.AudioManager;
import android.os.Bundle;
import android.view.Gravity;
import android.view.WindowManager;
import android.widget.TextView;

public final class Player extends Activity {
    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        setVolumeControlStream(AudioManager.STREAM_MUSIC);
        TextView text = new TextView(this);
        text.setGravity(Gravity.CENTER);
        text.setTextSize(22);
        text.setText("Kokoro NP7\n正在生成并播放");
        setContentView(text);
    }
}
