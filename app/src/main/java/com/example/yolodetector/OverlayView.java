package com.example.yolodetector;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.util.AttributeSet;
import android.view.View;

import androidx.annotation.Nullable;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public class OverlayView extends View {

    private final Paint boxPaint = new Paint();
    private final Paint textPaint = new Paint();
    private List<MainActivity.Detection> detections = new ArrayList<>();

    public OverlayView(Context context, @Nullable AttributeSet attrs) {
        super(context, attrs);
        boxPaint.setColor(Color.GREEN);
        boxPaint.setStyle(Paint.Style.STROKE);
        boxPaint.setStrokeWidth(6f);

        textPaint.setColor(Color.WHITE);
        textPaint.setTextSize(40f);
        textPaint.setStyle(Paint.Style.FILL);
        textPaint.setShadowLayer(6f, 0f, 0f, Color.BLACK);
    }

    public void setDetections(List<MainActivity.Detection> detections) {
        this.detections = detections;
        invalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        for (MainActivity.Detection d : detections) {
            RectF r = d.box;
            canvas.drawRect(r, boxPaint);
            String label = String.format(Locale.US, "%s %.2f", d.label, d.score);
            float textX = Math.max(r.left, 8f);
            float textY = Math.max(r.top - 10f, 40f);
            canvas.drawText(label, textX, textY, textPaint);
        }
    }
}
