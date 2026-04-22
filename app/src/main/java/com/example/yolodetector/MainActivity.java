package com.example.yolodetector;

import android.Manifest;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.ImageFormat;
import android.graphics.Matrix;
import android.graphics.RectF;
import android.graphics.YuvImage;
import android.media.Image;
import android.os.Bundle;
import android.util.Log;
import android.util.Size;
import android.widget.TextView;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;
import androidx.camera.core.Preview;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.content.ContextCompat;

import com.google.common.util.concurrent.ListenableFuture;

import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.Tensor;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.lang.reflect.Method;

/**
 * Real-time YOLOv8-style detection with TensorFlow Lite.
 *
 * <p>Common past issues fixed here:
 * <ul>
 *   <li>{@code float[][][]} output buffers are unreliable on some devices — use flat {@code float[]}.
 *   <li>Output may be {@code [1,8400,84]} vs {@code [1,84,8400]} — transpose to NCHW before parsing.
 *   <li>Training uses letterbox + pad 114 — match that in preprocessing, then map boxes back.
 *   <li>Input may be NHWC {@code [1,H,W,3]} or NCHW {@code [1,3,H,W]} — handle both.
 *   <li>Overlay coords must match {@link PreviewView.ScaleType#FIT_CENTER} scaling.
 * </ul>
 */
public class MainActivity extends AppCompatActivity {

    private static final String TAG = "YoloTflite";

    /** Class score threshold; 0.3f is a good default. Raise to 0.5f for fewer false positives. */
    private static final float SCORE_THRESHOLD = 0.3f;
    private static final float NMS_THRESHOLD = 0.45f;
    private static final int MAX_DETECTIONS = 50;

    private static final int LOG_EVERY_N_FRAMES = 45;

    private PreviewView previewView;
    private OverlayView overlayView;
    private TextView tvStatus;
    private ExecutorService cameraExecutor;
    private Interpreter tflite;
    private List<String> labels = new ArrayList<>();
    private int modelInputWidth = 640;
    private int modelInputHeight = 640;
    /** True if TFLite input is [1, 3, H, W], false if [1, H, W, 3]. */
    private boolean inputIsNchw = false;
    /** Quantized models often expect UINT8/INT8 image input, not float32. */
    private DataType inputDataType = DataType.FLOAT32;

    private float letterboxScale = 1f;
    private float letterboxPadX = 0f;
    private float letterboxPadY = 0f;
    private int[] lastOutputShape = new int[] {1, 84, 8400};

    private long lastFpsTimestamp = 0L;
    private int frameCounter = 0;
    private int analyzeFrameIndex = 0;
    private float lastFrameMaxScore = 0f;
    private boolean loggedFirstInference = false;
    /**
     * Ultralytics YOLOv8 raw exports often use cx,cy,w,h in pixels on the letterboxed input (e.g. 0..640).
     * Some graphs use normalized 0..1. Detect once from output magnitudes.
     */
    private Boolean boxCoordsArePixels = null;

    private final ActivityResultLauncher<String> cameraPermissionLauncher =
            registerForActivityResult(new ActivityResultContracts.RequestPermission(), granted -> {
                if (granted) startCamera();
                else tvStatus.setText("Camera permission denied");
            });

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        previewView = findViewById(R.id.previewView);
        previewView.setScaleType(PreviewView.ScaleType.FIT_CENTER);
        overlayView = findViewById(R.id.overlayView);
        tvStatus = findViewById(R.id.tvStatus);
        cameraExecutor = Executors.newSingleThreadExecutor();

        try {
            ByteBuffer modelBuffer = loadModelFile("model.tflite");
            Log.d(TAG, "Loaded model.tflite from assets, bytes=" + modelBuffer.capacity());

            Interpreter.Options opts = new Interpreter.Options();
            opts.setNumThreads(4);
            opts.setUseXNNPACK(true);
            tflite = new Interpreter(modelBuffer, opts);

            labels = loadLabels("labels.txt");
            Log.d(TAG, "Loaded labels.txt, count=" + labels.size());

            int[] inShape = tflite.getInputTensor(0).shape();
            Log.d(TAG, "Input tensor shape=" + shapeToString(inShape));
            parseInputShape(inShape);

            Tensor inTensor = tflite.getInputTensor(0);
            inputDataType = inTensor.dataType();
            Log.d(TAG, "Input dtype=" + inputDataType + " numBytes=" + inTensor.numBytes());

            int outCnt = tflite.getOutputTensorCount();
            for (int oi = 0; oi < outCnt; oi++) {
                Tensor ot = tflite.getOutputTensor(oi);
                Log.d(TAG, "Output[" + oi + "] shape=" + shapeToString(ot.shape())
                        + " dtype=" + ot.dataType() + " bytes=" + ot.numBytes());
            }

            String statusBase = "Model OK " + modelInputWidth + "x" + modelInputHeight;
            int[] outShape0 = tflite.getOutputTensor(0).shape();
            int modelNumClasses = yoloHeadClassCountFromShape(outShape0);
            if (modelNumClasses > 0 && labels.size() != modelNumClasses) {
                Log.e(TAG, "labels.txt lines=" + labels.size() + " but output implies " + modelNumClasses + " classes");
                tvStatus.setText(statusBase + " — labels " + labels.size() + " ≠ model " + modelNumClasses);
            } else if (modelNumClasses == 80) {
                tvStatus.setText(statusBase + " — COCO has no pen class");
            } else {
                tvStatus.setText(statusBase);
            }
        } catch (Exception e) {
            Log.e(TAG, "Model / labels load failed", e);
            tvStatus.setText("Model load error: " + e.getMessage());
            return;
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED) {
            startCamera();
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA);
        }
    }

    private static String shapeToString(int[] s) {
        StringBuilder b = new StringBuilder("[");
        for (int i = 0; i < s.length; i++) {
            if (i > 0) b.append(", ");
            b.append(s[i]);
        }
        b.append("]");
        return b.toString();
    }

    /**
     * For YOLOv8 TFLite outputs shaped [1, 4+nc, numPred] or [1, numPred, 4+nc], returns {@code nc}.
     * Returns -1 if shape is unusable (unknown dims, ambiguous, or nc <= 0).
     */
    private static int yoloHeadClassCountFromShape(int[] shape) {
        if (shape == null || shape.length != 3) {
            return -1;
        }
        int d1 = shape[1];
        int d2 = shape[2];
        if (d1 <= 0 || d2 <= 0) {
            return -1;
        }
        int numCh;
        if (d1 < d2) {
            numCh = d1;
        } else if (d2 < d1) {
            numCh = d2;
        } else {
            return -1;
        }
        int nc = numCh - 4;
        return nc > 0 ? nc : -1;
    }

    /**
     * Supports [1,H,W,3] (NHWC) or [1,3,H,W] (NCHW).
     */
    private void parseInputShape(int[] shape) {
        if (shape == null || shape.length != 4) {
            throw new IllegalStateException("Expected 4D input, got " + shapeToString(shape));
        }
        if (shape[1] == 3 && shape[2] > 3 && shape[3] > 3) {
            inputIsNchw = true;
            modelInputHeight = shape[2];
            modelInputWidth = shape[3];
        } else {
            inputIsNchw = false;
            modelInputHeight = shape[1];
            modelInputWidth = shape[2];
            if (shape[3] != 3) {
                Log.w(TAG, "Unexpected NHWC last dim=" + shape[3] + ", expected 3");
            }
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (cameraExecutor != null) cameraExecutor.shutdown();
        if (tflite != null) tflite.close();
    }

    private void startCamera() {
        ListenableFuture<ProcessCameraProvider> cameraProviderFuture =
                ProcessCameraProvider.getInstance(this);

        cameraProviderFuture.addListener(() -> {
            try {
                ProcessCameraProvider cameraProvider = cameraProviderFuture.get();

                Preview preview = new Preview.Builder().build();
                preview.setSurfaceProvider(previewView.getSurfaceProvider());

                ImageAnalysis imageAnalysis = new ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .setTargetResolution(new Size(1280, 720))
                        // YUV→NV21→JPEG→Bitmap is wrong on many devices (stride). RGBA is one packed plane.
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                        .build();

                imageAnalysis.setAnalyzer(cameraExecutor, this::analyzeImage);

                CameraSelector cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA;

                cameraProvider.unbindAll();
                cameraProvider.bindToLifecycle(
                        this, cameraSelector, preview, imageAnalysis
                );
                Log.d(TAG, "Camera bound (preview + analysis)");
            } catch (Exception e) {
                Log.e(TAG, "Camera start failed", e);
                tvStatus.setText("Camera start error: " + e.getMessage());
            }
        }, ContextCompat.getMainExecutor(this));
    }

    private void analyzeImage(@NonNull ImageProxy imageProxy) {
        try {
            Bitmap bitmap = imageProxyToBitmap(imageProxy);
            if (bitmap == null) {
                Log.w(TAG, "imageProxyToBitmap returned null");
                return;
            }

            bitmap = rotateBitmap(bitmap, imageProxy.getImageInfo().getRotationDegrees());

            ByteBuffer input = preprocessLetterbox(bitmap, modelInputWidth, modelInputHeight);
            float[] outFlat = runInferenceFlat(input);

            if (!loggedFirstInference) {
                loggedFirstInference = true;
                Log.d(TAG, "First inference OK; normalized output shape=" + shapeToString(lastOutputShape));
            }

            final int bw = bitmap.getWidth();
            final int bh = bitmap.getHeight();
            List<Detection> detections = postProcessDetections(outFlat, bw, bh);

            analyzeFrameIndex++;
            if (analyzeFrameIndex % LOG_EVERY_N_FRAMES == 0) {
                Log.d(TAG, String.format(Locale.US,
                        "frame=%d detections=%d maxScore=%.3f thr=%.2f",
                        analyzeFrameIndex, detections.size(), lastFrameMaxScore, SCORE_THRESHOLD));
                if (!detections.isEmpty()) {
                    Detection d0 = detections.get(0);
                    Log.d(TAG, " top: " + d0.label + " score=" + String.format(Locale.US, "%.2f", d0.score));
                }
            }

            final List<Detection> detCopy = new ArrayList<>(detections);
            runOnUiThread(() -> {
                mapDetectionsToOverlay(detCopy, bw, bh);
                overlayView.setDetections(detCopy);
                updateFpsAndStatus(detCopy.size());
            });
        } catch (Exception e) {
            Log.e(TAG, "analyzeImage failed", e);
            runOnUiThread(() -> tvStatus.setText("Inference error: " + e.getMessage()));
        } finally {
            imageProxy.close();
        }
    }

    private void updateFpsAndStatus(int detectionCount) {
        frameCounter++;
        long now = System.currentTimeMillis();
        if (lastFpsTimestamp == 0L) {
            lastFpsTimestamp = now;
            return;
        }
        long delta = now - lastFpsTimestamp;
        if (delta >= 1000) {
            float fps = (frameCounter * 1000f) / delta;
            tvStatus.setText(String.format(
                    Locale.US,
                    "FPS: %.1f  Det: %d  Max: %.2f  thr: %.2f",
                    fps,
                    detectionCount,
                    lastFrameMaxScore,
                    SCORE_THRESHOLD
            ));
            frameCounter = 0;
            lastFpsTimestamp = now;
        }
    }

    private ByteBuffer loadModelFile(String assetFileName) throws IOException {
        try (InputStream inputStream = getAssets().open(assetFileName)) {
            byte[] modelBytes = readAllBytes(inputStream);
            ByteBuffer buffer = ByteBuffer.allocateDirect(modelBytes.length);
            buffer.order(ByteOrder.nativeOrder());
            buffer.put(modelBytes);
            buffer.rewind();
            return buffer;
        }
    }

    private List<String> loadLabels(String assetFileName) throws IOException {
        try (InputStream is = getAssets().open(assetFileName)) {
            byte[] bytes = readAllBytes(is);
            String content = new String(bytes, StandardCharsets.UTF_8);
            String[] lines = content.split("\\r?\\n");
            List<String> result = new ArrayList<>();
            for (String line : lines) {
                String trimmed = line.trim();
                if (!trimmed.isEmpty()) result.add(trimmed);
            }
            if (result.isEmpty()) {
                throw new IOException("labels.txt has no class names");
            }
            return result;
        }
    }

    private byte[] readAllBytes(InputStream inputStream) throws IOException {
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        byte[] buffer = new byte[8192];
        int read;
        while ((read = inputStream.read(buffer)) != -1) {
            baos.write(buffer, 0, read);
        }
        return baos.toByteArray();
    }

    /**
     * Letterbox to model size, pad 114 (Ultralytics). Float models: RGB /255.
     * UINT8/INT8 models: quantize per tensor scale/zero-point (falls back to raw 0–255 bytes).
     */
    private ByteBuffer preprocessLetterbox(Bitmap src, int dstWidth, int dstHeight) {
        int sw = src.getWidth();
        int sh = src.getHeight();
        float scale = Math.min(dstWidth / (float) sw, dstHeight / (float) sh);
        int nw = Math.round(sw * scale);
        int nh = Math.round(sh * scale);
        int padX = Math.round((dstWidth - nw) / 2f);
        int padY = Math.round((dstHeight - nh) / 2f);

        letterboxScale = scale;
        letterboxPadX = padX;
        letterboxPadY = padY;

        Bitmap scaled = Bitmap.createScaledBitmap(src, nw, nh, true);
        Bitmap padded = Bitmap.createBitmap(dstWidth, dstHeight, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(padded);
        canvas.drawRGB(114, 114, 114);
        canvas.drawBitmap(scaled, padX, padY, null);
        if (scaled != src) scaled.recycle();

        int count = dstWidth * dstHeight;
        int[] pixels = new int[count];
        padded.getPixels(pixels, 0, dstWidth, 0, 0, dstWidth, dstHeight);
        padded.recycle();

        Tensor inTensor = tflite.getInputTensor(0);
        int expectedBytes = inTensor.numBytes();
        DataType dtype = inputDataType;

        if (dtype == DataType.FLOAT32) {
            ByteBuffer input = ByteBuffer.allocateDirect(4 * count * 3);
            input.order(ByteOrder.nativeOrder());
            if (inputIsNchw) {
                for (int i = 0; i < count; i++) {
                    int p = pixels[i];
                    input.putFloat(((p >> 16) & 0xFF) / 255f);
                }
                for (int i = 0; i < count; i++) {
                    int p = pixels[i];
                    input.putFloat(((p >> 8) & 0xFF) / 255f);
                }
                for (int i = 0; i < count; i++) {
                    int p = pixels[i];
                    input.putFloat((p & 0xFF) / 255f);
                }
            } else {
                for (int pixel : pixels) {
                    input.putFloat(((pixel >> 16) & 0xFF) / 255f);
                    input.putFloat(((pixel >> 8) & 0xFF) / 255f);
                    input.putFloat((pixel & 0xFF) / 255f);
                }
            }
            input.rewind();
            return input;
        }

        ByteBuffer input = ByteBuffer.allocateDirect(expectedBytes > 0 ? expectedBytes : count * 3);
        float qScale = tensorQuantScale(inTensor);
        int qZp = tensorQuantZeroPoint(inTensor);
        if (qScale == 0f) {
            qScale = 1f / 255f;
            qZp = 0;
        }
        if (inputIsNchw) {
            for (int i = 0; i < count; i++) {
                input.put(quantizeU8(((pixels[i] >> 16) & 0xFF) / 255f, dtype, qScale, qZp));
            }
            for (int i = 0; i < count; i++) {
                input.put(quantizeU8(((pixels[i] >> 8) & 0xFF) / 255f, dtype, qScale, qZp));
            }
            for (int i = 0; i < count; i++) {
                input.put(quantizeU8((pixels[i] & 0xFF) / 255f, dtype, qScale, qZp));
            }
        } else {
            for (int pixel : pixels) {
                input.put(quantizeU8(((pixel >> 16) & 0xFF) / 255f, dtype, qScale, qZp));
                input.put(quantizeU8(((pixel >> 8) & 0xFF) / 255f, dtype, qScale, qZp));
                input.put(quantizeU8((pixel & 0xFF) / 255f, dtype, qScale, qZp));
            }
        }
        input.rewind();
        return input;
    }

    /**
     * Read quant scale without referencing {@code QuantizationParams} (package / nesting differs by AAR version).
     */
    private static float tensorQuantScale(Tensor t) {
        Object qp = invokeQuantizationParams(t);
        if (qp == null) {
            return 0f;
        }
        Object v = invokeNoArg(qp, "getScale", "scale");
        if (v instanceof Float) {
            return (Float) v;
        }
        if (v instanceof Double) {
            return ((Double) v).floatValue();
        }
        return 0f;
    }

    private static int tensorQuantZeroPoint(Tensor t) {
        Object qp = invokeQuantizationParams(t);
        if (qp == null) {
            return 0;
        }
        Object v = invokeNoArg(qp, "getZeroPoint", "zeroPoint");
        if (v instanceof Integer) {
            return (Integer) v;
        }
        if (v instanceof Long) {
            return ((Long) v).intValue();
        }
        return 0;
    }

    private static Object invokeQuantizationParams(Tensor t) {
        try {
            Method m = Tensor.class.getMethod("quantizationParams");
            return m.invoke(t);
        } catch (Throwable e) {
            return null;
        }
    }

    private static Object invokeNoArg(Object target, String... methodNames) {
        Class<?> c = target.getClass();
        for (String name : methodNames) {
            try {
                Method m = c.getMethod(name);
                return m.invoke(target);
            } catch (Throwable ignored) {
                // try next alias
            }
        }
        return null;
    }

    private static byte quantizeU8(float value01, DataType dtype, float scale, int zeroPoint) {
        int q = Math.round(value01 / scale + zeroPoint);
        if (dtype == DataType.UINT8) {
            q = Math.max(0, Math.min(255, q));
            return (byte) (q & 0xFF);
        }
        if (dtype == DataType.INT8) {
            q = Math.max(-128, Math.min(127, q));
            return (byte) q;
        }
        return (byte) (Math.max(0, Math.min(255, Math.round(value01 * 255f))) & 0xFF);
    }

    private float[] runInferenceFlat(ByteBuffer input) {
        Tensor outTensor = tflite.getOutputTensor(0);
        int[] shape = outTensor.shape();
        if (shape.length != 3) {
            throw new IllegalStateException("Unexpected output rank: " + shape.length);
        }
        int outBytes = outTensor.numBytes();
        if (outBytes <= 0) {
            int n = shape[0] * shape[1] * shape[2];
            int es = elementSizeBytes(outTensor.dataType());
            outBytes = n * es;
        }
        ByteBuffer outBuf = ByteBuffer.allocateDirect(outBytes);
        outBuf.order(ByteOrder.nativeOrder());
        tflite.run(input, outBuf);
        float[] out = byteBufferToFloatArray(outTensor, outBuf, shape);
        return normalizeYoloOutputToNchw(out, shape);
    }

    private static float[] byteBufferToFloatArray(Tensor tensor, ByteBuffer buf, int[] shape) {
        int n = 1;
        for (int s : shape) {
            n *= s;
        }
        DataType dt = tensor.dataType();
        buf.rewind();
        if (dt == DataType.FLOAT32) {
            float[] arr = new float[n];
            buf.order(ByteOrder.nativeOrder());
            buf.asFloatBuffer().get(arr);
            return arr;
        }
        float scale = tensorQuantScale(tensor);
        int zp = tensorQuantZeroPoint(tensor);
        if (scale == 0f) {
            scale = 1f;
            zp = 0;
        }
        float[] arr = new float[n];
        for (int i = 0; i < n; i++) {
            if (dt == DataType.INT8) {
                arr[i] = (buf.get() - zp) * scale;
            } else if (dt == DataType.UINT8) {
                arr[i] = ((buf.get() & 0xFF) - zp) * scale;
            } else {
                throw new IllegalStateException("Unsupported output dtype: " + dt);
            }
        }
        return arr;
    }

    private static int elementSizeBytes(DataType dt) {
        if (dt == DataType.FLOAT32) {
            return 4;
        }
        if (dt == DataType.INT8 || dt == DataType.UINT8) {
            return 1;
        }
        return 4;
    }

    /**
     * If runtime shape is [1, numAnchors, 4+nc], transpose to [1, 4+nc, numAnchors] for parsing.
     */
    private float[] normalizeYoloOutputToNchw(float[] out, int[] shape) {
        int b = shape[0];
        int d1 = shape[1];
        int d2 = shape[2];
        if (b != 1) {
            lastOutputShape = shape;
            return out;
        }
        if (d1 < d2) {
            lastOutputShape = shape;
            return out;
        }
        if (d1 > d2) {
            int numAnchors = d1;
            int numCh = d2;
            float[] t = new float[out.length];
            for (int i = 0; i < numAnchors; i++) {
                int row = i * numCh;
                for (int c = 0; c < numCh; c++) {
                    t[c * numAnchors + i] = out[row + c];
                }
            }
            lastOutputShape = new int[] {1, numCh, numAnchors};
            Log.d(TAG, "Transposed output [1," + d1 + "," + d2 + "] -> [1," + numCh + "," + numAnchors + "]");
            return t;
        }
        lastOutputShape = shape;
        return out;
    }

    private static float sigmoid(float x) {
        return (float) (1.0 / (1.0 + Math.exp(-x)));
    }

    private static float sanitizeBoxCoord(float v) {
        if (v >= 0f && v <= 1f) return v;
        return sigmoid(v);
    }

    private void mapDetectionsToOverlay(List<Detection> detections, int bitmapW, int bitmapH) {
        int vw = overlayView.getWidth();
        int vh = overlayView.getHeight();
        if (vw <= 0 || vh <= 0 || bitmapW <= 0 || bitmapH <= 0) return;

        float scale = Math.min(vw / (float) bitmapW, vh / (float) bitmapH);
        float dx = (vw - bitmapW * scale) / 2f;
        float dy = (vh - bitmapH * scale) / 2f;

        for (Detection d : detections) {
            RectF b = d.box;
            b.left = b.left * scale + dx;
            b.top = b.top * scale + dy;
            b.right = b.right * scale + dx;
            b.bottom = b.bottom * scale + dy;
        }
    }

    /**
     * YOLOv8 Ultralytics exports usually emit box values in pixel space on the model input (e.g. 0..640).
     * Treating those as normalized and passing them through {@link #sanitizeBoxCoord} breaks decoding
     * (e.g. sigmoid(300)≈1), so almost no boxes pass filters.
     */
    private void ensureBoxCoordSpace(float[] outFlat, boolean channelsFirst, int numPreds, int numCh) {
        if (boxCoordsArePixels != null) {
            return;
        }
        int sample = Math.min(500, numPreds);
        float maxAbs = 0f;
        for (int i = 0; i < sample; i++) {
            for (int ch = 0; ch < 4; ch++) {
                float v = Math.abs(getOut(outFlat, channelsFirst, numPreds, numCh, ch, i));
                if (v > maxAbs) {
                    maxAbs = v;
                }
            }
        }
        boxCoordsArePixels = maxAbs > 1.5f;
        Log.d(TAG, "Box coords: "
                + (boxCoordsArePixels ? "PIXELS on letterbox" : "normalized 0..1")
                + ", sampleMaxAbs=" + maxAbs);
        if (sample > 0) {
            float c0 = getOut(outFlat, channelsFirst, numPreds, numCh, 0, 0);
            float c1 = getOut(outFlat, channelsFirst, numPreds, numCh, 1, 0);
            float c2 = getOut(outFlat, channelsFirst, numPreds, numCh, 2, 0);
            float c3 = getOut(outFlat, channelsFirst, numPreds, numCh, 3, 0);
            Log.d(TAG, String.format(Locale.US, "anchor0 raw box: cx=%.3f cy=%.3f w=%.3f h=%.3f", c0, c1, c2, c3));
        }
    }

    private List<Detection> postProcessDetections(float[] outFlat, int srcWidth, int srcHeight) {
        int d1 = lastOutputShape[1];
        int d2 = lastOutputShape[2];
        boolean channelsFirst = d1 < d2;
        int numPreds = channelsFirst ? d2 : d1;
        int numCh = channelsFirst ? d1 : d2;
        int numClasses = numCh - 4;

        if (numClasses <= 0 || numPreds <= 0) {
            Log.e(TAG, "Bad output dims d1=" + d1 + " d2=" + d2);
            lastFrameMaxScore = 0f;
            return new ArrayList<>();
        }

        ensureBoxCoordSpace(outFlat, channelsFirst, numPreds, numCh);

        List<Detection> detections = new ArrayList<>();
        float frameBestScore = 0f;

        for (int i = 0; i < numPreds; i++) {
            float cx = getOut(outFlat, channelsFirst, numPreds, numCh, 0, i);
            float cy = getOut(outFlat, channelsFirst, numPreds, numCh, 1, i);
            float bw = getOut(outFlat, channelsFirst, numPreds, numCh, 2, i);
            float bh = getOut(outFlat, channelsFirst, numPreds, numCh, 3, i);

            float cxPx;
            float cyPx;
            float wPx;
            float hPx;

            if (Boolean.TRUE.equals(boxCoordsArePixels)) {
                cxPx = cx;
                cyPx = cy;
                wPx = bw;
                hPx = bh;
                if (wPx < 2f || hPx < 2f) continue;
                if (wPx > modelInputWidth * 1.5f || hPx > modelInputHeight * 1.5f) continue;
            } else {
                cx = sanitizeBoxCoord(cx);
                cy = sanitizeBoxCoord(cy);
                bw = sanitizeBoxCoord(bw);
                bh = sanitizeBoxCoord(bh);
                if (bw < 0.01f || bh < 0.01f || bw > 1.2f || bh > 1.2f) continue;
                cxPx = cx * modelInputWidth;
                cyPx = cy * modelInputHeight;
                wPx = bw * modelInputWidth;
                hPx = bh * modelInputHeight;
            }

            int bestClass = -1;
            float bestScore = 0f;
            for (int c = 0; c < numClasses; c++) {
                float rawScore = getOut(outFlat, channelsFirst, numPreds, numCh, c + 4, i);
                float score = rawScore;
                if (rawScore < 0f || rawScore > 1.0f) {
                    score = sigmoid(rawScore);
                }
                if (score > bestScore) {
                    bestScore = score;
                    bestClass = c;
                }
            }
            if (bestScore > frameBestScore) frameBestScore = bestScore;

            if (bestScore < SCORE_THRESHOLD) continue;

            float ox = (cxPx - letterboxPadX) / letterboxScale;
            float oy = (cyPx - letterboxPadY) / letterboxScale;
            float ow = wPx / letterboxScale;
            float oh = hPx / letterboxScale;

            float left = ox - ow / 2f;
            float top = oy - oh / 2f;
            float right = ox + ow / 2f;
            float bottom = oy + oh / 2f;

            left = clamp(left, 0f, srcWidth - 1f);
            top = clamp(top, 0f, srcHeight - 1f);
            right = clamp(right, 0f, srcWidth - 1f);
            bottom = clamp(bottom, 0f, srcHeight - 1f);

            if (right <= left || bottom <= top) continue;

            String label = (bestClass >= 0 && bestClass < labels.size())
                    ? labels.get(bestClass)
                    : "cls_" + bestClass;
            if ("cell phone".equals(label)) {
                label = "smartphone";
            }

            detections.add(new Detection(new RectF(left, top, right, bottom), bestScore, label));
        }

        lastFrameMaxScore = frameBestScore;
        return nonMaxSuppression(detections, NMS_THRESHOLD, MAX_DETECTIONS);
    }

    private static float getOut(
            float[] flat,
            boolean channelsFirst,
            int numPreds,
            int numCh,
            int channel,
            int anchor
    ) {
        if (channelsFirst) {
            return flat[channel * numPreds + anchor];
        }
        return flat[anchor * numCh + channel];
    }

    private List<Detection> nonMaxSuppression(List<Detection> input, float iouThreshold, int maxDetections) {
        List<Detection> sorted = new ArrayList<>(input);
        sorted.sort(Comparator.comparing(d -> -d.score));
        List<Detection> selected = new ArrayList<>();

        for (Detection candidate : sorted) {
            boolean shouldSelect = true;
            for (Detection kept : selected) {
                if (iou(candidate.box, kept.box) > iouThreshold) {
                    shouldSelect = false;
                    break;
                }
            }
            if (shouldSelect) {
                selected.add(candidate);
                if (selected.size() >= maxDetections) break;
            }
        }
        return selected;
    }

    private float iou(RectF a, RectF b) {
        float left = Math.max(a.left, b.left);
        float top = Math.max(a.top, b.top);
        float right = Math.min(a.right, b.right);
        float bottom = Math.min(a.bottom, b.bottom);
        float interArea = Math.max(0f, right - left) * Math.max(0f, bottom - top);
        float aArea = (a.right - a.left) * (a.bottom - a.top);
        float bArea = (b.right - b.left) * (b.bottom - b.top);
        float union = aArea + bArea - interArea;
        return union <= 0f ? 0f : (interArea / union);
    }

    private float clamp(float v, float min, float max) {
        return Math.max(min, Math.min(max, v));
    }

    private Bitmap rotateBitmap(Bitmap src, int rotationDegrees) {
        if (rotationDegrees == 0) return src;
        Matrix matrix = new Matrix();
        matrix.postRotate(rotationDegrees);
        return Bitmap.createBitmap(src, 0, 0, src.getWidth(), src.getHeight(), matrix, true);
    }

    /**
     * Prefer RGBA (CameraX {@link ImageAnalysis#OUTPUT_IMAGE_FORMAT_RGBA_8888}): one plane, correct strides.
     * Fallback: legacy YUV→JPEG (can be wrong when chroma planes have pixelStride &gt; 1).
     */
    private Bitmap imageProxyToBitmap(ImageProxy imageProxy) {
        Image image = imageProxy.getImage();
        if (image == null) {
            return null;
        }
        Image.Plane[] planes = image.getPlanes();
        if (planes.length == 1) {
            return rgba8888PlaneToBitmap(imageProxy, planes[0]);
        }
        return yuvNv21JpegToBitmap(imageProxy);
    }

    private static Bitmap rgba8888PlaneToBitmap(ImageProxy imageProxy, Image.Plane plane) {
        ByteBuffer src = plane.getBuffer().duplicate();
        src.order(ByteOrder.nativeOrder());
        int width = imageProxy.getWidth();
        int height = imageProxy.getHeight();
        int rowStride = plane.getRowStride();
        int pixelStride = plane.getPixelStride();
        Bitmap bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888);
        int[] pixels = new int[width * height];
        for (int y = 0; y < height; y++) {
            int rowStart = y * rowStride;
            for (int x = 0; x < width; x++) {
                int o = rowStart + x * pixelStride;
                if (o + 3 >= src.capacity()) {
                    continue;
                }
                int r = src.get(o) & 0xFF;
                int g = src.get(o + 1) & 0xFF;
                int b = src.get(o + 2) & 0xFF;
                int a = src.get(o + 3) & 0xFF;
                pixels[y * width + x] = (a << 24) | (r << 16) | (g << 8) | b;
            }
        }
        bitmap.setPixels(pixels, 0, width, 0, 0, width, height);
        return bitmap;
    }

    private Bitmap yuvNv21JpegToBitmap(ImageProxy imageProxy) {
        Image image = imageProxy.getImage();
        if (image == null) {
            return null;
        }
        ByteBuffer yBuffer = image.getPlanes()[0].getBuffer();
        ByteBuffer uBuffer = image.getPlanes()[1].getBuffer();
        ByteBuffer vBuffer = image.getPlanes()[2].getBuffer();

        int ySize = yBuffer.remaining();
        int uSize = uBuffer.remaining();
        int vSize = vBuffer.remaining();

        byte[] nv21 = new byte[ySize + uSize + vSize];
        yBuffer.get(nv21, 0, ySize);
        vBuffer.get(nv21, ySize, vSize);
        uBuffer.get(nv21, ySize + vSize, uSize);

        YuvImage yuvImage = new YuvImage(
                nv21,
                ImageFormat.NV21,
                imageProxy.getWidth(),
                imageProxy.getHeight(),
                null
        );
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        yuvImage.compressToJpeg(
                new android.graphics.Rect(0, 0, imageProxy.getWidth(), imageProxy.getHeight()),
                85,
                out
        );
        byte[] imageBytes = out.toByteArray();
        return BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.length);
    }

    public static class Detection {
        public final RectF box;
        public final float score;
        public final String label;

        public Detection(RectF box, float score, String label) {
            this.box = box;
            this.score = score;
            this.label = label;
        }
    }
}
