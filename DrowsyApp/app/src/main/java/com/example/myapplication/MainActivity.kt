package com.example.myapplication

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Color
import android.os.Bundle
import android.util.Log
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.example.myapplication.detection.*
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var viewFinder: PreviewView
    private lateinit var tvAlertBanner: TextView
    private lateinit var tvStatus: TextView
    private lateinit var tvFeatures: TextView
    private lateinit var tvProbabilities: TextView

    private lateinit var cameraExecutor: ExecutorService
    private var faceLandmarker: FaceLandmarker? = null
    private lateinit var alertManager: AlertManager
    private var drowsinessEngine: DrowsinessEngine? = null

    private val requestPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted ->
            if (isGranted) {
                startCamera()
            } else {
                Toast.makeText(this, "Cần cấp quyền Camera!", Toast.LENGTH_SHORT).show()
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        viewFinder = findViewById(R.id.viewFinder)
        tvAlertBanner = findViewById(R.id.tvAlertBanner)
        tvStatus = findViewById(R.id.tvStatus)
        tvFeatures = findViewById(R.id.tvFeatures)
        tvProbabilities = findViewById(R.id.tvProbabilities)

        cameraExecutor = Executors.newSingleThreadExecutor()
        alertManager = AlertManager()

        initEngine()
        setupMediaPipe()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun initEngine() {
        try {
            drowsinessEngine = DrowsinessEngine.create(this)
            Log.d("MainActivity", "Drowsiness engine initialized successfully")
        } catch (e: Exception) {
            Log.e("MainActivity", "Error loading model or stats: ${e.message}", e)
            tvStatus.text = "Lỗi nạp Model!"
        }
    }

    private fun setupMediaPipe() {
        val baseOptions = BaseOptions.builder().setModelAssetPath("face_landmarker.task").build()
        val options = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setNumFaces(1)
            .setResultListener { result, _ ->
                drowsinessEngine?.let { engine ->
                    val snapshot = engine.processResult(result)
                    runOnUiThread {
                        renderSnapshot(snapshot)
                        if (snapshot.state == DetectionState.ALERT) {
                            alertManager.triggerAlarm()
                        }
                    }
                }
            }
            .setErrorListener { error ->
                Log.e("MediaPipe", "Error: ${error.message}")
            }
            .build()
        
        faceLandmarker = FaceLandmarker.createFromOptions(this, options)
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(viewFinder.surfaceProvider)
            }

            val imageAnalyzer = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also {
                    it.setAnalyzer(cameraExecutor) { imageProxy ->
                        val bitmap = imageProxy.toBitmap()
                        val mpImage = BitmapImageBuilder(bitmap).build()
                        faceLandmarker?.detectAsync(mpImage, imageProxy.imageInfo.timestamp)
                        imageProxy.close()
                    }
                }

            val cameraSelector = CameraSelector.DEFAULT_FRONT_CAMERA

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalyzer)
            } catch (exc: Exception) {
                Log.e("CameraX", "Use case binding failed", exc)
            }

        }, ContextCompat.getMainExecutor(this))
    }

    private fun renderSnapshot(snapshot: DetectionSnapshot) {
        tvAlertBanner.text = when (snapshot.state) {
            DetectionState.CALIBRATING -> "CALIBRATING..."
            DetectionState.BUFFERING -> "BUFFERING..."
            DetectionState.MONITORING -> "TỈNH TÁO"
            DetectionState.WARNING -> "CẢNH BÁO..."
            DetectionState.ALERT -> "PHÁT HIỆN BUỒN NGỦ!"
            DetectionState.FACE_LOST -> "MẤT KHUÔN MẶT"
        }
        tvAlertBanner.setBackgroundColor(
            when (snapshot.state) {
                DetectionState.CALIBRATING -> Color.parseColor("#80FFA500")
                DetectionState.BUFFERING -> Color.parseColor("#8000FF00")
                DetectionState.MONITORING -> Color.parseColor("#8000FF00")
                DetectionState.WARNING -> Color.parseColor("#80FFA500")
                DetectionState.ALERT -> Color.parseColor("#80FF0000")
                DetectionState.FACE_LOST -> Color.parseColor("#80FF0000")
            }
        )
        tvStatus.text = snapshot.statusText
        tvFeatures.text = snapshot.featuresText
        tvProbabilities.text = snapshot.probabilitiesText
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        faceLandmarker?.close()
        drowsinessEngine?.close()
        alertManager.release()
    }
}
