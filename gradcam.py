# explainability/gradcam.py
import tensorflow as tf
import numpy as np
import cv2

class GradCAM:
    def __init__(self, model):
        self.model = model
        
        # 1. Cari sub-model dasar (EfficientNet) di dalam arsitektur utama
        self.base_model = None
        for layer in self.model.layers:
            if isinstance(layer, tf.keras.Model):
                self.base_model = layer
                break
        
        if self.base_model is None:
            self.base_model = self.model

        # 2. Lacak otomatis layer konvolusi fitur terdalam (Matriks 4 Dimensi)
        self.conv_layer = None
        for layer in reversed(self.base_model.layers):
            if hasattr(layer, 'output_shape') and isinstance(layer.output_shape, tuple):
                if len(layer.output_shape) == 4:
                    self.conv_layer = layer
                    break
        
        # Fallback pencarian Keras 3 jika output_shape dinamis
        if self.conv_layer is None:
            for layer in reversed(self.base_model.layers):
                if len(layer.output.shape) == 4:
                    self.conv_layer = layer
                    break

        # 3. Buat Pengekstrak Fitur yang HANYA memetakan sub-model
        # Ini mencegah eror 'Output is not connected to inputs'
        self.feature_extractor = tf.keras.Model(
            inputs=self.base_model.inputs,
            outputs=[self.conv_layer.output, self.base_model.output]
        )
        
        # 4. Simpan urutan layer atas (Top Layers: Pooling, Dropout, Dense)
        base_idx = self.model.layers.index(self.base_model) if self.base_model in self.model.layers else -1
        self.top_layers = self.model.layers[base_idx + 1:] if base_idx != -1 else []

    def compute_heatmap(self, img_tensor, eps=1e-8):
        # Konversi tensor input ke presisi tinggi
        img_tensor = tf.cast(img_tensor, tf.float32)

        with tf.GradientTape() as tape:
            # A. Lewatkan citra hanya ke sub-model (Aman dari putus jalur)
            conv_outputs, x = self.feature_extractor(img_tensor, training=False)
            
            # B. Teruskan sisa matriks ke layer atas (Klasifikasi manual di dalam tape)
            for layer in self.top_layers:
                x = layer(x, training=False)
            
            # C. Hitung probabilitas kelas tebakan
            predictions = x
            class_idx = tf.argmax(predictions[0])
            loss = predictions[:, class_idx]

        # Kalkulasi gradien balik
        grads = tape.gradient(loss, conv_outputs)

        # Rata-rata bobot gradien per kanal fitur
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Leburkan peta fitur dengan bobot penting dari Keras
        conv_outputs = conv_outputs[0]
        heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)

        # Relu & Normalisasi Skala Matriks
        heatmap = np.maximum(heatmap.numpy(), 0)
        max_val = np.max(heatmap)
        if max_val == 0:
            max_val = eps
        heatmap = heatmap / max_val

        return np.uint8(255 * heatmap)

    def overlay_heatmap(self, heatmap, image, alpha=0.4, colormap=cv2.COLORMAP_JET):
        # Sesuaikan ukuran resolusi peta aktivasi
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        heatmap = cv2.applyColorMap(heatmap, colormap)
        
        # Proses perpaduan warna
        output = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
        return output