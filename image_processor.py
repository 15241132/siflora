# preprocessing/image_processor.py
import cv2
import numpy as np
from PIL import Image

class ImageProcessor:
    def __init__(self, target_size=(224, 224), blur_threshold=10.0):
        self.target_size = target_size
        self.blur_threshold = blur_threshold

    def validate_and_clean_image(self, file_buffer):
        """Memeriksa apakah gambar korup atau terlalu blur."""
        try:
            # Validasi korup via PIL
            img = Image.open(file_buffer)
            img.verify()
            
            # Konversi ulang buffer untuk dibaca OpenCV
            file_buffer.seek(0)
            file_bytes = np.asarray(bytearray(file_buffer.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            if frame is None:
                return False, "Format gambar rusak atau tidak terbaca OpenCV."
            
            # Deteksi keburaman menggunakan Laplacian Variance
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur_value = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            if blur_value < self.blur_threshold:
                return False, f"Gambar terlalu blur (Skor: {blur_value:.2f} < {self.blur_threshold})"
            
            return True, "Valid"
        except Exception as e:
            return False, f"Error Validasi: {str(e)}"

    def apply_clahe(self, bgr_img):
        """Menerapkan Contrast Limited Adaptive Histogram Equalization untuk mempertajam detail daun."""
        lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl,a,b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    def pipeline(self, opencv_img):
        """Pipeline preprocessing utama sebelum masuk ke model klasifikasi."""
        enhanced = self.apply_clahe(opencv_img)
        resized = cv2.resize(enhanced, self.target_size, interpolation=cv2.INTER_CUBIC)
        return resized