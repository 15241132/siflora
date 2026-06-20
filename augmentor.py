# augmentation/augmentor.py
import albumentations as A
import cv2
import numpy as np

class SifloraAugmentor:
    def __init__(self):
        # Definisikan transformasi tangguh untuk adaptasi variasi foto lapangan (daun)
        self.transform = A.Compose([
            A.HorizontalFlip(p=0.5),                  # Simulasi daun menghadap kiri/kanan
            A.VerticalFlip(p=0.3),                    # Simulasi daun terbalik
            A.RandomRotate90(p=0.5),                  # Rotasi otomatis 90 derajat
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=45, p=0.5, border_mode=cv2.BORDER_CONSTANT),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5), # Simulasi cuaca/pencahayaan kamera HP
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.3), # Variasi warna daun kering/muda
            A.GaussianBlur(blur_limit=(3, 5), p=0.2)  # Simulasi kamera goyang (motion blur)
        ])

    def augment_single_image(self, opencv_img):
        """Menerapkan augmentasi acak pada satu gambar."""
        augmented = self.transform(image=opencv_img)
        return augmented['image']

    def generate_batch_samples(self, opencv_img, count=4):
        """Generasi sampel augmentasi untuk kebutuhan visualisasi uji coba di dashboard."""
        samples = []
        for _ in range(count):
            samples.append(self.augment_single_image(opencv_img))
        return samples