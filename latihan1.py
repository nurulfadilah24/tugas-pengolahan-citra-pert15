import cv2
import imutils
import os

# ====================================
# INISIALISASI HOG + SVM DETECTOR
# ====================================

hog = cv2.HOGDescriptor()
hog.setSVMDetector(
    cv2.HOGDescriptor_getDefaultPeopleDetector()
)

# ====================================
# MEMBACA GAMBAR
# ====================================

image_path = "image/pejalan_kaki.jpg"

image = cv2.imread(image_path)

if image is None:
    print("Gambar tidak ditemukan!")
    exit()

# ====================================
# RESIZE GAMBAR
# ====================================

image = imutils.resize(
    image,
    width=min(800, image.shape[1])
)

# ====================================
# DETEKSI PEJALAN KAKI
# ====================================

(regions, weights) = hog.detectMultiScale(
    image,
    winStride=(4, 4),
    padding=(8, 8),
    scale=1.05
)

print("Jumlah pejalan kaki terdeteksi :", len(regions))

# ====================================
# GAMBAR BOUNDING BOX
# ====================================

for (x, y, w, h) in regions:

    cv2.rectangle(
        image,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    cv2.putText(
        image,
        "Person",
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

# ====================================
# SIMPAN HASIL
# ====================================

os.makedirs("hasil", exist_ok=True)

cv2.imwrite(
    "hasil/hasil_gambar.jpg",
    image
)

# ====================================
# TAMPILKAN HASIL
# ====================================

cv2.imshow("Deteksi Pejalan Kaki", image)

cv2.waitKey(0)
cv2.destroyAllWindows()