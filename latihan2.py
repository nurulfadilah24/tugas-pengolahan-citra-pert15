import cv2
import imutils

# Inisialisasi HOG Detector
hog = cv2.HOGDescriptor()

# Menggunakan model pendeteksi manusia bawaan OpenCV
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

# Membaca video
cap = cv2.VideoCapture("videos/pejalan_kaki.mp4")

# Cek video
if not cap.isOpened():
    print("Video tidak ditemukan!")
    exit()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Resize frame
    frame = imutils.resize(
        frame,
        width=min(600, frame.shape[1])
    )

    # Deteksi manusia
    (regions, _) = hog.detectMultiScale(
        frame,
        winStride=(4, 4),
        padding=(4, 4),
        scale=1.05
    )

    # Menggambar kotak deteksi
    for (x, y, w, h) in regions:

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2
        )

    # Menampilkan jumlah manusia
    cv2.putText(
        frame,
        f"Jumlah Pejalan Kaki: {len(regions)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "Deteksi Pejalan Kaki Video",
        frame
    )

    # Tombol Q untuk keluar
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()