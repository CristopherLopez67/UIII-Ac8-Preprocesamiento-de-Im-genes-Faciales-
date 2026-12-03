import cv2
import numpy as np
print("Cristopher Lopez 1374")
# ==========================================
# 1. CARGA DE IMÁGENES Y CANALES (BGR + GRIS)
# ==========================================
img_color = cv2.imread('image.jpg', cv2.IMREAD_COLOR)
print("Dimensiones (alto, ancho, canales):", img_color.shape)

# Separación de los 3 canales a color (OpenCV usa orden BGR)
solo_azul = img_color.copy()
solo_azul[:, :, 1] = 0
solo_azul[:, :, 2] = 0

solo_verde = img_color.copy()
solo_verde[:, :, 0] = 0
solo_verde[:, :, 2] = 0

solo_rojo = img_color.copy()
solo_rojo[:, :, 0] = 0
solo_rojo[:, :, 1] = 0

# Versión en escala de grises (1 canal)
img_gray = cv2.imread('image.jpg', cv2.IMREAD_GRAYSCALE)

cv2.imshow('1. Original Color', img_color)
cv2.imshow('1b. Canal Azul', solo_azul)
cv2.imshow('1c. Canal Verde', solo_verde)
cv2.imshow('1d. Canal Rojo', solo_rojo)
cv2.imshow('1e. Escala de Grises', img_gray)

cv2.imwrite('1_canal_azul.jpg', solo_azul)
cv2.imwrite('1_canal_verde.jpg', solo_verde)
cv2.imwrite('1_canal_rojo.jpg', solo_rojo)
cv2.imwrite('1_escala_grises.jpg', img_gray)

# ==========================================
# 2. DETECCIÓN DE ROSTRO Y OJOS (HAAR)
# ==========================================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

faces_detected = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5)
img_deteccion = img_color.copy()

if len(faces_detected) > 0:
    (x, y, w, h) = faces_detected[0]
    # Rectángulo verde para el rostro
    cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Búsqueda de ojos reducida al rectángulo de la cara
    eyes = eyes_cascade.detectMultiScale(img_gray[y:y+h, x:x+w])
    for (ex, ey, ew, eh) in eyes:
        # Rectángulo blanco para los ojos
        cv2.rectangle(img_deteccion, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)

    cv2.imshow('2. Deteccion Rostro y Ojos', img_deteccion)
    cv2.imwrite('2_deteccion.jpg', img_deteccion)

    # ==========================================
    # 3. ENDEREZAR LA IMAGEN (ROTACIÓN)
    # ==========================================
    img_rotated = img_color.copy()
    if len(eyes) >= 2:
        # Ordenar los ojos de izquierda a derecha
        eyes = sorted(eyes, key=lambda e: e[0])
        (ex1, ey1, ew1, eh1) = eyes[0]
        (ex2, ey2, ew2, eh2) = eyes[1]

        ojo_izq = (x + ex1 + ew1 // 2, y + ey1 + eh1 // 2)
        ojo_der = (x + ex2 + ew2 // 2, y + ey2 + eh2 // 2)

        dy = ojo_der[1] - ojo_izq[1]
        dx = ojo_der[0] - ojo_izq[0]
        angle = np.degrees(np.arctan2(dy, dx))

        rows, cols = img_color.shape[:2]
        M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
        img_rotated = cv2.warpAffine(img_color, M, (cols, rows))

    cv2.imshow('3. Imagen Enderezada', img_rotated)
    cv2.imwrite('3_enderezada.jpg', img_rotated)

    # ==========================================
    # 4. RECORTE DE LA CARA (CON PADDING)
    # ==========================================
    gray_rotated = cv2.cvtColor(img_rotated, cv2.COLOR_BGR2GRAY)
    faces_rot = face_cascade.detectMultiScale(gray_rotated, scaleFactor=1.1, minNeighbors=5)

    if len(faces_rot) > 0:
        (x, y, w, h) = faces_rot[0]
        p = 15  # Padding para no cortar orejas/pelo
        rows, cols = img_rotated.shape[:2]
        y1, y2 = max(0, y - p + 1), min(rows, y + h + p)
        x1, x2 = max(0, x - p + 1), min(cols, x + w + p)

        crop_color = img_rotated[y1:y2, x1:x2]
        crop_gray = gray_rotated[y1:y2, x1:x2]

        cv2.imshow('4. Recorte Cara (Color)', crop_color)
        cv2.imwrite('4_crop_color.jpg', crop_color)
        cv2.imwrite('4_crop_gray.jpg', crop_gray)

        # ==========================================
        # 5. REDIMENSIONAMIENTO (INTERPOLACIÓN)
        # ==========================================
        # INTER_AREA para reducir, INTER_LINEAR / INTER_CUBIC para ampliar
        size_final = (300, 300)
        interp = cv2.INTER_AREA if crop_color.shape[0] > size_final[0] else cv2.INTER_LINEAR

        resized_color = cv2.resize(crop_color, size_final, interpolation=interp)
        resized_gray = cv2.resize(crop_gray, size_final, interpolation=interp)

        cv2.imshow('5. Redimensionada (300x300)', resized_color)
        cv2.imwrite('5_resized_color.jpg', resized_color)

        # ==========================================
        # 6A. NORMALIZACIÓN VISUAL (MIN-MAX 0-255)
        # ==========================================
        norm_visual_color = np.zeros((300, 300, 3), dtype=np.uint8)
        norm_visual_color = cv2.normalize(resized_color, norm_visual_color, 0, 255, cv2.NORM_MINMAX)

        norm_visual_gray = np.zeros((300, 300), dtype=np.uint8)
        norm_visual_gray = cv2.normalize(resized_gray, norm_visual_gray, 0, 255, cv2.NORM_MINMAX)

        cv2.imshow('6a. Normalizacion Visual (Color)', norm_visual_color)
        cv2.imshow('6b. Normalizacion Visual (Gris)', norm_visual_gray)
        cv2.imwrite('6_norm_visual_color.jpg', norm_visual_color)
        cv2.imwrite('6_norm_visual_gray.jpg', norm_visual_gray)

        # ==========================================
        # 6B. NORMALIZACIÓN PARA RED NEURONAL (CNN)
        # Restar la media y dividir por desviación estándar por canal
        # ==========================================
        img_float = resized_color.astype(np.float32)
        mean = np.mean(img_float, axis=(0, 1))
        std = np.std(img_float, axis=(0, 1)) + 1e-7  # Evita división por cero
        cnn_input = (img_float - mean) / std

        print("Tensor listo para CNN -> Shape:", cnn_input.shape)
        print("Media por canal (debe ser ~0):", np.round(np.mean(cnn_input, axis=(0, 1)), 4))
        print("Desviacion estandar por canal (debe ser ~1):", np.round(np.std(cnn_input, axis=(0, 1)), 4))

cv2.waitKey(0)
cv2.destroyAllWindows()
print("Cristopher Lopez 1374")