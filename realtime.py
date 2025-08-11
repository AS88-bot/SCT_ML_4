import cv2
import numpy as np
import tensorflow as tf

# ======== PARAMETERS ========
MODEL_PATH = "gesture_model.h5"
IMG_SIZE = (224, 224)
CLASS_NAMES = ['00', '01', '02', '03', '04', '05', '06', '07', '08', '09']  # Adjust if needed
# ============================

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess frame
    img = cv2.resize(frame, IMG_SIZE)
    img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
    img = np.expand_dims(img, axis=0)

    # Predict
    predictions = model.predict(img)
    class_id = np.argmax(predictions)
    confidence = np.max(predictions)

    # Display result
    label = f"{CLASS_NAMES[class_id]} ({confidence*100:.1f}%)"
    cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Gesture Recognition", frame)

    # Quit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
