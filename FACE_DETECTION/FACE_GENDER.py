import cv2 as cv
import numpy as np
import os, sys, argparse, urllib.request
from urllib.error import HTTPError, URLError

# ----------------------- CONFIG -----------------------
MODELS_DIR = "models"

URLS = {
    # OpenCV DNN face detector (Caffe SSD)
    "face_prototxt":  ("face_deploy.prototxt",
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"),
    "face_caffemodel":("res10_300x300_ssd_iter_140000_fp16.caffemodel",
        "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20180205_fp16/res10_300x300_ssd_iter_140000_fp16.caffemodel"),

    # Gender model (Levi & Hassner)
    "gender_prototxt":("gender_deploy.prototxt",
        "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/gender_deploy.prototxt"),
    "gender_caffemodel":("gender_net.caffemodel",
        "https://github.com/GilLevi/AgeGenderDeepLearning/raw/master/models/gender_net.caffemodel"),
}

GENDER_LIST = ["Male", "Female"]
FACE_CONF_THRESH = 0.6
# ------------------------------------------------------

def ensure_models():
    os.makedirs(MODELS_DIR, exist_ok=True)
    paths = {}
    for key, (fname, url) in URLS.items():
        local = os.path.join(MODELS_DIR, fname)
        paths[key] = local
        if os.path.isfile(local) and os.path.getsize(local) > 0:
            continue
        try:
            print(f"[download] {fname} …")
            urllib.request.urlretrieve(url, local)
        except (HTTPError, URLError) as e:
            msg = (f"\nERROR downloading {fname}\n"
                   f"URL: {url}\n"
                   f"Reason: {e}\n"
                   f"Fix: Open the URL in a browser and save it as '{fname}' "
                   f"inside the '{MODELS_DIR}' folder, then re-run this script.")
            raise SystemExit(msg)
    return paths

def load_networks(paths):
    # Face net (SSD)
    face_net = cv.dnn.readNetFromCaffe(paths["face_prototxt"], paths["face_caffemodel"])
    # Gender net (Caffe)
    gender_net = cv.dnn.readNetFromCaffe(paths["gender_prototxt"], paths["gender_caffemodel"])
    return face_net, gender_net

def detect_faces(face_net, frame):
    h, w = frame.shape[:2]
    blob = cv.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0), swapRB=False, crop=False)
    face_net.setInput(blob)
    dets = face_net.forward()
    boxes = []
    for i in range(dets.shape[2]):
        conf = float(dets[0, 0, i, 2])
        if conf >= FACE_CONF_THRESH:
            box = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w-1, x2), min(h-1, y2)
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2, conf))
    return boxes

def predict_gender(gender_net, face_img_bgr):
    # model expects BGR 227x227 with specific mean values
    blob = cv.dnn.blobFromImage(face_img_bgr, 1.0, (227, 227),
                                (78.4263377603, 87.7689143744, 114.895847746),
                                swapRB=False, crop=False)
    gender_net.setInput(blob)
    preds = gender_net.forward().ravel()
    idx = int(np.argmax(preds))
    return GENDER_LIST[idx], float(preds[idx])

def draw_label(img, text, x, y):
    (w, h), _ = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv.rectangle(img, (x, y - h - 8), (x + w + 6, y), (0, 0, 0), cv.FILLED)
    cv.putText(img, text, (x + 3, y - 4), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv.LINE_AA)

def run_stream(cap, face_net, gender_net):
    while True:
        ok, frame = cap.read()
        if not ok: break
        boxes = detect_faces(face_net, frame)
        for (x1, y1, x2, y2, conf) in boxes:
            face = frame[y1:y2, x1:x2]
            if face.size == 0: continue
            label, prob = predict_gender(gender_net, face)
            cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            draw_label(frame, f"{label} {prob*100:.1f}%", x1, y1)
        cv.imshow("Gender prediction (press Q to quit)", frame)
        if (cv.waitKey(1) & 0xFF) in (ord('q'), ord('Q')):
            break

def run_image(img_path, face_net, gender_net):
    frame = cv.imread(img_path)
    if frame is None:
        raise SystemExit(f"Could not read image: {img_path}")
    boxes = detect_faces(face_net, frame)
    for (x1, y1, x2, y2, conf) in boxes:
        face = frame[y1:y2, x1:x2]
        if face.size == 0: continue
        label, prob = predict_gender(gender_net, face)
        cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        draw_label(frame, f"{label} {prob*100:.1f}%", x1, y1)
    cv.imshow("Gender prediction (press any key)", frame)
    cv.waitKey(0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="Path to an image (leave empty for webcam)")
    args = ap.parse_args()

    paths = ensure_models()
    face_net, gender_net = load_networks(paths)

    if args.image:
        run_image(args.image, face_net, gender_net)
    else:
        cap = cv.VideoCapture(0, cv.CAP_DSHOW)  # CAP_DSHOW helps on Windows
        if not cap.isOpened():
            raise SystemExit("Cannot open webcam.")
        run_stream(cap, face_net, gender_net)
        cap.release()
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()
