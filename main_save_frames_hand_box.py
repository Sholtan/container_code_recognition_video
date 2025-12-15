import cv2
from pathlib import Path
from ultralytics import YOLO
import gdown
import os

from box_recognition import recognize_box
from tools import validate_code
from combine_into_video import save_video

# download video
url = "https://drive.google.com/uc?id=1maepON_CtpIADXrGyKmmZHLh7CdnRUtD"
VIDEO_PATH = "IMG_8639.MOV"

if not os.path.exists(VIDEO_PATH):
    gdown.download(url, VIDEO_PATH, quiet=False)
    print("original video is downloaded")
else:
    print("original video is already present")




# -------- paths --------
MODEL_PATH = "models/detection.pt"
OUTPUT_DIR = Path("frames_boxes_idless_valids")
OUTPUT_DIR.mkdir(exist_ok=True)




# -------- load model --------
model = YOLO(MODEL_PATH)


results = model.predict(
    source=VIDEO_PATH,
    conf=0.1,
    iou=0.75,
    max_det=100,
    imgsz=1280,
    stream=True,   
    device="cuda",
    verbose=False
)


# -------- save annotated frames --------
for frame_idx, r in enumerate(results):
    img = r.orig_img.copy()
    
    for_placements = []
    start_x = 10          # left margin
    start_y = 40          # top margin
    line_height = 20      # vertical spacing between lines

    idx_box = 0
    for i in range(len(r.boxes)):
        if True:       #r.boxes.id is not None and r.boxes.id[i] is not None:
            x1, y1, x2, y2 = map(int, r.boxes[i].xyxy[0].tolist())
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

            conf = float(r.boxes.conf[i])

            detected = recognize_box(r.boxes[i], r, img)
            if detected is None:
                continue
            is_valid = validate_code(detected)

            if is_valid:
                to_place = detected + f", conf: {conf:.2f}" # + f", id:{box_id}"
                print(to_place)
                y = start_y + idx_box * line_height
                cv2.putText(
                    img,
                    to_place,
                    (start_x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA
                )
                idx_box += 1
    out_path = OUTPUT_DIR / f"frame_{frame_idx:06d}.jpg"
    cv2.imwrite(str(out_path), img)



print("combining frames into video\n")
save_video(OUTPUT_DIR)