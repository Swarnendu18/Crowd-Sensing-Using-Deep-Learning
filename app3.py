import time
import sys
sys.modules['torch.classes'] = None

import streamlit as st
import cv2
import torch
import tempfile
import os
import asyncio

# Fix event loop policy for Windows
asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Load YOLO model once
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True, trust_repo=True)
model.conf = 0.4

st.title("🧠 Crowd Density Detection App")
st.write("🎥 Upload a video. This app detects crowding based on **area occupied by people** in each frame.")

# File uploader
video_file = st.file_uploader("📤 Upload Video", type=["mp4", "avi", "mov"])

# Area threshold slider
threshold = st.slider("🚨 Set Overcrowding Threshold (% of frame area)", min_value=5, max_value=90, value=25)

# Process button
if video_file is not None:
    process = st.button("▶️ Start Processing")

    if process:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(video_file.read())
        tfile.flush()

        cap = cv2.VideoCapture(tfile.name)
        stframe = st.empty()

        with st.spinner("⏳ Processing video..."):
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                results = model(frame)
                detections = results.pandas().xyxy[0]
                people = detections[detections['name'] == 'person']

                total_person_area = 0
                frame_area = frame.shape[0] * frame.shape[1]

                for _, row in people.iterrows():
                    x1, y1, x2, y2 = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
                    area = (x2 - x1) * (y2 - y1)
                    total_person_area += area
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                density = total_person_area / frame_area
                density_text = f"Occupied Area: {density:.2%}"
                cv2.putText(frame, density_text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

                if density >= (threshold / 100):
                    cv2.putText(frame, "ALERT: OVERCROWDED!", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                # Show frame
                stframe.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")
                time.sleep(0.03)

        cap.release()
        st.success("✅ Video processing completed!")
        print("✅ Detection completed.")

        tfile.close()
        os.remove(tfile.name)
