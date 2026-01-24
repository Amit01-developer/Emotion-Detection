from flask import Flask, render_template, request, jsonify, send_from_directory
import base64
import cv2
import numpy as np
from datetime import datetime
import os
import json
from pathlib import Path

# ML: FER for emotion recognition
try:
    from fer import FER  # pip install fer
    FER_AVAILABLE = True
    fer_detector = FER(mtcnn=True)  # uses MTCNN for better face detection
except Exception as e:
    FER_AVAILABLE = False
    fer_detector = None
    print("[WARN] FER not available:", e)

# ML: YOLOv11 for object detection
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
    # Load YOLOv11 model (using smallest version for speed - change to yolov11m.pt or yolov11l.pt for better accuracy)
    yolo_model = YOLO('yolo11n.pt')  
except Exception as e:
    YOLO_AVAILABLE = False
    yolo_model = None
    print("[WARN] YOLOv11 not available:", e)

app = Flask(__name__)

# Create directories for saving results
UPLOAD_FOLDER = 'static/uploads'
RESULTS_FOLDER = 'static/results'
Path(UPLOAD_FOLDER).mkdir(parents=True, exist_ok=True)
Path(RESULTS_FOLDER).mkdir(parents=True, exist_ok=True)

@app.route("/")
def index():
    return render_template("index.html")

@app.route('/static/<path:path>')
def serve_static(path):
    return send_from_directory('static', path)

def decode_base64_image(data_url: str) -> np.ndarray:
    """Convert a data URL (base64 image) to OpenCV BGR ndarray."""
    if "," in data_url:
        data = data_url.split(",", 1)[1]
    else:
        data = data_url
    img_bytes = base64.b64decode(data)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    return frame

def save_image_with_detections(frame, results, analysis_type="yolo"):
    """Save annotated image with detections and return URL"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{analysis_type}_{timestamp}.jpg"
    save_path = os.path.join(RESULTS_FOLDER, filename)
    
    annotated_frame = frame.copy()
    
    if analysis_type == "yolo" and results and len(results) > 0:
        for result in results[0].boxes:
            # Get bounding box coordinates
            x1, y1, x2, y2 = result.xyxy[0].cpu().numpy()
            confidence = result.conf[0].cpu().numpy()
            class_id = int(result.cls[0].cpu().numpy())
            
            # Draw rectangle
            cv2.rectangle(annotated_frame, 
                         (int(x1), int(y1)), 
                         (int(x2), int(y2)), 
                         (0, 255, 0), 2)
            
            # Get class name
            class_name = results[0].names[class_id]
            
            # Put label
            label = f"{class_name}: {confidence:.2f}"
            cv2.putText(annotated_frame, label, 
                       (int(x1), int(y1) - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (0, 255, 0), 2)
    
    elif analysis_type == "emotion" and "emotion_detections" in results:
        for face in results["emotion_detections"]:
            x, y, w, h = face["bbox"]
            emotion = face["top_emotion"]
            confidence = face["confidence"]
            
            # Draw face rectangle
            cv2.rectangle(annotated_frame, 
                         (x, y), 
                         (x + w, y + h), 
                         (255, 0, 0), 2)
            
            # Put emotion label
            label = f"{emotion}: {confidence:.2f}"
            cv2.putText(annotated_frame, label, 
                       (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (255, 0, 0), 2)
    
    cv2.imwrite(save_path, annotated_frame)
    return f"/static/results/{filename}"

@app.route("/analyze", methods=["POST"])
def analyze():
    """Analyze image for both emotion and object detection"""
    payload = request.get_json(silent=True) or {}
    data_url = payload.get("image")
    mode = payload.get("mode", "all")  # "emotion", "object", or "all"
    
    if not data_url:
        return jsonify({"ok": False, "error": "No image provided"}), 400

    frame = decode_base64_image(data_url)
    if frame is None:
        return jsonify({"ok": False, "error": "Invalid image"}), 400

    result = {
        "ok": True,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "analysis_mode": mode,
        "emotion_analysis": {"available": FER_AVAILABLE, "results": None},
        "object_detection": {"available": YOLO_AVAILABLE, "results": None},
        "annotated_image_url": None
    }
    
    # Emotion analysis
    if mode in ["emotion", "all"] and FER_AVAILABLE and fer_detector is not None:
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detections = fer_detector.detect_emotions(rgb) or []
            
            emotion_results = []
            aggregated_emotions = {}
            
            for d in detections:
                emotions = d.get("emotions", {})
                if emotions:
                    # Get top emotion for this face
                    top_emotion = max(emotions.items(), key=lambda x: x[1])[0]
                    top_confidence = emotions[top_emotion]
                    
                    # Add to emotion results
                    bbox = list(map(int, d["box"]))  # Convert to list of integers
                    emotion_results.append({
                        "bbox": bbox,
                        "top_emotion": top_emotion,
                        "confidence": float(top_confidence),
                        "all_emotions": {k: float(v) for k, v in emotions.items()}
                    })
                    
                    # Aggregate for overall statistics
                    for k, v in emotions.items():
                        aggregated_emotions[k] = aggregated_emotions.get(k, 0.0) + float(v)
            
            # Normalize aggregated emotions
            if aggregated_emotions:
                for k in aggregated_emotions:
                    aggregated_emotions[k] /= max(1, len(emotion_results))
                
                # Get overall top emotion
                sorted_emotions = sorted(aggregated_emotions.items(), key=lambda x: x[1], reverse=True)
                overall_top_emotion = sorted_emotions[0][0] if sorted_emotions else None
                
                result["emotion_analysis"]["results"] = {
                    "faces_detected": len(emotion_results),
                    "faces": emotion_results,
                    "aggregated_emotions": {k: round(v, 4) for k, v in sorted_emotions},
                    "overall_top_emotion": overall_top_emotion
                }
                
                # If only emotion mode, save annotated image
                if mode == "emotion":
                    result["annotated_image_url"] = save_image_with_detections(
                        frame, 
                        {"emotion_detections": emotion_results}, 
                        "emotion"
                    )
                    
        except Exception as e:
            print("[ERROR] Emotion detection failed:", e)
            result["emotion_analysis"]["results"] = {"error": str(e)}
    
    # Object detection with YOLOv11
    if mode in ["object", "all"] and YOLO_AVAILABLE and yolo_model is not None:
        try:
            # Run YOLOv11 inference
            yolo_results = yolo_model(frame, conf=0.25)  # Confidence threshold
            
            # Extract detection information
            detections_list = []
            for r in yolo_results:
                boxes = r.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = r.names[class_id]
                    
                    detections_list.append({
                        "class": class_name,
                        "class_id": class_id,
                        "confidence": confidence,
                        "bbox": [float(x1), float(y1), float(x2), float(y2)],
                        "bbox_normalized": [float(x1)/frame.shape[1], float(y1)/frame.shape[0], 
                                          float(x2)/frame.shape[1], float(y2)/frame.shape[0]]
                    })
            
            # Count objects by class
            object_counts = {}
            for det in detections_list:
                class_name = det["class"]
                object_counts[class_name] = object_counts.get(class_name, 0) + 1
            
            result["object_detection"]["results"] = {
                "objects_detected": len(detections_list),
                "detections": detections_list,
                "object_counts": object_counts
            }
            
            # If only object mode, save annotated image
            if mode == "object" or mode == "all":
                result["annotated_image_url"] = save_image_with_detections(frame, yolo_results, "yolo")
                
        except Exception as e:
            print("[ERROR] YOLOv11 detection failed:", e)
            result["object_detection"]["results"] = {"error": str(e)}
    
    # Fallback for emotion detection if FER is not available
    if mode in ["emotion", "all"] and not FER_AVAILABLE:
        fallback_result = face_count_fallback(frame)
        result["emotion_analysis"]["results"] = fallback_result
    
    return jsonify(result)

def face_count_fallback(frame_bgr: np.ndarray):
    """Fallback using Haar Cascade to count faces when FER isn't available."""
    try:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        
        faces = []
        for (x, y, w, h) in rects:
            faces.append({
                "bbox": [int(x), int(y), int(w), int(h)],
                "top_emotion": "unknown",
                "confidence": 0.0
            })
        
        return {
            "faces_detected": len(faces),
            "faces": faces,
            "aggregated_emotions": {},
            "overall_top_emotion": None,
            "note": "Using Haar Cascade (FER not available)"
        }
    except Exception as e:
        print("[ERROR] face_count_fallback:", e)
        return {"faces_detected": 0, "faces": [], "error": str(e)}

@app.route("/test_yolo", methods=["POST"])
def test_yolo():
    """Simple endpoint to test YOLOv11 functionality"""
    if not YOLO_AVAILABLE:
        return jsonify({"ok": False, "error": "YOLOv11 not available"}), 400
    
    payload = request.get_json(silent=True) or {}
    data_url = payload.get("image")
    
    if not data_url:
        return jsonify({"ok": False, "error": "No image provided"}), 400
    
    frame = decode_base64_image(data_url)
    if frame is None:
        return jsonify({"ok": False, "error": "Invalid image"}), 400
    
    try:
        # Run YOLOv11 inference
        results = yolo_model(frame)
        
        # Process results
        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                class_name = r.names[class_id]
                
                detections.append({
                    "class": class_name,
                    "confidence": confidence,
                    "bbox": [float(x1), float(y1), float(x2), float(y2)]
                })
        
        # Save annotated image
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"yolo_test_{timestamp}.jpg"
        save_path = os.path.join(RESULTS_FOLDER, filename)
        
        # Draw detections on image
        for det in detections:
            x1, y1, x2, y2 = map(int, det["bbox"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{det['class']}: {det['confidence']:.2f}"
            cv2.putText(frame, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        cv2.imwrite(save_path, frame)
        
        return jsonify({
            "ok": True,
            "detections": detections,
            "total_objects": len(detections),
            "annotated_image": f"/static/results/{filename}"
        })
        
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

@app.route("/get_models", methods=["GET"])
def get_models():
    """Return information about available ML models"""
    return jsonify({
        "fer_available": FER_AVAILABLE,
        "yolo_available": YOLO_AVAILABLE,
        "yolo_model_name": "yolov11n.pt" if YOLO_AVAILABLE else None,
        "note": "YOLO model automatically downloads on first run"
    })

if __name__ == "__main__":
    # Run in debug for development
    app.run(host="0.0.0.0", port=5000, debug=True)