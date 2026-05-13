import os
import cv2
import torch
import numpy as np
import base64
import time
from datetime import datetime
from flask import Flask, Response, render_template_string, request
from flask_socketio import SocketIO
from pathlib import Path
from werkzeug.utils import secure_filename
import sys

# 1. YOLOv7 Yapılandırması
FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_coords
from utils.torch_utils import select_device

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ÇAKIŞMAYI ÖNLEMEK İÇİN ÖZEL AYAR
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading', manage_session=False)

# --- GLOBAL DURUMLAR ---
global_conf = 0.50
source_type = 'camera' 
video_path = None
is_active = True
last_card_time = 0
card_cooldown = 2.0

# --- MODEL YÜKLEME ---
device = select_device('0')
model = attempt_load('runs/train/sauvage_final_84k/weights/best.pt', map_location=device)
model.half()

# --- HTML ARAYÜZÜ ---
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Pro Sicht Web 2.0</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.0.1/socket.io.js"></script>
    <style>
        body { background: #0b1d31; color: white; font-family: 'Segoe UI', sans-serif; margin: 0; display: flex; flex-direction: column; align-items: center; }
        .header-container { text-align: center; margin-top: 15px; }
        .logo-img { max-width: 200px; height: auto; margin-bottom: 5px; display: block; margin: 0 auto; }
        .main-container { display: flex; gap: 20px; padding: 20px; max-width: 1300px; }
        .video-wrapper { position: relative; border: 4px solid #2c5e8c; border-radius: 12px; overflow: hidden; width: 720px; height: 480px; background: #000; }
        #video-feed { width: 100%; height: 100%; object-fit: cover; }
        .overlay { position: absolute; top: 0; left: 0; width: 100%; height: 100%; display: none; background: #000; flex-direction: column; justify-content: center; align-items: center; z-index: 10; }
        .controls { background: #162a44; padding: 20px; border-radius: 12px; width: 360px; border: 1px solid #2c5e8c; }
        .btn { width: 100%; padding: 10px; border: none; border-radius: 6px; font-weight: bold; cursor: pointer; margin-bottom: 10px; transition: 0.3s; }
        .mode-switch { display: flex; background: #0b1d31; border-radius: 8px; padding: 5px; margin-bottom: 15px; }
        .mode-btn { flex: 1; padding: 8px; border-radius: 6px; text-align: center; cursor: pointer; font-size: 14px; font-weight: bold; }
        .mode-btn.active { background: #4fc3f7; color: #0b1d31; }
        #detection-cards { margin-top: 15px; max-height: 400px; overflow-y: auto; }
        .card { background: #1e3d5f; border-left: 5px solid #00ff00; border-radius: 8px; padding: 10px; margin-bottom: 12px; }
        .card img { width: 100%; height: 160px; object-fit: cover; border-radius: 5px; }
    </style>
</head>
<body>
    <div class="header-container">
        <img class="logo-img" src="/prosicht.png">
        <h1 style="color: #4fc3f7; margin: 0; font-size: 22px;">PRO SICHT AI DASHBOARD 2.0</h1>
    </div>
    <div class="main-container">
        <div class="video-wrapper">
            <img id="video-feed" src="/video_feed">
            <div id="status-overlay" class="overlay"><h2 style="color: #ff4444;">DURDURULDU</h2></div>
        </div>
        <div class="controls">
            <div class="mode-switch">
                <div class="mode-btn {{ 'active' if mode == 'camera' else '' }}" onclick="changeMode('camera')">Canlı Kamera</div>
                <div id="mode-vid" class="mode-btn {{ 'active' if mode == 'video' else '' }}" onclick="changeMode('video')">Video Analiz</div>
            </div>
            
            {% if mode == 'camera' %}
            <button class="btn" onclick="toggleActive()" style="background: #ff4444; color: white;">KAMERAYI KAPAT/AÇ</button>
            {% else %}
            <input type="file" id="videoFile" accept="video/*" onchange="uploadVideo()" style="font-size: 12px; margin-bottom: 10px; color: white;">
            <button class="btn" onclick="toggleActive()" style="background: #ffa500; color: white;">BAŞLAT/DURAKLAT</button>
            {% endif %}

            <div style="margin-top: 15px; padding-top: 15px; border-top: 1px solid #2c5e8c;">
                <label>Threshold: %<span id="threshVal">50</span></label>
                <input type="range" min="5" max="98" value="50" style="width:100%" oninput="updateThresh(this.value)">
            </div>
            <h3 style="border-bottom: 2px solid #2c5e8c; margin-top: 15px; font-size: 16px;">TESPİT GÜNLÜĞÜ</h3>
            <div id="detection-cards"></div>
        </div>
    </div>
    <script>
        var socket = io();
        function changeMode(m) { fetch('/set_mode/'+m).then(() => window.location.reload()); }
        function toggleActive() { socket.emit('toggle_active'); }
        function uploadVideo() {
            let file = document.getElementById('videoFile').files[0];
            let formData = new FormData();
            formData.append('video', file);
            fetch('/upload_video', {method: 'POST', body: formData}).then(() => window.location.reload());
        }
        function updateThresh(val) {
            document.getElementById('threshVal').innerText = val;
            socket.emit('update_threshold', {value: val});
        }
        socket.on('new_detection', function(data) {
            let container = document.getElementById('detection-cards');
            let cardHTML = `<div class="card"><img src="data:image/jpeg;base64,${data.image}"><div style="display:flex;justify-content:space-between;margin-top:5px;font-size:12px;"><span>🕒 ${data.time}</span><span style="color:#00ff00;">🎯 %${data.score}</span></div></div>`;
            container.insertAdjacentHTML('afterbegin', cardHTML);
            if (container.children.length > 5) container.lastChild.remove();
        });
        socket.on('overlay_toggle', function(data) {
            document.getElementById('status-overlay').style.display = data.active ? 'none' : 'flex';
        });
    </script>
</body>
</html>
"""

def get_frame():
    global global_conf, source_type, video_path, is_active, last_card_time
    
    if source_type == 'video' and video_path:
        cap = cv2.VideoCapture(video_path)
    else:
        cap = cv2.VideoCapture(2)
        if not cap.isOpened(): cap = cv2.VideoCapture(0)
    
    black_frame = np.zeros((480, 720, 3), dtype=np.uint8)

    while True:
        # BUTONLARIN ÇALIŞMASI İÇİN KISA BİR NEFES ALMA SÜRESİ
        time.sleep(0.01) 

        if not is_active:
            _, buffer = cv2.imencode('.jpg', black_frame)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            continue
            
        ret, frame = cap.read()
        if not ret:
            if source_type == 'video': cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue
            continue
        
        if source_type == 'camera': frame = cv2.flip(frame, 1)

        # Analiz
        img_input = cv2.resize(frame, (640, 640))
        img_input = img_input[:, :, ::-1].transpose(2, 0, 1)
        img_input = np.ascontiguousarray(img_input)
        img_input = torch.from_numpy(img_input).to(device).half() / 255.0
        if img_input.ndimension() == 3: img_input = img_input.unsqueeze(0)

        with torch.no_grad():
            pred = model(img_input)[0]
            pred = non_max_suppression(pred, global_conf, 0.45)

        current_time_sec = time.time()
        for i, det in enumerate(pred):
            if len(det):
                det[:, :4] = scale_coords(img_input.shape[2:], det[:, :4], frame.shape).round()
                for *xyxy, conf, cls in det:
                    if float(conf) >= global_conf:
                        cv2.rectangle(frame, (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3])), (0, 255, 0), 3)
                        if (current_time_sec - last_card_time) > card_cooldown:
                            _, buf = cv2.imencode('.jpg', frame)
                            img_b64 = base64.b64encode(buf).decode('utf-8')
                            socketio.emit('new_detection', {'time': datetime.now().strftime("%H:%M:%S"), 'score': f"{float(conf)*100:.1f}", 'image': img_b64})
                            last_card_time = current_time_sec

        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE, mode=source_type)

@app.route('/set_mode/<m>')
def set_mode(m):
    global source_type, is_active; source_type = m; is_active = True; return {"s":"ok"}

@app.route('/prosicht.png')
def logo():
    from flask import send_from_directory
    return send_from_directory(os.getcwd(), 'prosicht.png')

@app.route('/upload_video', methods=['POST'])
def upload_video():
    global video_path, source_type, is_active
    file = request.files.get('video')
    if file:
        filename = secure_filename(file.filename)
        video_path = os.path.abspath(os.path.join(app.config['UPLOAD_FOLDER'], filename))
        file.save(video_path); source_type = 'video'; is_active = True
        return {"status": "success"}
    return {"status": "error"}

@app.route('/video_feed')
def video_feed():
    return Response(get_frame(), mimetype='multipart/x-mixed-replace; boundary=frame')

@socketio.on('update_threshold')
def handle_threshold(data):
    global global_conf; global_conf = float(data['value']) / 100

@socketio.on('toggle_active')
def handle_toggle():
    global is_active; is_active = not is_active
    socketio.emit('overlay_toggle', {'active': is_active})

if __name__ == '__main__':
    # THREADED MODU ZORLUYORUZ
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, use_reloader=False)