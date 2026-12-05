import sys
import cv2
import time
import numpy as np
import psutil
import GPUtil
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QLabel, QPushButton, QFrame, QInputDialog, QMessageBox, QGridLayout
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QFont

from detection.yolo_detector import YoloDetector
from heatmap.generator import HeatmapGenerator
from behavior.optical_flow import BehaviorAnalyzer
from behavior.pressure import PressureEngine
from alerts.manager import AlertManager

class VideoProcessorThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)
    update_data_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)
    
    def __init__(self, source=0):
        super().__init__()
        self.source = source
        self._run_flag = True
        self.show_pressure = False
        
    def set_source(self, new_source):
        self.source = new_source
        
    def toggle_pressure(self):
        self.show_pressure = not self.show_pressure
        return self.show_pressure
        
    def run(self):
        print("Initializing models...")
        detector = YoloDetector()
        analyzer = BehaviorAnalyzer()
        alert_manager = AlertManager()
        pressure_engine = PressureEngine()
        
        # Determine source
        src = self.source
        if str(src).isdigit():
            src = int(src)
        else:
            import os
            if isinstance(src, str):
                # If it's not an absolute path, try to find it in the app's directory
                if not os.path.isabs(src):
                    app_dir = os.path.dirname(os.path.abspath(__file__))
                    potential_path = os.path.join(app_dir, src)
                    if os.path.exists(potential_path):
                        src = potential_path
            
        cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) and src == 0 else cv2.VideoCapture(src)
        
        if not cap.isOpened() or not cap.read()[0]:
            print(f"Error opening source: {src}")
            if src == 0:
                print("Falling back to youtube_sample.mp4...")
                self.error_signal.emit("Webcam not found. Falling back to YouTube sample video.")
                src = "youtube_sample.mp4"
                cap = cv2.VideoCapture(src)
                if not cap.isOpened() or not cap.read()[0]:
                    self.error_signal.emit("Error: Could not open YouTube sample video either.")
                    return
            else:
                self.error_signal.emit(f"Error opening source: {src}")
                return
                
        # Target dimensions for processing
        target_w = 640
        ret, frame = cap.read()
        if not ret:
            print("Could not read frame")
            return
            
        frame = cv2.resize(frame, (target_w, int(frame.shape[0] * (target_w / frame.shape[1]))))
        h, w = frame.shape[:2]
        
        prev_time = time.time()
        frame_counter = 0
        boxes = []
        count = 0
        
        while self._run_flag:
            ret, frame = cap.read()
            if not ret:
                # If video file ends, we can loop it or stop
                if isinstance(src, str):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    break
                    
            frame = cv2.resize(frame, (target_w, int(frame.shape[0] * (target_w / frame.shape[1]))))
            
            frame_counter += 1
            if frame_counter % 3 == 0 or len(boxes) == 0:
                boxes = detector.detect(frame)
                count = len(boxes)
                
            avg_speed, dir_variance, flow_mag = analyzer.analyze(frame)
            state = alert_manager.update(count, avg_speed, dir_variance)
            
            # Generate pressure map
            colored_pressure, p_mask, crush_risk = pressure_engine.generate_pressure_map(frame.shape, boxes, flow_mag)
            
            if self.show_pressure:
                output_frame = frame.copy()
                for (x1, y1, x2, y2) in boxes:
                    cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 255, 0), 1)
                    
                # Apply pressure overlay.
                # Since we use INFERNO colormap, areas with 0 pressure are black (0,0,0)
                # Adding it to the original frame will naturally highlight high pressure areas.
                output_frame = cv2.addWeighted(output_frame, 1.0, colored_pressure, 0.8, 0)
                
            else:
                output_frame = frame.copy()
                for (x1, y1, x2, y2) in boxes:
                    cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # FPS Calculation
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time + 1e-6)
            prev_time = curr_time
            
            data = {
                "count": count,
                "speed": round(float(avg_speed), 2),
                "variance": round(float(dir_variance), 2),
                "state": state,
                "fps": round(float(fps), 1),
                "crush_risk": round(float(crush_risk), 1)
            }
            
            self.update_data_signal.emit(data)
            self.change_pixmap_signal.emit(output_frame)
            
            # Small sleep to prevent 100% CPU lock up
            if isinstance(src, str):
                time.sleep(0.03) # Cap video playback speed
            else:
                time.sleep(0.001)
                
        cap.release()
        
    def stop(self):
        self._run_flag = False
        self.wait()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Crowd Analytics Dashboard")
        self.resize(1000, 650)
        self.setup_ui()
        
        self.video_source = 0
        self.start_video_thread()
        self.setup_hardware_monitor()
        
    def setup_hardware_monitor(self):
        from PyQt6.QtCore import QTimer
        self.hw_timer = QTimer(self)
        self.hw_timer.timeout.connect(self.update_hardware_stats)
        self.hw_timer.start(2000) # Update every 2 seconds
        
    def update_hardware_stats(self):
        cpu_usage = psutil.cpu_percent()
        ram_usage = psutil.virtual_memory().percent
        self.lbl_cpu.setText(f"{cpu_usage}%")
        self.lbl_ram.setText(f"{ram_usage}%")
        
        gpus = GPUtil.getGPUs()
        if gpus:
            gpu_usage = f"{gpus[0].load * 100:.1f}%"
            self.lbl_gpu.setText(gpu_usage)
        else:
            self.lbl_gpu.setText("N/A")
        
    def setup_ui(self):
        # Set dark theme stylesheet
        self.setStyleSheet("""
            QMainWindow { background-color: #121212; }
            QLabel { color: #ffffff; }
            QFrame#StatCard { 
                background-color: #1e1e1e; 
                border-radius: 8px; 
                border: 1px solid #333;
            }
            QPushButton {
                background-color: #2c2c2c;
                color: white;
                border: 1px solid #444;
                padding: 10px;
                border-radius: 5px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #3d3d3d;
            }
            QPushButton#PrimaryBtn {
                background-color: #3f51b5;
                border: none;
            }
            QPushButton#PrimaryBtn:hover {
                background-color: #5c6bc0;
            }
        """)
        
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)
        
        # Left side: Video display
        video_layout = QVBoxLayout()
        self.image_label = QLabel("Loading Camera...")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background-color: #000; border-radius: 10px;")
        self.image_label.setMinimumSize(640, 480)
        video_layout.addWidget(self.image_label, stretch=1)
        
        # Controls under video
        controls_layout = QHBoxLayout()
        self.btn_pressure = QPushButton("Pressure Map: OFF")
        self.btn_pressure.clicked.connect(self.toggle_pressure)
        
        self.btn_switch = QPushButton("Switch Camera")
        self.btn_switch.setObjectName("PrimaryBtn")
        self.btn_switch.clicked.connect(self.switch_camera)
        
        controls_layout.addWidget(self.btn_pressure)
        controls_layout.addWidget(self.btn_switch)
        video_layout.addLayout(controls_layout)
        
        main_layout.addLayout(video_layout, stretch=3)
        
        # Right side: Stats Dashboard
        stats_layout = QVBoxLayout()
        stats_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        # Header
        header = QLabel("Dashboard")
        font = QFont("Arial", 20, QFont.Weight.Bold)
        header.setFont(font)
        header.setContentsMargins(0, 0, 0, 15)
        stats_layout.addWidget(header)
        
        # Stat cards
        self.lbl_state = self.create_stat_card(stats_layout, "System Status", "WAITING")
        self.lbl_count = self.create_stat_card(stats_layout, "Live Crowd Count", "0")
        self.lbl_speed = self.create_stat_card(stats_layout, "Avg Motion Velocity", "0.0")
        self.lbl_fps = self.create_stat_card(stats_layout, "System FPS", "0.0")
        self.lbl_risk = self.create_stat_card(stats_layout, "Crush Risk", "0%")
        self.lbl_cpu = self.create_stat_card(stats_layout, "CPU Utilization", "0%")
        self.lbl_ram = self.create_stat_card(stats_layout, "RAM Utilization", "0%")
        self.lbl_gpu = self.create_stat_card(stats_layout, "GPU Utilization", "N/A")
        
        stats_layout.addStretch()
        main_layout.addLayout(stats_layout, stretch=1)
        
    def create_stat_card(self, parent_layout, title, default_val):
        card = QFrame()
        card.setObjectName("StatCard")
        layout = QVBoxLayout(card)
        
        lbl_title = QLabel(title)
        lbl_title.setStyleSheet("color: #aaaaaa; font-size: 14px;")
        
        lbl_val = QLabel(default_val)
        lbl_val.setStyleSheet("font-size: 24px; font-weight: bold;")
        
        layout.addWidget(lbl_title)
        layout.addWidget(lbl_val)
        parent_layout.addWidget(card)
        
        return lbl_val

    def start_video_thread(self):
        self.thread = VideoProcessorThread(self.video_source)
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.update_data_signal.connect(self.update_stats)
        self.thread.error_signal.connect(self.show_error)
        self.thread.start()
        
    def show_error(self, message):
        # We can also update the loading label
        self.image_label.setText(f"Camera Error\n{message}")
        QMessageBox.warning(self, "Video Source Error", message)
        
    def update_image(self, cv_img):
        # Convert from OpenCV BGR to QPixmap
        h, w, ch = cv_img.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(cv_img.data, w, h, bytes_per_line, QImage.Format.Format_BGR888)
        p = convert_to_Qt_format.scaled(self.image_label.width(), self.image_label.height(), Qt.AspectRatioMode.KeepAspectRatio)
        self.image_label.setPixmap(QPixmap.fromImage(p))
        
    def update_stats(self, data):
        self.lbl_count.setText(str(data["count"]))
        self.lbl_speed.setText(f"{data['speed']} px/s")
        self.lbl_fps.setText(str(data["fps"]))
        
        crush_risk = data.get("crush_risk", 0)
        self.lbl_risk.setText(f"{crush_risk}%")
        if crush_risk > 50.0:
            self.lbl_risk.setStyleSheet("font-size: 24px; font-weight: bold; color: #f44336;")
        elif crush_risk > 20.0:
            self.lbl_risk.setStyleSheet("font-size: 24px; font-weight: bold; color: #ff9800;")
        else:
            self.lbl_risk.setStyleSheet("font-size: 24px; font-weight: bold; color: #ffffff;")
        
        state = data["state"]
        self.lbl_state.setText(state)
        if state == "NORMAL":
            self.lbl_state.setStyleSheet("font-size: 24px; font-weight: bold; color: #4caf50;")
        elif state == "WARNING":
            self.lbl_state.setStyleSheet("font-size: 24px; font-weight: bold; color: #ff9800;")
        elif state == "CRITICAL":
            self.lbl_state.setStyleSheet("font-size: 24px; font-weight: bold; color: #f44336;")
            
    def toggle_pressure(self):
        if hasattr(self, 'thread'):
            is_on = self.thread.toggle_pressure()
            self.btn_pressure.setText(f"Pressure Map: {'ON' if is_on else 'OFF'}")
            
    def switch_camera(self):
        text, ok = QInputDialog.getText(self, 'Switch Camera', 'Enter camera index (e.g. 0), video path, or IP Camera Stream (RTSP/HTTP):')
        if ok and text:
            text = text.strip().strip('"\'')
            # Re-start thread with new source
            self.thread.stop()
            self.video_source = text
            self.start_video_thread()
            
    def closeEvent(self, event):
        if hasattr(self, 'thread'):
            self.thread.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
