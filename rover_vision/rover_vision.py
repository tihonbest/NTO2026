#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NTO 2026/27 rover operator console (ROS 2 Jazzy, Qt, OpenCV)."""

import os
import sys
import math

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image, CompressedImage

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap, QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QSlider,
    QVBoxLayout, QHBoxLayout, QGridLayout, QFrame
)

CAMERA_TOPIC = os.getenv("NTO_CAMERA_TOPIC", "/camera1/image_raw")
COMPRESSED_TOPIC = os.getenv("NTO_COMPRESSED_TOPIC", "/image_raw/compressed")
CMD_VEL_TOPIC = os.getenv("NTO_CMD_VEL_TOPIC", "/cmd_vel")
USE_COMPRESSED = os.getenv("NTO_USE_COMPRESSED", "0") == "1"
MAX_LINEAR = 0.375
MAX_ANGULAR = 1.78
PUBLISH_HZ = 10.0


def classify_color(crop):
    """Estimate mineral color from the dominant saturated HSV hue."""
    if crop is None or crop.size == 0:
        return "Не определено"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    valid = (s > 65) & (v > 45)
    if np.count_nonzero(valid) < max(8, int(valid.size * 0.08)):
        return "Не определено"
    hues = h[valid]
    masks = {
        "Красный": (hues <= 10) | (hues >= 170),
        "Жёлтый": (hues >= 17) & (hues <= 36),
        "Зелёный": (hues >= 37) & (hues <= 88),
        "Синий": (hues >= 89) & (hues <= 135),
    }
    counts = {name: int(np.count_nonzero(mask)) for name, mask in masks.items()}
    name, count = max(counts.items(), key=lambda item: item[1])
    return name if count / len(hues) >= 0.42 else "Не определено"


def classify_shape(contour):
    """Heuristic silhouette classification; validate thresholds on simulator frames."""
    perimeter = cv2.arcLength(contour, True)
    area = cv2.contourArea(contour)
    if perimeter <= 0 or area <= 0:
        return "Не определено"
    x, y, w, h = cv2.boundingRect(contour)
    aspect = w / float(max(1, h))
    circularity = 4.0 * math.pi * area / (perimeter * perimeter)
    hull_area = max(1.0, cv2.contourArea(cv2.convexHull(contour)))
    solidity = area / hull_area
    vertices = len(cv2.approxPolyDP(contour, 0.035 * perimeter, True))

    if circularity >= 0.72 and 0.72 <= aspect <= 1.38:
        return "Полусфера"
    if vertices == 3:
        return "Пирамида"
    if 4 <= vertices <= 7 and solidity >= 0.88 and 0.48 <= aspect <= 2.1:
        return "Слиток"
    if vertices >= 5 and solidity >= 0.62:
        return "Кристалл"
    return "Не определено"


def detect_mineral(frame):
    """Select the eligible object's bbox centre nearest the image centre."""
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 65, 45]), np.array([180, 255, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    min_area = width * height * 0.005
    left, right = width * 0.30, width * 0.70
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        # Full-frame objects only; clipped objects are not required by the task.
        if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
            continue
        cx = x + w / 2.0
        if left <= cx <= right:
            candidates.append((abs(cx - width / 2.0), contour, (x, y, w, h)))

    if not candidates:
        return frame, "Объект не обнаружен", "Объект не обнаружен"

    _, contour, (x, y, w, h) = min(candidates, key=lambda item: item[0])
    color = classify_color(frame[y:y + h, x:x + w])
    shape = classify_shape(contour)
    annotated = frame.copy()
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (40, 220, 90), 3)
    # OpenCV Hershey fonts do not support Cyrillic and render Russian text as "?".
    # Draw the label with Qt, which uses a Unicode-capable system font.
    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    image = QImage(rgb.data, width, height, rgb.strides[0],
                   QImage.Format_RGB888).copy()
    painter = QPainter(image)
    painter.setRenderHint(QPainter.TextAntialiasing, True)
    painter.setPen(QColor(40, 220, 90))
    painter.setFont(QFont("Segoe UI", 14, QFont.DemiBold))
    painter.drawText(x, max(24, y - 10), f"{color} / {shape}")
    painter.end()
    rgba = image.convertToFormat(QImage.Format_RGBA8888)
    pixels = np.frombuffer(rgba.bits(), np.uint8).reshape(height, width, 4)
    annotated = cv2.cvtColor(pixels, cv2.COLOR_RGBA2BGR)
    return annotated, color, shape


class FrameRelay(QWidget):
    frame = Signal(object)


class RosBridge(Node):
    def __init__(self, relay):
        super().__init__("nto_rover_operator")
        self.relay = relay
        self.publisher = self.create_publisher(Twist, CMD_VEL_TOPIC, 10)
        if USE_COMPRESSED:
            self.subscription = self.create_subscription(
                CompressedImage, COMPRESSED_TOPIC, self.on_compressed, 10)
            self.get_logger().info(f"Compressed camera: {COMPRESSED_TOPIC}")
        else:
            self.subscription = self.create_subscription(
                Image, CAMERA_TOPIC, self.on_raw, 10)
            self.get_logger().info(f"Raw camera: {CAMERA_TOPIC}")
        self.get_logger().info(f"Velocity topic: {CMD_VEL_TOPIC}")

    def on_compressed(self, msg):
        frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            self.relay.frame.emit(frame)

    def on_raw(self, msg):
        try:
            channels = {"bgr8": 3, "rgb8": 3, "bgra8": 4,
                        "rgba8": 4, "mono8": 1}
            encoding = msg.encoding.lower()
            if encoding not in channels:
                return
            count = channels[encoding]
            rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
            packed = rows[:, :msg.width * count]
            if count == 1:
                frame = cv2.cvtColor(packed.reshape(msg.height, msg.width),
                                     cv2.COLOR_GRAY2BGR)
            else:
                frame = packed.reshape(msg.height, msg.width, count)
                conversions = {
                    "rgb8": cv2.COLOR_RGB2BGR,
                    "rgba8": cv2.COLOR_RGBA2BGR,
                    "bgra8": cv2.COLOR_BGRA2BGR,
                }
                if encoding in conversions:
                    frame = cv2.cvtColor(frame, conversions[encoding])
            self.relay.frame.emit(frame.copy())
        except Exception as exc:
            self.get_logger().warning(f"Image conversion failed: {exc}")

    def send_velocity(self, linear, angular):
        command = Twist()
        command.linear.x = float(linear)
        command.angular.z = float(angular)
        self.publisher.publish(command)

    def stop(self):
        self.send_velocity(0.0, 0.0)


class RosSpinThread(QThread):
    def __init__(self, executor):
        super().__init__()
        self.executor = executor

    def run(self):
        self.executor.spin()


class OperatorWindow(QMainWindow):
    def __init__(self, node):
        super().__init__()
        self.node = node
        self.pressed = set()
        self.latest_frame = None
        self.setWindowTitle("NTO 2026/27 — Управление ровером")
        self.resize(1180, 760)
        self.setMinimumSize(900, 620)
        self.setFocusPolicy(Qt.StrongFocus)
        self.build_ui()

        self.frame_timer = QTimer(self)
        self.frame_timer.timeout.connect(self.refresh_frame)
        self.frame_timer.start(40)
        self.command_timer = QTimer(self)
        self.command_timer.timeout.connect(self.publish_motion)
        self.command_timer.start(round(1000 / PUBLISH_HZ))

    def build_ui(self):
        root = QWidget()
        root.setStyleSheet("""
            QWidget {
                background: #f0f0f0;
                color: #202020;
                font-family: "Segoe UI";
                font-size: 10pt;
            }
            QLabel#heading {
                font-size: 18px;
                font-weight: 600;
                color: #202020;
            }
            QLabel#muted {
                color: #606060;
            }
            QFrame#panel {
                background: #ffffff;
                border: 1px solid #d1d1d1;
                border-radius: 0px;
            }
            QPushButton {
                background: #e1e1e1;
                color: #202020;
                border: 1px solid #adadad;
                border-radius: 0px;
                padding: 6px 12px;
            }
            QPushButton:hover {
                background: #e5f1fb;
                border-color: #0078d7;
            }
            QPushButton:pressed {
                background: #cce4f7;
            }
            QSlider::groove:horizontal {
                height: 4px;
                background: #c8c8c8;
                border: 1px solid #b5b5b5;
            }
            QSlider::handle:horizontal {
                background: #0078d7;
                border: 1px solid #0063b1;
                width: 12px;
                margin: -6px 0;
                border-radius: 0px;
            }
        """)
        self.setCentralWidget(root)
        main = QVBoxLayout(root)
        main.setContentsMargins(22, 18, 22, 18)
        main.setSpacing(14)
        header = QHBoxLayout()
        title = QLabel("ЛУННЫЙ РОВЕР")
        title.setObjectName("heading")
        subtitle = QLabel("НТО · Аэрокосмические системы · Инженер-программист")
        subtitle.setObjectName("muted")
        header.addWidget(title)
        header.addStretch()
        header.addWidget(subtitle)
        main.addLayout(header)

        content = QHBoxLayout()
        content.setSpacing(14)
        main.addLayout(content, 1)
        camera_panel = QFrame()
        camera_panel.setObjectName("panel")
        camera_layout = QVBoxLayout(camera_panel)
        camera_layout.setContentsMargins(14, 14, 14, 14)
        camera_layout.addWidget(QLabel("КАМЕРА РОВЕРА"))
        self.camera_view = QLabel("Ожидание изображения камеры…")
        self.camera_view.setAlignment(Qt.AlignCenter)
        self.camera_view.setMinimumSize(560, 420)
        self.camera_view.setStyleSheet("background:#202020; border:1px solid #a0a0a0; border-radius:0px; color:#ffffff;")
        camera_layout.addWidget(self.camera_view, 1)
        hint = QLabel("Центральная полоса 40% · минимальная площадь объекта 0,5% кадра")
        hint.setObjectName("muted")
        camera_layout.addWidget(hint)
        content.addWidget(camera_panel, 3)

        side = QVBoxLayout()
        side.setSpacing(14)
        content.addLayout(side, 2)
        info = QFrame()
        info.setObjectName("panel")
        info_layout = QVBoxLayout(info)
        info_layout.setContentsMargins(16, 16, 16, 16)
        info_layout.addWidget(QLabel("РАСПОЗНАВАНИЕ"))
        info_layout.addWidget(QLabel("Цвет минерала"))
        self.color_label = QLabel("Объект не обнаружен")
        info_layout.addWidget(self.color_label)
        info_layout.addWidget(QLabel("Тип минерала"))
        self.type_label = QLabel("Объект не обнаружен")
        for label in (self.color_label, self.type_label):
            label.setStyleSheet("font-size:15px; font-weight:600; padding:8px; background:#f7f7f7; color:#202020; border:1px solid #d1d1d1; border-radius:0px;")
        info_layout.addWidget(self.type_label)
        side.addWidget(info)

        controls = QFrame()
        controls.setObjectName("panel")
        c = QVBoxLayout(controls)
        c.setContentsMargins(16, 16, 16, 16)
        c.addWidget(QLabel("СКОРОСТИ"))
        c.addWidget(QLabel("Линейная скорость"))
        self.linear_slider = QSlider(Qt.Horizontal)
        self.linear_slider.setRange(0, round(MAX_LINEAR * 1000))
        self.linear_slider.setValue(150)
        c.addWidget(self.linear_slider)
        self.linear_value = QLabel()
        c.addWidget(self.linear_value)
        c.addWidget(QLabel("Угловая скорость"))
        self.angular_slider = QSlider(Qt.Horizontal)
        self.angular_slider.setRange(0, round(MAX_ANGULAR * 100))
        self.angular_slider.setValue(70)
        c.addWidget(self.angular_slider)
        self.angular_value = QLabel()
        c.addWidget(self.angular_value)
        self.linear_slider.valueChanged.connect(self.update_speed_labels)
        self.angular_slider.valueChanged.connect(self.update_speed_labels)
        side.addWidget(controls)

        drive = QFrame()
        drive.setObjectName("panel")
        d = QGridLayout(drive)
        d.setContentsMargins(16, 16, 16, 16)
        d.addWidget(QLabel("УПРАВЛЕНИЕ · УДЕРЖИВАЙТЕ КЛАВИШУ"), 0, 0, 1, 3)
        for text, key, row, col in [
            ("W  ↑", Qt.Key_W, 1, 1), ("A  ←", Qt.Key_A, 2, 0),
            ("S  ↓", Qt.Key_S, 2, 1), ("D  →", Qt.Key_D, 2, 2)
        ]:
            button = QPushButton(text)
            button.setMinimumHeight(42)
            button.clicked.connect(lambda checked=False, k=key: self.toggle_key(k))
            d.addWidget(button, row, col)
        stop = QPushButton("СТОП")
        stop.setStyleSheet("background:#f4dddd; color:#8b0000; border:1px solid #c08080; border-radius:0px; font-weight:600;")
        stop.clicked.connect(self.stop_motion)
        d.addWidget(stop, 3, 0, 1, 3)
        side.addWidget(drive)
        side.addStretch()
        status = QLabel(f"ROS 2 · публикация команд: {CMD_VEL_TOPIC}")
        status.setObjectName("muted")
        main.addWidget(status)
        self.update_speed_labels()

    def update_speed_labels(self):
        self.linear_value.setText(f"{self.linear_slider.value() / 1000:.3f} м/с")
        self.angular_value.setText(f"{self.angular_slider.value() / 100:.2f} рад/с")

    def toggle_key(self, key):
        if key in self.pressed:
            self.pressed.remove(key)
        else:
            self.pressed.add(key)
        self.publish_motion()

    def keyPressEvent(self, event):
        if event.isAutoRepeat():
            return
        if event.key() in (Qt.Key_W, Qt.Key_A, Qt.Key_S, Qt.Key_D):
            self.pressed.add(event.key())
            self.publish_motion()
            event.accept()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.isAutoRepeat():
            return
        self.pressed.discard(event.key())
        self.publish_motion()
        event.accept()

    def publish_motion(self):
        forward, backward = Qt.Key_W in self.pressed, Qt.Key_S in self.pressed
        left, right = Qt.Key_A in self.pressed, Qt.Key_D in self.pressed
        linear = 0.0 if forward == backward else self.linear_slider.value() / 1000 * (1 if forward else -1)
        angular = 0.0 if left == right else self.angular_slider.value() / 100 * (1 if left else -1)
        self.node.send_velocity(linear, angular)

    def stop_motion(self):
        self.pressed.clear()
        self.node.stop()

    def on_frame(self, frame):
        self.latest_frame = frame

    def refresh_frame(self):
        if self.latest_frame is None:
            return
        annotated, color, shape = detect_mineral(self.latest_frame)
        self.color_label.setText(color)
        self.type_label.setText(shape)
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        h, w, channels = rgb.shape
        image = QImage(rgb.data, w, h, channels * w, QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image)
        self.camera_view.setPixmap(pixmap.scaled(
            self.camera_view.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh_frame()

    def closeEvent(self, event):
        self.stop_motion()
        self.command_timer.stop()
        self.frame_timer.stop()
        event.accept()


def main():
    rclpy.init(args=None)
    app = QApplication(sys.argv)
    relay = FrameRelay()
    node = RosBridge(relay)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = RosSpinThread(executor)
    window = OperatorWindow(node)
    relay.frame.connect(window.on_frame)
    spin_thread.start()
    window.show()
    try:
        return app.exec()
    finally:
        window.stop_motion()
        executor.shutdown()
        spin_thread.wait(2000)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
