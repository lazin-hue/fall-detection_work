#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

import cv2
import numpy as np
import joblib
import os
from ultralytics import YOLO
from ament_index_python.packages import get_package_share_directory

class FallDetectorNode(Node):
    def __init__(self):
        super().__init__('fall_detector')
        self.get_logger().info("正在初始化跌倒检测节点...")

        # --- 1. 定位并加载模型 ---
        try:
            package_share_dir = get_package_share_directory('ros2_fall')
            yolo_path = os.path.join(package_share_dir, 'models', 'yolov8n-pose.pt')
            svm_path = os.path.join(package_share_dir, 'models', 'fall_svm_model.pkl')
            scaler_path = os.path.join(package_share_dir, 'models', 'scaler.pkl')

            self.yolo_model = YOLO(yolo_path)
            self.svm_clf = joblib.load(svm_path)
            self.scaler = joblib.load(scaler_path)
            self.get_logger().info("所有模型加载成功！")
        except Exception as e:
            self.get_logger().error(f"初始化失败: {str(e)}")
            return

        # --- 2. ROS2 发布器 ---
        self.pub = self.create_publisher(String, '/fall_status', 10)

        # --- 3. 摄像头设置 ---
        # 如果 0 打不开，请尝试 2
        self.cap = cv2.VideoCapture(0)
        self.prev_centroid = None

        # --- 4. 定时器 (约 30 FPS) ---
        self.timer = self.create_timer(0.03, self.detect_callback)

    def detect_callback(self):
        ret, frame = self.cap.read()
        if not ret:
            return

        # 使用 YOLO 预测
        results = self.yolo_model(frame, verbose=False, conf=0.5)
        
        # --- 核心修改：使用 YOLO 自带的 plot() 绘制骨架和框 ---
        # 这会自动画出所有检测到的关键点和连线
        annotated_frame = results[0].plot()

        for r in results:
            if r.keypoints is not None and len(r.boxes) > 0:
                # 提取特征进行 SVM 预测
                box = r.boxes[0].xywh[0].cpu().numpy()
                w, h = box[2], box[3]
                aspect_ratio = w / (h + 1e-6)

                centroid = np.array([box[0], box[1]])
                velocity = 0
                if self.prev_centroid is not None:
                    velocity = np.linalg.norm(centroid - self.prev_centroid)
                self.prev_centroid = centroid

                kpts = r.keypoints.xyn[0].cpu().numpy().flatten().tolist()

                if len(kpts) == 34:
                    feat_vector = np.array([[aspect_ratio, velocity] + kpts])
                    feat_scaled = self.scaler.transform(feat_vector)
                    prediction = self.svm_clf.predict(feat_scaled)[0]
                    prob = self.svm_clf.predict_proba(feat_scaled)[0][1]

                    # 发布结果
                    msg = String()
                    msg.data = f"{prediction},{prob:.2f}"
                    self.pub.publish(msg)

                    # 在 annotated_frame 上额外添加我们的预测状态
                    color = (0, 0, 255) if prediction == 1 else (0, 255, 0)
                    status_text = "STATUS: FALL!" if prediction == 1 else "STATUS: Normal"
                    
                    # 在画面左上角显示最终判定结果
                    cv2.putText(annotated_frame, f"{status_text} ({prob:.2f})", (30, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

        # 显示带有骨架和判定结果的画面
        cv2.imshow('Fall Detection (YOLOv8 + SVM)', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            self.cleanup()

    def cleanup(self):
        self.cap.release()
        cv2.destroyAllWindows()
        rclpy.shutdown()

def main(args=None):
    rclpy.init(args=args)
    node = FallDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cleanup()
        node.destroy_node()

if __name__ == '__main__':
    main()
