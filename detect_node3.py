#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

import cv2
import numpy as np
import joblib
import os
import glob
from ultralytics import YOLO
from ament_index_python.packages import get_package_share_directory

class FallDetectorNode(Node):
    def __init__(self):
        super().__init__('fall_detector')
        self.get_logger().info("初始化批量视频检测节点...")

        # --- 1. 加载模型 ---
        try:
            package_share_dir = get_package_share_directory('ros2_fall')
            yolo_path = os.path.join(package_share_dir, 'models', 'yolov8n-pose.pt')
            svm_path = os.path.join(package_share_dir, 'models', 'fall_svm_model_new.pkl')
            scaler_path = os.path.join(package_share_dir, 'models', 'scaler_new.pkl')

            self.yolo_model = YOLO(yolo_path)
            self.svm_clf = joblib.load(svm_path)
            self.scaler = joblib.load(scaler_path)
        except Exception as e:
            self.get_logger().error(f"模型加载失败: {e}")
            return

        # --- 2. 获取所有视频文件 (包含子目录) ---
        video_root = os.path.join(package_share_dir, 'new_video')
        search_path = os.path.join(video_root, '**', '*.mp4')
        self.video_list = sorted(glob.glob(search_path, recursive=True))
        self.current_video_idx = 0

        if not self.video_list:
            self.get_logger().error(f"在 {video_root} 未找到任何视频文件！")
            return
        
        self.get_logger().info(f"共发现 {len(self.video_list)} 个测试视频")
        self.load_video()

        # --- 3. 初始化 ---
        self.pub = self.create_publisher(String, '/fall_status', 10)
        self.prev_centroid = None

        # --- 4. 滑动窗口 + 阈值设置 ---
        self.window_size = 5           # 最近几帧投票
        self.fall_threshold = 5        # 连续跌倒帧 >= 3 才算真正跌倒
        self.pred_window = []

        self.speed_threshold = 2.0     # 质心速度阈值，低于此速度不立即判跌倒

        # --- 5. 定时器 ---
        self.timer = self.create_timer(0.03, self.detect_callback)

    def load_video(self):
        """加载当前索引的视频"""
        if self.current_video_idx < len(self.video_list):
            video_path = self.video_list[self.current_video_idx]
            self.cap = cv2.VideoCapture(video_path)
            self.get_logger().info(f"▶️ 正在播放 [{self.current_video_idx + 1}/{len(self.video_list)}]: {video_path}")
            return True
        return False

    def detect_callback(self):
        ret, frame = self.cap.read()
        
        if not ret:
            # 当前视频结束，尝试载入下一个
            self.current_video_idx += 1
            self.cap.release()
            if not self.load_video():
                self.get_logger().info("✅ 所有视频检测完成！")
                self.cleanup()
            return

        results = self.yolo_model(frame, verbose=False, conf=0.5)
        annotated_frame = results[0].plot()

        video_path = self.video_list[self.current_video_idx]
        file_info = os.path.relpath(video_path, get_package_share_directory('ros2_fall'))

        for r in results:
            if r.keypoints is not None and len(r.boxes) > 0:
                # --- 提取 SVM 特征 ---
                box = r.boxes[0].xywh[0].cpu().numpy()
                w, h = box[2], box[3]
                aspect_ratio = w / (h + 1e-6)

                centroid = np.array([box[0], box[1]])
                velocity = np.linalg.norm(centroid - self.prev_centroid) if self.prev_centroid is not None else 0.0
                self.prev_centroid = centroid

                kpts = r.keypoints.xyn[0].cpu().numpy().flatten().tolist()
                if len(kpts) != 34:
                    continue

                feat_vector = np.array([[aspect_ratio, velocity] + kpts])
                feat_scaled = self.scaler.transform(feat_vector)
                prediction = self.svm_clf.predict(feat_scaled)[0]
                prob = self.svm_clf.predict_proba(feat_scaled)[0][1]

                # --- 滑动窗口投票机制 ---
                self.pred_window.append(prediction)
                if len(self.pred_window) > self.window_size:
                    self.pred_window.pop(0)

                fall_count = sum(self.pred_window)

                # --- 最终判定 ---
                if fall_count >= self.fall_threshold and velocity > self.speed_threshold:
                    final_status = 1
                else:
                    final_status = 0

                # --- 绘制和发布 ---
                color = (0, 0, 255) if final_status == 1 else (0, 255, 0)
                status_text = "FALL!" if final_status == 1 else "Normal"

                cv2.putText(annotated_frame, f"TEST: {status_text} ({prob:.2f})", (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)

                msg = String()
                msg.data = f"{final_status},{prob:.2f}"
                self.pub.publish(msg)

        # 文件名显示
        cv2.putText(annotated_frame, f"File: {file_info}", (10, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow('Batch Fall Detection', annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            self.cleanup()

    def cleanup(self):
        if hasattr(self, 'cap') and self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        rclpy.shutdown()

def main(args=None):
    rclpy.init(args=args)
    node = FallDetectorNode()
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    finally:
        node.destroy_node()

if __name__ == '__main__':
    main()

