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

        # --- 1. 获取包的安装路径 (share 目录) ---
        try:
            package_share_dir = get_package_share_directory('ros2_fall')
        except Exception as e:
            self.get_logger().error(f"无法找到包路径: {str(e)}")
            return

        # --- 2. 拼接模型的绝对路径 ---
        # 假设你把这些文件都放在了 ros2_fall/models/ 目录下
        yolo_path = os.path.join(package_share_dir, 'models', 'yolov8n-pose.pt')
        svm_path = os.path.join(package_share_dir, 'models', 'fall_svm_model.pkl')
        scaler_path = os.path.join(package_share_dir, 'models', 'scaler.pkl')

        # --- 3. 加载模型 (带错误检查) ---
        try:
            self.get_logger().info(f"加载 YOLO 模型: {yolo_path}")
            self.yolo_model = YOLO(yolo_path)
            
            self.get_logger().info(f"加载 SVM 模型: {svm_path}")
            self.svm_clf = joblib.load(svm_path)
            
            self.get_logger().info(f"加载标准化器: {scaler_path}")
            self.scaler = joblib.load(scaler_path)
        except Exception as e:
            self.get_logger().error(f"模型加载失败: {str(e)}")
            self.get_logger().error("请确保模型文件已放入 ros2_fall/models 目录并重新 colcon build")
            return

        # --- 4. 创建发布器 ---
        self.pub = self.create_publisher(String, '/fall_status', 10)

        # --- 5. 打开摄像头 ---
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.get_logger().error("无法打开摄像头！")
            return

        self.prev_centroid = None

        # --- 6. 定时器，10ms 执行一次检测 ---
        self.timer = self.create_timer(0.01, self.detect_callback)

    def detect_callback(self):
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().warning("无法读取视频帧")
            return

        # YOLO 检测
        results = self.yolo_model(frame, verbose=False, conf=0.5)

        for r in results:
            if r.keypoints is not None and len(r.boxes) > 0:
                # 获取第一个检测到的人
                box = r.boxes[0].xywh[0].cpu().numpy()
                w, h = box[2], box[3]

                # 宽高比
                aspect_ratio = w / (h + 1e-6)

                # 质心速度
                centroid = np.array([box[0], box[1]])
                velocity = 0
                if self.prev_centroid is not None:
                    velocity = np.linalg.norm(centroid - self.prev_centroid)
                self.prev_centroid = centroid

                # 关键点特征 (xyn 表示归一化后的坐标)
                kpts = r.keypoints.xyn[0].cpu().numpy().flatten().tolist()

                # YOLOv8-pose 有 17 个关键点，每个点 x,y 坐标，共 34 个特征
                if len(kpts) == 34:
                    # 组合特征向量 [宽高比, 速度, 34个关键点坐标]
                    feat_vector = np.array([[aspect_ratio, velocity] + kpts])
                    
                    try:
                        feat_scaled = self.scaler.transform(feat_vector)
                        prediction = self.svm_clf.predict(feat_scaled)[0]
                        prob = self.svm_clf.predict_proba(feat_scaled)[0][1]

                        # 发布 ROS2 消息
                        msg = String()
                        msg.data = f"{prediction},{prob:.2f}"
                        self.pub.publish(msg)

                        # 绘制框和状态
                        color = (0, 0, 255) if prediction == 1 else (0, 255, 0)
                        status = "FALL DETECTED!" if prediction == 1 else "Normal"
                        
                        # 获取边界框坐标
                        x1, y1, x2, y2 = r.boxes[0].xyxy[0].cpu().numpy()
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                        cv2.putText(frame, f"{status} ({prob:.2f})", (int(x1), int(y1)-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    except Exception as e:
                        self.get_logger().error(f"预测过程出错: {str(e)}")

        # 显示视频
        cv2.imshow('Fall Detection', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            self.get_logger().info("手动退出检测")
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
        node.get_logger().info("键盘中断，正在关闭...")
    finally:
        # 确保资源释放
        if hasattr(node, 'cap'):
            node.cap.release()
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
