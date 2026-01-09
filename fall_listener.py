#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ROS2 节点：跌倒状态订阅
功能：
1. 订阅 /fall_status 话题
2. 打印实时跌倒检测结果和概率
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

class FallListenerNode(Node):
    def __init__(self):
        super().__init__('fall_listener')
        self.get_logger().info("跌倒订阅节点启动...")

        # 创建订阅器
        self.sub = self.create_subscription(
            String,
            '/fall_status',
            self.fall_callback,
            10
        )

    def fall_callback(self, msg):
        # 解析消息
        try:
            status, prob = msg.data.split(',')
            status = "FALL" if status == "1" else "Normal"
            self.get_logger().info(f"检测结果: {status}, 概率: {prob}")
        except Exception as e:
            self.get_logger().warn(f"解析消息失败: {msg.data}, 错误: {e}")

def main(args=None):
    rclpy.init(args=args)
    node = FallListenerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

