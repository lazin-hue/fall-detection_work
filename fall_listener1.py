#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

class FallListener(Node):
    def __init__(self):
        super().__init__('fall_listener')
        self.subscription = self.create_subscription(
            String,
            '/fall_status',
            self.listener_callback,
            10)
        self.get_logger().info('跌倒检测订阅端已启动，正在监听数据...')

    def listener_callback(self, msg):
        try:
            # 解析数据 "prediction,probability"
            data = msg.data.split(',')
            prediction = int(data[0])
            probability = float(data[1])

            if prediction == 1:
                # 使用红色高亮打印跌倒告警
                self.get_logger().warn(f"【 警报 】检测到跌倒! 概率: {probability:.2f}")
            else:
                # 使用普通信息打印正常状态
                self.get_logger().info(f"状态: 正常 (概率: {probability:.2f})")
                
        except Exception as e:
            self.get_logger().error(f'解析数据失败: {e}')

def main(args=None):
    rclpy.init(args=args)
    fall_listener = FallListener()
    try:
        rclpy.spin(fall_listener)
    except KeyboardInterrupt:
        pass
    finally:
        fall_listener.destroy_node()
        rclpy.shutdown()
