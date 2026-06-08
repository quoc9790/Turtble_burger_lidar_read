#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from rclpy.qos import qos_profile_sensor_data
import math
     
class ReadLidar(Node): # MODIFY NAME
    def __init__(self):
            
            super().__init__("read_lidar") # MODIFY NAME
           
             # Subscription với QoS chuẩn sensor data (BEST_EFFORT-like)
            self.create_subscription(LaserScan, '/scan', self.scan_callback, qos_profile=qos_profile_sensor_data)
            self.get_logger().info("read_lidar node started with qos_profile_sensor_data")

    def scan_callback(self, msg):
        angle = msg.angle_min
        for r in msg.ranges:

            # bỏ giá trị lỗi
            if math.isinf(r) or math.isnan(r):
                angle += msg.angle_increment
                continue

            # tính toạ độ vật so với robot
            x = r * math.cos(angle)
            y = r * math.sin(angle)

            # chỉ in vật trong phạm vi 1.5m phía trước
            if abs(angle) < 0.3 and r < 1.5:
                self.get_logger().info(f"Vật ở: x={x:.2f} m, y={y:.2f} m")

            angle += msg.angle_increment
     
     
def main(args=None):
    rclpy.init(args=args)
    node = ReadLidar() # MODIFY NAME
    rclpy.spin(node)
    rclpy.shutdown()
     
if __name__ == "__main__":
        main()
