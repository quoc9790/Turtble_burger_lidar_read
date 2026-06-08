#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from rclpy.qos import qos_profile_sensor_data
import math
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from tf_transformations import euler_from_quaternion    
import numpy as np 

class Controlaccel(Node): 
    def __init__(self):
        super().__init__("control_accel_node") 
        self.avoid_range = 1.0
        self.L = 0.05
        self.k_1 = 2.0
        self.k_2 = 1.0
        self.gamma = 1.0

        self.v_des = 0.1
        self.w_des = 0.0

        self.v_curr = 0.0 
        self.w_curr = 0.0
        self.theta = 0.0

        self.r_safe = 0.3
        
        # Khởi tạo các biến để tránh crash hệ thống khi chưa nhận được data
        self.has_obs = False
        self.p_robot = np.zeros((2, 1))
        self.p_local_obs = np.zeros((2, 1))
        self.p_obs_global = np.zeros((2, 1))

        # Subscribers & Publisher
        self.create_subscription(LaserScan, '/scan', self.scan_callback, qos_profile=qos_profile_sensor_data)
        self.odom_sub_1 = self.create_subscription(Odometry, "/odom", self.callback_odom, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        # Hẹn giờ chạy vòng lặp điều khiển chính (10Hz)
        self.create_timer(0.1, self.control_loop)

    def scan_callback(self, msg):
        obs_found = False
        angle = msg.angle_min
        min_r = float('inf')
        
        # Đổi 60 độ sang Radian để làm giới hạn góc quét
        angle_limit = math.radians(60) 

        for r in msg.ranges:
            if math.isinf(r) or math.isnan(r):
                angle += msg.angle_increment
                continue
            
            # CHUẨN HÓA GÓC VỀ [-pi, pi] ĐỂ KHÔNG BỊ MÙ BÊN PHẢI
            norm_angle = math.atan2(math.sin(angle), math.cos(angle))
            
            # CHỈ XÉT VẬT TRONG KHOẢNG ĐÚNG TỪ -60 ĐẾN 60 ĐỘ 
            # LỌC BỎ NHIỄU VÀ TỰ QUÉT TRÚNG KHUNG XE BẰNG ĐIỀU KIỆN r > 0.12
            if abs(norm_angle) <= angle_limit and 0.15 < r < self.avoid_range and r < min_r:       
                min_r = r
                self.x_local_obs = r * math.cos(angle)
                self.y_local_obs = r * math.sin(angle)
                self.p_local_obs = np.array([[self.x_local_obs],
                                             [self.y_local_obs]])
                obs_found = True

            angle += msg.angle_increment 
            
        if obs_found:
            self.has_obs = True
        else:
            self.has_obs = False
            
    def callback_odom(self, msg1: Odometry):
        # Toạ độ robot
        x_robot = msg1.pose.pose.position.x
        y_robot = msg1.pose.pose.position.y
        self.p_robot = np.array([[x_robot], [y_robot]])
        
        # Chuyển từ quaternion -> theta
        q = msg1.pose.pose.orientation
        q_list = [q.x, q.y, q.z, q.w]
        roll, pitch, self.theta = euler_from_quaternion(q_list)
        
        # Ma trận xoay R
        R = np.array([
            [math.cos(self.theta), -math.sin(self.theta)],
            [math.sin(self.theta), math.cos(self.theta)]
        ])
        
        # Tính tọa độ toàn cục của vật cản khi thực sự có vật cản
        if self.has_obs:
            self.p_obs_global = self.p_robot + R @ self.p_local_obs
    
    def control_u_ref(self):
        a_ref = self.k_1 * (self.v_des - self.v_curr)
        alpha_ref = self.k_2 * (self.w_des - self.w_curr)
        u_ref = np.array([[a_ref], [alpha_ref]])
        return u_ref
    
    def control_loop(self):
        u_ref = self.control_u_ref()
        if not self.has_obs:
            u_safe = u_ref
        else:
            u_safe = self.CBF_filter_u_safe(u_ref)
            
        dt = 0.1
        
        # ÉP KIỂU float() CHUẨN XÁC ĐỂ TRÁNH LỖI TYPING CỦA ROS 2
        v_new = self.v_curr + float(u_safe[0, 0]) * dt
        w_new = self.w_curr + float(u_safe[1, 0]) * dt

        # Giới hạn cơ học của phần cứng TurtleBot3 (Vận tốc tối đa)
        v_new = max(min(v_new, 0.22), -0.22)
        w_new = max(min(w_new, 2.84), -2.84)
        self.v_curr =v_new
        self.w_curr=w_new
        # Publish lệnh vận tốc đi
        cmd = Twist()
        cmd.linear.x  = v_new
        cmd.angular.z = w_new
        self.cmd_pub.publish(cmd)
        
    def CBF_filter_u_safe(self, u_ref):
        Lgh, Lfh, h = self.compute_CBF()
        B_val = -(Lfh + float(Lgh @ u_ref) + self.gamma * h)

        if B_val > 0:
            # Lgh định dạng chuẩn ma trận hàng (1,2), chuyển vị Lgh.T thành (2,1) khớp với u_ref
            u_safe = u_ref + (B_val / (np.linalg.norm(Lgh)**2 + 1e-6)) * Lgh.T
        else:
            u_safe = u_ref

        return u_safe
    
    def compute_CBF(self):
        p_ref = self.p_obs_global - (self.p_robot + np.array([[self.L * math.cos(self.theta)],
                                                              [self.L * math.sin(self.theta)]]))
        v_ref = np.array([
            [-(self.v_curr * math.cos(self.theta) - self.L * math.sin(self.theta) * self.w_curr)],
            [-(self.v_curr * math.sin(self.theta) + self.L * math.cos(self.theta) * self.w_curr)]
        ])
        
        n_pref = np.linalg.norm(p_ref)
        n_vref = np.linalg.norm(v_ref)
        
        # TRÁNH LỖI CĂN SỐ ÂM (MATH DOMAIN ERROR) KHI XE QUÁ SÁT VẬT CẢN
        sqrt_term = math.sqrt(max(n_pref * n_pref - self.r_safe * self.r_safe, 0.0))
        h = float(p_ref.T @ v_ref) + n_vref * sqrt_term
        
        # TRÁNH LỖI CHIA CHO 0 KHI CẢ ROBOT VÀ VẬT CÙNG ĐỨNG YÊN
        common_vector = p_ref + v_ref * (sqrt_term / (n_vref + 1e-6))
        
        # ĐƯA Lgh VỀ ĐÚNG ĐỊNH DẠNG MA TRẬN 2 CHIỀU (1, 2)
        Lgh = np.array([[
            float(common_vector.T @ np.array([[-math.cos(self.theta)], [-math.sin(self.theta)]])),
            float(common_vector.T @ np.array([[self.L * math.sin(self.theta)], [-self.L * math.cos(self.theta)]]))
        ]])

        f_vref = np.array([
            [self.v_curr * self.w_curr * math.sin(self.theta) + self.L * (self.w_curr**2) * math.cos(self.theta)],
            [-self.v_curr * self.w_curr * math.cos(self.theta) + self.L * (self.w_curr**2) * math.sin(self.theta)]
        ])

        Lfh = (float(v_ref.T @ v_ref)
             + float(p_ref.T @ v_ref) * n_vref / (sqrt_term + 1e-6)
             + float(common_vector.T @ f_vref))
             
        return Lgh, Lfh, h

def main(args=None):
    rclpy.init(args=args)
    node = Controlaccel() 
    rclpy.spin(node)
    rclpy.shutdown()
     
if __name__ == "__main__":
    main()