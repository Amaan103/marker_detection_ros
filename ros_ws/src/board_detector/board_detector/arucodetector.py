import cv2
import yaml
import numpy as np
import json
import os
import sys
from typing import List, Tuple
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped, Pose, Point, Quaternion, PoseArray
from cv_bridge import CvBridge
from std_msgs.msg import Header

def opencv_matrix_constructor(loader, node):
    return loader.construct_mapping(node, deep=True)

yaml.SafeLoader.add_constructor('tag:yaml.org,2002:opencv-matrix', opencv_matrix_constructor)

class ArucoBoardDetector(Node):
    ARUCO_DICT_MAP = {
        "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
        "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
        "DICT_APRILTAG_36h11": cv2.aruco.DICT_APRILTAG_36h11
    }

    def __init__(self):
        super().__init__('aruco_board_detector_node')
        self.get_logger().info("Initializing Aruco Board Detector...")
        self.declare_parameter('config_file', 'default_config.json')
        self.declare_parameter('camera_index', 0)
        self.declare_parameter('publish_rate', 30.0)
        config_path = self.get_parameter('config_file').get_parameter_value().string_value
        camera_index = self.get_parameter('camera_index').get_parameter_value().integer_value
        publish_rate = self.get_parameter('publish_rate').get_parameter_value().double_value
        if not os.path.exists(config_path):
            self.get_logger().error(f"Configuration file not found at: {config_path}")
            sys.exit(1)
        self.get_logger().info(f"Loading configuration from: {config_path}")
        with open(config_path, "r", encoding="utf-8-sig") as f:
            self.config = json.load(f)
        config_dir = os.path.dirname(os.path.abspath(config_path))
        calib_file_path = os.path.join(config_dir, self.config["camera"]["calibration_file"])
        self.get_logger().info(f"Loading camera calibration from: {calib_file_path}")
        if not os.path.exists(calib_file_path):
            self.get_logger().error(f"Calibration file not found at: {calib_file_path}")
            sys.exit(1)
        self.get_logger().info("Aruco Board Detector Initialized Successfully.")

    def _tvec_rvec_to_pose(self, tvec: np.ndarray, rvec: np.ndarray) -> Pose:
        pose = Pose()
        pose.position.x = float(tvec[0, 0])
        pose.position.y = float(tvec[1, 0])
        pose.position.z = float(tvec[2, 0])
        rotation_matrix, _ = cv2.Rodrigues(rvec)
        quat = self._rotation_matrix_to_quaternion(rotation_matrix)
        pose.orientation.x = float(quat[0])
        pose.orientation.y = float(quat[1])
        pose.orientation.z = float(quat[2])
        pose.orientation.w = float(quat[3])
        return pose

    def _rotation_matrix_to_quaternion(self, R: np.ndarray) -> np.ndarray:
        trace = np.trace(R)
        if trace > 0:
            S = 2.0 * np.sqrt(trace + 1.0)
            w = 0.25 * S
            x = (R[2, 1] - R[1, 2]) / S
            y = (R[0, 2] - R[2, 0]) / S
            z = (R[1, 0] - R[0, 1]) / S
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            S = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / S
            x = 0.25 * S
            y = (R[0, 1] + R[1, 0]) / S
            z = (R[0, 2] + R[2, 0]) / S
        elif R[1, 1] > R[2, 2]:
            S = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / S
            x = (R[0, 1] + R[1, 0]) / S
            y = 0.25 * S
            z = (R[1, 2] + R[2, 1]) / S
        else:
            S = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / S
            x = (R[0, 2] + R[2, 0]) / S
            y = (R[1, 2] + R[2, 1]) / S
            z = 0.25 * S
        return np.array([x, y, z, w])

def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ArucoBoardDetector()
        rclpy.spin(node)
    except Exception as e:
        if node:
            node.get_logger().fatal(f"Unhandled exception in node: {e}")
        else:
            print(f"FATAL ERROR during node initialization: {e}", file=sys.stderr)
    finally:
        if node:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
