# Vision Odom — 双目视觉里程计

基于 ROS 1 (Catkin) 的双目视觉里程计系统，使用 ZED 2i 立体相机实时估计相机 6-DOF 位姿。

## 算法流程

1. 订阅左右目灰度图像，使用 `message_filters::ApproximateTime` 进行时间同步
2. 利用标定参数对图像进行立体校正（`cv::stereoRectify`）
3. 在左图上检测 ORB 特征点，通过 BFMatcher + Lowe's ratio test + RANSAC 与右图匹配
4. 三角化匹配点得到 3D 路标点（过滤负深度和超过 100m 的点）
5. 与上一帧路标匹配后，通过 `cv::solvePnPRansac` 估计帧间运动
6. 使用 Ceres Solver 进行 Bundle Adjustment 优化（最小化重投影误差）
7. 累积世界坐标系下的位姿，发布里程计和路径

## 项目结构

```
vision_odom/
├── src/vision_odom/          # ROS 包
│   ├── include/vision_odom/
│   │   └── vision_odom.h     # StereoVoNode 类定义
│   ├── src/
│   │   ├── VO.cpp            # 视觉里程计主节点 + main()
│   │   ├── vision_odom.cpp   # 参数加载、图像校正
│   │   └── config.yaml       # 相机内参/外参、话题配置
│   ├── CMakeLists.txt
│   └── package.xml
├── calibration.yaml          # 立体标定数据
└── zed_imu.bag               # 测试用 rosbag
```

## 依赖

- ROS 1 (Melodic / Noetic)
- OpenCV（features2d, calib3d, imgproc, highgui）
- Ceres Solver（`sudo apt install libceres-dev`）
- ROS 包：`roscpp` `cv_bridge` `image_transport` `message_filters` `tf2_ros` `nav_msgs` `sensor_msgs` `geometry_msgs`

## 编译与运行

```bash
# 编译
cd /path/to/vision_odom
catkin_make
source devel/setup.bash

# 运行节点
rosrun vision_odom vo_node

# 播放测试数据（另一个终端）
rosbag play zed_imu.bag
```

## ROS 接口

### 订阅话题

| 话题 | 类型 |
|------|------|
| `/zed2i/zed_node/left_raw/image_raw_gray` | `sensor_msgs/Image` |
| `/zed2i/zed_node/right_raw/image_raw_gray` | `sensor_msgs/Image` |

### 发布话题

| 话题 | 类型 |
|------|------|
| `/stereo_vo/odom` | `nav_msgs/Odometry` |
| `/stereo_vo/path` | `nav_msgs/Path` |

### TF

`odom` → `camera_link`

## 配置

相机参数和话题名称在 `src/vision_odom/src/config.yaml` 中配置，包括：

- 左右相机内参矩阵 (K) 和畸变系数 (D)
- 双目外参（旋转矩阵 R 和平移向量 T，基线约 12cm）
- 图像话题名称

> **注意**：配置文件路径目前在代码中硬编码为 `/workspace/vision_odom/src/vision_odom/src/config.yaml`，如果工作空间路径不同需要修改 `vision_odom.cpp` 中的对应路径。
