#ifndef VISION_ODOM_VISION_ODOM_H_
#define VISION_ODOM_VISION_ODOM_H_

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <boost/bind.hpp>
#include <cv_bridge/cv_bridge.h>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/TransformStamped.h>
#include <tf2_ros/transform_broadcaster.h>
#include <string>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>
#include <chrono>

// 获取双目相机标定参数（左右内参 + 畸变系数）。
void getStereoCalibration(cv::Mat &left_camera_matrix,
                          cv::Mat &left_distortion_coeffs,
                          cv::Mat &right_camera_matrix,
                          cv::Mat &right_distortion_coeffs);

// 按给定相机参数对输入图像执行去畸变并返回结果。
cv::Mat undistortImage(const cv::Mat &input_image,
                       const cv::Mat &camera_matrix,
                       const cv::Mat &distortion_coeffs);

// 读取 YAML 配置参数，读取失败返回 false。
bool readParameters();

// 获取左右图像话题（必须来自 YAML）。
const std::string &getLeftImageTopic();
const std::string &getRightImageTopic();

// 获取双目外参（self.R 与 self.T，必须来自 YAML）。
void getStereoExtrinsics(cv::Mat &stereo_r,
                         cv::Mat &stereo_t);

class StereoVoNode
{
public:
    explicit StereoVoNode(ros::NodeHandle &nh);
    ~StereoVoNode();

private:
    typedef message_filters::sync_policies::ApproximateTime<sensor_msgs::Image, sensor_msgs::Image> SyncPolicy;

    void initRectification(const cv::Size &image_size);
    void initRectifyMaps(const cv::Size &image_size);
    bool toMono(const sensor_msgs::ImageConstPtr &msg, cv::Mat &out);
    bool feature_tracer(const cv::Mat &img1,
                        const cv::Mat &img2,
                        std::vector<cv::KeyPoint> &keypoints1,
                        std::vector<cv::KeyPoint> &keypoints2,
                        cv::Mat &descriptions1,
                        std::vector<cv::DMatch> &good_matches);
    void triangulate(const std::vector<cv::KeyPoint> &keypoints1,
                     const std::vector<cv::KeyPoint> &keypoints2,
                     const std::vector<cv::DMatch> &matches,
                     std::vector<cv::Point3f> &points3d,
                     std::vector<int> &valid_match_indices);
    void orb_fearures(const cv::Mat &gray, std::vector<cv::KeyPoint> &keypoints, cv::Mat &descriptions);
    bool estimatePnpMotion(const cv::Mat &curr_descriptions,
                           const std::vector<cv::KeyPoint> &curr_keypoints,
                           cv::Mat &rvec,
                           cv::Mat &tvec,
                           int &inlier_count);
    bool refinePoseWithBA(const std::vector<cv::Point3f> &object_points,
                          const std::vector<cv::Point2f> &image_points,
                          const cv::Mat &k_rect,
                          cv::Mat &rvec,
                          cv::Mat &tvec,
                          double &rmse_before,
                          double &rmse_after);
    void updatePoseWithPnp(const cv::Mat &rvec, const cv::Mat &tvec);
    void publishOdometry(const ros::Time &stamp);
    // RANSAC算法实现
    void ransac(std::vector<cv::DMatch> matches,
                std::vector<cv::KeyPoint> queryKeyPoint,
                std::vector<cv::KeyPoint> trainKeyPoint,
                std::vector<cv::DMatch> &matches_ransac);
    void stereoCallback(const sensor_msgs::ImageConstPtr &left_msg,
                        const sensor_msgs::ImageConstPtr &right_msg);


    ros::NodeHandle nh_;
    message_filters::Subscriber<sensor_msgs::Image> left_sub_;
    message_filters::Subscriber<sensor_msgs::Image> right_sub_;
    message_filters::Synchronizer<SyncPolicy> sync_;

    cv::Mat left_k_;
    cv::Mat left_d_;
    cv::Mat right_k_;
    cv::Mat right_d_;
    cv::Mat stereo_r_;
    cv::Mat stereo_t_;

    cv::Mat r1_;
    cv::Mat r2_;
    cv::Mat p1_;
    cv::Mat p2_;

    cv::Mat left_map1_;
    cv::Mat left_map2_;
    cv::Mat right_map1_;
    cv::Mat right_map2_;
    bool maps_ready_ = false;

    ros::Publisher odom_pub_;
    ros::Publisher path_pub_;
    tf2_ros::TransformBroadcaster tf_broadcaster_;
    nav_msgs::Path path_msg_;
    cv::Mat r_w_c_ = cv::Mat::eye(3, 3, CV_64F);
    cv::Mat t_w_c_ = cv::Mat::zeros(3, 1, CV_64F);
    cv::Mat prev_landmark_descriptions_;
    std::vector<cv::Point3f> prev_landmark_points3d_;
    bool has_prev_landmarks_ = false;
};

#endif // VISION_ODOM_VISION_ODOM_H_
