#include "vision_odom/vision_odom.h"
#include <algorithm>
#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <cmath>
#include <limits>
#include <sstream>

namespace
{
struct PoseReprojectionError
{
    PoseReprojectionError(const cv::Point3f &point_3d,
                          const cv::Point2f &point_2d,
                          double fx,
                          double fy,
                          double cx,
                          double cy)
        : x_(point_3d.x),
          y_(point_3d.y),
          z_(point_3d.z),
          u_(point_2d.x),
          v_(point_2d.y),
          fx_(fx),
          fy_(fy),
          cx_(cx),
          cy_(cy)
    {
    }

    template <typename T>
    bool operator()(const T *const pose, T *residuals) const
    {
        T p[3] = {T(x_), T(y_), T(z_)};
        T p_cam[3];
        ceres::AngleAxisRotatePoint(pose, p, p_cam);
        p_cam[0] += pose[3];
        p_cam[1] += pose[4];
        p_cam[2] += pose[5];

        const T inv_z = T(1.0) / p_cam[2];
        const T u_proj = T(fx_) * p_cam[0] * inv_z + T(cx_);
        const T v_proj = T(fy_) * p_cam[1] * inv_z + T(cy_);

        residuals[0] = u_proj - T(u_);
        residuals[1] = v_proj - T(v_);
        return true;
    }

    static ceres::CostFunction *Create(const cv::Point3f &point_3d,
                                       const cv::Point2f &point_2d,
                                       double fx,
                                       double fy,
                                       double cx,
                                       double cy)
    {
        return new ceres::AutoDiffCostFunction<PoseReprojectionError, 2, 6>(
            new PoseReprojectionError(point_3d, point_2d, fx, fy, cx, cy));
    }

    double x_, y_, z_;
    double u_, v_;
    double fx_, fy_, cx_, cy_;
};

double ComputeReprojectionRmse(const std::vector<cv::Point3f> &object_points,
                               const std::vector<cv::Point2f> &image_points,
                               const cv::Mat &k_rect,
                               const cv::Mat &rvec,
                               const cv::Mat &tvec)
{
    if (object_points.empty() || image_points.empty() || object_points.size() != image_points.size())
    {
        return std::numeric_limits<double>::infinity();
    }

    std::vector<cv::Point2f> projected;
    cv::projectPoints(object_points, rvec, tvec, k_rect, cv::Mat(), projected);

    double err2_sum = 0.0;
    for (size_t i = 0; i < projected.size(); ++i)
    {
        const double du = projected[i].x - image_points[i].x;
        const double dv = projected[i].y - image_points[i].y;
        err2_sum += du * du + dv * dv;
    }
    return std::sqrt(err2_sum / static_cast<double>(projected.size()));
}
} // namespace

StereoVoNode::StereoVoNode(ros::NodeHandle &nh)
    : nh_(nh),
            left_sub_(nh_, getLeftImageTopic(), 1),
            right_sub_(nh_, getRightImageTopic(), 1),
      sync_(SyncPolicy(10), left_sub_, right_sub_)
{
    // 读取左右相机内参和畸变系数。
    getStereoCalibration(left_k_, left_d_, right_k_, right_d_);
        getStereoExtrinsics(stereo_r_, stereo_t_);

    // 注册双目同步回调。
    sync_.registerCallback(boost::bind(&StereoVoNode::stereoCallback, this, _1, _2));
    odom_pub_ = nh_.advertise<nav_msgs::Odometry>("vo/odom", 10);
    path_pub_ = nh_.advertise<nav_msgs::Path>("vo/path", 10);
    path_msg_.header.frame_id = "map";

    // 创建调试窗口，观察整流与极线对齐效果。
    cv::namedWindow("left_rectified", cv::WINDOW_NORMAL);
    cv::namedWindow("right_rectified", cv::WINDOW_NORMAL);
    cv::namedWindow("rectified_pair", cv::WINDOW_NORMAL);
}

StereoVoNode::~StereoVoNode()
{
    cv::destroyAllWindows();
}

void StereoVoNode::initRectification(const cv::Size &image_size)
{
    cv::Mat q;
    cv::stereoRectify(left_k_, left_d_,
                      right_k_, right_d_,
                      image_size,
                      stereo_r_, stereo_t_,
                      r1_, r2_, p1_, p2_, q,
                      cv::CALIB_ZERO_DISPARITY,
                      0.0,
                      image_size);
}

void StereoVoNode::initRectifyMaps(const cv::Size &image_size)
{
    initRectification(image_size);

    // 从投影矩阵中取出整流后的等效内参（3x3）。
    cv::Mat p1_k = p1_(cv::Rect(0, 0, 3, 3)).clone();
    cv::Mat p2_k = p2_(cv::Rect(0, 0, 3, 3)).clone();

    // 预计算 remap 映射，降低每帧整流开销。
    cv::initUndistortRectifyMap(left_k_, left_d_, r1_, p1_k, image_size, CV_32FC1, left_map1_, left_map2_);
    cv::initUndistortRectifyMap(right_k_, right_d_, r2_, p2_k, image_size, CV_32FC1, right_map1_, right_map2_);
    maps_ready_ = true;
}

bool StereoVoNode::toMono(const sensor_msgs::ImageConstPtr &msg, cv::Mat &out)
{
    // ROS 图像桥接到 OpenCV。
    cv_bridge::CvImageConstPtr cv_ptr = cv_bridge::toCvShare(msg, msg->encoding);
    if (cv_ptr->image.channels() == 1)
    {
        out = cv_ptr->image;
    }
    else
    {
        cv::cvtColor(cv_ptr->image, out, cv::COLOR_BGR2GRAY);
    }
    // 返回图像是否有效。
    return !out.empty();
}
void StereoVoNode::orb_fearures(const cv::Mat &gray, std::vector<cv::KeyPoint> &keypoints, cv::Mat &descriptions)
{
    cv::Ptr<cv::ORB> orb = cv::ORB::create(2000, 1.2f);
    orb->detect(gray, keypoints);
    orb->compute(gray, keypoints, descriptions);
}
// RANSAC算法实现
void StereoVoNode::ransac(std::vector<cv::DMatch> matches, std::vector<cv::KeyPoint> queryKeyPoint, std::vector<cv::KeyPoint> trainKeyPoint, std::vector<cv::DMatch> &matches_ransac)
{
    if (matches.size() < 4)
    {
        // 单应估计至少需要 4 对点，不足时直接返回空结果。
        return;
    }

    // 定义保存匹配点对坐标
    std::vector<cv::Point2f> srcPoints(matches.size()), dstPoints(matches.size());
    // 保存从关键点中提取到的匹配点对坐标
    for (int i = 0; i < matches.size(); i++)
    {
        srcPoints[i] = queryKeyPoint[matches[i].queryIdx].pt;
        dstPoints[i] = trainKeyPoint[matches[i].trainIdx].pt;
    }
    // 用基础矩阵而非单应做RANSAC，适配一般3D场景。
    std::vector<uchar> inliersMask(srcPoints.size(), 0);
    cv::findFundamentalMat(srcPoints, dstPoints, cv::FM_RANSAC, 1.5, 0.99, inliersMask);
    // 手动的保留RANSAC过滤的匹配点对
    for (int i = 0; i < inliersMask.size(); i++)
    {
        if (inliersMask[i])
        {
            matches_ransac.push_back(matches[i]);
        }
    }
}
bool StereoVoNode::feature_tracer(const cv::Mat &img_1,
                                  const cv::Mat &img_2,
                                  std::vector<cv::KeyPoint> &keypoints1,
                                  std::vector<cv::KeyPoint> &keypoints2,
                                  cv::Mat &descriptions1,
                                  std::vector<cv::DMatch> &good_matches)
{
    // 提取特征点
    good_matches.clear();
    keypoints1.clear();
    keypoints2.clear();
    cv::Mat descriptions2;
    // 计算特征点
    orb_fearures(img_1, keypoints1, descriptions1);
    orb_fearures(img_2, keypoints2, descriptions2);

    if (descriptions1.empty() || descriptions2.empty())
    {
        ROS_WARN_STREAM("Skip matching: descriptor is empty. left=" << descriptions1.rows
                                                                    << "x" << descriptions1.cols
                                                                    << ", right=" << descriptions2.rows
                                                                    << "x" << descriptions2.cols);
        return false;
    }

    if (descriptions1.type() != descriptions2.type() || descriptions1.cols != descriptions2.cols)
    {
        ROS_WARN_STREAM("Skip matching: descriptor shape/type mismatch. left(type=" << descriptions1.type()
                                                                                    << ", cols=" << descriptions1.cols
                                                                                    << "), right(type=" << descriptions2.type()
                                                                                    << ", cols=" << descriptions2.cols << ")");
        return false;
    }

    // 特征点匹配：KNN + ratio test，降低双目错配。
    std::vector<std::vector<cv::DMatch>> knn_matches;
    cv::BFMatcher matcher(cv::NORM_HAMMING);
    matcher.knnMatch(descriptions1, descriptions2, knn_matches, 2);
    if (knn_matches.empty())
    {
        ROS_WARN("Skip matching: no match pairs from BFMatcher.");
        return false;
    }

    std::vector<cv::DMatch> matches;
    matches.reserve(knn_matches.size());
    for (const auto &k : knn_matches)
    {
        if (k.size() < 2)
            continue;
        const cv::DMatch &m1 = k[0];
        const cv::DMatch &m2 = k[1];
        if (m1.distance > 0.75f * m2.distance)
            continue;
        if (m1.distance > 60.0f)
            continue;
        matches.push_back(m1);
    }
    if (matches.empty())
    {
        ROS_WARN("Skip matching: no pair survives ratio test.");
        return false;
    }

    std::ostringstream ss;
    ss << "matches=" << matches.size() << std::endl;
    // 通过汉明距离删选匹配结果
    double min_dist = 1000, max_dist = 0;
    for (int i = 0; i < matches.size(); i++)
    {
        double dist = matches[i].distance;
        if (dist < min_dist)
            min_dist = dist;
        if (dist > max_dist)
            max_dist = dist;
    }
    // 输出所有匹配结果中最大汉明距离和最小汉明距离
    ss << "min_dist=" << min_dist << std::endl;
    ss << "max_dist=" << max_dist << std::endl;
    // 将汉明距离较大的匹配点对删除
    std::vector<cv::DMatch> dist_filtered_matches;
    for (int i = 0; i < matches.size(); i++)
    {
        if (matches[i].distance <= std::max(2 * min_dist, 45.0))
        {
            dist_filtered_matches.push_back(matches[i]);
        }
    }
    ss << "good_min=" << dist_filtered_matches.size() << std::endl; // 剩余特征点数目
    ROS_INFO_STREAM(ss.str());
    // 用ransac算法筛选匹配结果
    std::vector<cv::DMatch> good_ransac;
    ransac(dist_filtered_matches, keypoints1, keypoints2, good_ransac);

    // 双目匹配满足极线约束和视差约束。
    good_ransac.erase(
        std::remove_if(good_ransac.begin(), good_ransac.end(),
                       [&](const cv::DMatch &m)
                       {
                           const float y1 = keypoints1[m.queryIdx].pt.y;
                           const float y2 = keypoints2[m.trainIdx].pt.y;
                           const float x1 = keypoints1[m.queryIdx].pt.x;
                           const float x2 = keypoints2[m.trainIdx].pt.x;
                           const float disparity = x1 - x2;
                           return std::fabs(y1 - y2) > 2.0f || disparity < 1.0f || disparity > 192.0f;
                       }),
        good_ransac.end());

    good_matches = good_ransac;

    // 绘制匹配结果
    cv::Mat outimg2;
    cv::drawMatches(img_1, keypoints1, img_2, keypoints2, good_ransac, outimg2);
    // 显示结果
    cv::imshow("RANSAC matches", outimg2);
    cv::waitKey(1);

    return !good_matches.empty();
}
void StereoVoNode::triangulate(const std::vector<cv::KeyPoint> &keypoints1,
                               const std::vector<cv::KeyPoint> &keypoints2,
                               const std::vector<cv::DMatch> &matches,
                               std::vector<cv::Point3f> &points3d,
                               std::vector<int> &valid_match_indices)
{
    points3d.clear();
    valid_match_indices.clear();

    std::vector<cv::Point2f> pts1, pts2;
    std::vector<int> candidate_match_indices;
    pts1.reserve(matches.size());
    pts2.reserve(matches.size());
    candidate_match_indices.reserve(matches.size());

    for (int i = 0; i < static_cast<int>(matches.size()); ++i)
    {
        const cv::DMatch &m = matches[i];
        if (m.queryIdx < 0 || m.queryIdx >= static_cast<int>(keypoints1.size()))
            continue;
        if (m.trainIdx < 0 || m.trainIdx >= static_cast<int>(keypoints2.size()))
            continue;

        pts1.push_back(keypoints1[m.queryIdx].pt);
        pts2.push_back(keypoints2[m.trainIdx].pt);
        candidate_match_indices.push_back(i);
    }
    if (pts1.empty())
        return;

    cv::Mat points4d;
    cv::triangulatePoints(p1_, p2_, pts1, pts2, points4d);

    cv::Mat points4d64;
    points4d.convertTo(points4d64, CV_64F);

    points3d.reserve(points4d64.cols);
    valid_match_indices.reserve(points4d64.cols);
    int reject_bad_depth = 0;
    int reject_bad_w = 0;
    for (int i = 0; i < points4d64.cols; ++i)
    {
        const double w = points4d64.at<double>(3, i);
        if (std::abs(w) < 1e-12)
        {
            ++reject_bad_w;
            continue;
        }

        const double x = points4d64.at<double>(0, i) / w;
        const double y = points4d64.at<double>(1, i) / w;
        const double z = points4d64.at<double>(2, i) / w;

        if (z <= 0.0 || z > 200.0)
        {
            ++reject_bad_depth;
            continue;
        }

        points3d.emplace_back(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
        valid_match_indices.push_back(candidate_match_indices[i]);
    }

    ROS_INFO_STREAM_THROTTLE(1.0,
                             "triangulate keep=" << points3d.size()
                                                 << ", reject_w=" << reject_bad_w
                                                 << ", reject_depth=" << reject_bad_depth);
}

bool StereoVoNode::estimatePnpMotion(const cv::Mat &curr_descriptions,
                                     const std::vector<cv::KeyPoint> &curr_keypoints,
                                     cv::Mat &rvec,
                                     cv::Mat &tvec,
                                     int &inlier_count)
{
    inlier_count = 0;
    if (!has_prev_landmarks_ || prev_landmark_points3d_.size() < 6)
        return false;
    if (curr_descriptions.empty() || curr_keypoints.empty())
        return false;
    if (prev_landmark_descriptions_.empty() || prev_landmark_descriptions_.rows != static_cast<int>(prev_landmark_points3d_.size()))
        return false;

    std::vector<std::vector<cv::DMatch>> knn_matches;
    cv::BFMatcher matcher(cv::NORM_HAMMING);
    matcher.knnMatch(prev_landmark_descriptions_, curr_descriptions, knn_matches, 2);

    std::vector<cv::Point3f> object_points;
    std::vector<cv::Point2f> image_points;
    object_points.reserve(knn_matches.size());
    image_points.reserve(knn_matches.size());

    for (const auto &k : knn_matches)
    {
        if (k.size() < 2)
            continue;
        const cv::DMatch &m1 = k[0];
        const cv::DMatch &m2 = k[1];
        if (m1.distance > 0.75f * m2.distance)
            continue;
        if (m1.distance > 60.0f)
            continue;
        if (m1.queryIdx < 0 || m1.queryIdx >= static_cast<int>(prev_landmark_points3d_.size()))
            continue;
        if (m1.trainIdx < 0 || m1.trainIdx >= static_cast<int>(curr_keypoints.size()))
            continue;

        object_points.push_back(prev_landmark_points3d_[m1.queryIdx]);
        image_points.push_back(curr_keypoints[m1.trainIdx].pt);
    }

    if (object_points.size() < 20)
        return false;

    const cv::Mat k_rect = p1_(cv::Rect(0, 0, 3, 3)).clone();
    const cv::Mat d_rect = cv::Mat::zeros(1, 5, CV_64F);
    cv::Mat inliers;

    bool ok = cv::solvePnPRansac(object_points,
                                 image_points,
                                 k_rect,
                                 d_rect,
                                 rvec,
                                 tvec,
                                 false,
                                 100,
                                 1.5,
                                 0.99,
                                 inliers,
                                 cv::SOLVEPNP_EPNP);
    if (!ok || inliers.rows < 25)
        return false;

    const double inlier_ratio = static_cast<double>(inliers.rows) / static_cast<double>(object_points.size());
    if (inlier_ratio < 0.35)
    {
        ROS_WARN_STREAM_THROTTLE(1.0,
                                 "Reject PnP: low inlier ratio=" << inlier_ratio
                                                                  << ", inliers=" << inliers.rows
                                                                  << ", candidates=" << object_points.size());
        return false;
    }

    std::vector<cv::Point3f> inlier_object_points;
    std::vector<cv::Point2f> inlier_image_points;
    inlier_object_points.reserve(inliers.rows);
    inlier_image_points.reserve(inliers.rows);
    for (int i = 0; i < inliers.rows; ++i)
    {
        const int idx = inliers.at<int>(i, 0);
        inlier_object_points.push_back(object_points[idx]);
        inlier_image_points.push_back(image_points[idx]);
    }

    cv::solvePnPRefineLM(inlier_object_points, inlier_image_points, k_rect, d_rect, rvec, tvec);
    double rmse_before = 0.0;
    double rmse_after = 0.0;
    const bool ba_ok = refinePoseWithBA(inlier_object_points,
                                        inlier_image_points,
                                        k_rect,
                                        rvec,
                                        tvec,
                                        rmse_before,
                                        rmse_after);
    if (ba_ok)
    {
        ROS_INFO_STREAM_THROTTLE(1.0,
                                 "BA refine done: inliers=" << inliers.rows
                                                            << ", rmse " << rmse_before
                                                            << " -> " << rmse_after);
    }
    else
    {
        ROS_WARN_STREAM_THROTTLE(1.0,
                                 "BA refine rejected or skipped: inliers=" << inliers.rows
                                                                           << ", rmse " << rmse_before
                                                                           << " -> " << rmse_after);
    }

    inlier_count = inliers.rows;
    return true;
}

bool StereoVoNode::refinePoseWithBA(const std::vector<cv::Point3f> &object_points,
                                    const std::vector<cv::Point2f> &image_points,
                                    const cv::Mat &k_rect,
                                    cv::Mat &rvec,
                                    cv::Mat &tvec,
                                    double &rmse_before,
                                    double &rmse_after)
{
    if (object_points.size() < 6 || object_points.size() != image_points.size())
    {
        return false;
    }

    cv::Mat rvec64, tvec64, k64;
    rvec.convertTo(rvec64, CV_64F);
    tvec.convertTo(tvec64, CV_64F);
    k_rect.convertTo(k64, CV_64F);
    const cv::Mat rvec_before = rvec64.clone();
    const cv::Mat tvec_before = tvec64.clone();

    rmse_before = ComputeReprojectionRmse(object_points, image_points, k64, rvec64, tvec64);

    double pose[6] = {
        rvec64.at<double>(0, 0),
        rvec64.at<double>(1, 0),
        rvec64.at<double>(2, 0),
        tvec64.at<double>(0, 0),
        tvec64.at<double>(1, 0),
        tvec64.at<double>(2, 0)};

    const double fx = k64.at<double>(0, 0);
    const double fy = k64.at<double>(1, 1);
    const double cx = k64.at<double>(0, 2);
    const double cy = k64.at<double>(1, 2);

    ceres::Problem problem;
    for (size_t i = 0; i < object_points.size(); ++i)
    {
        ceres::CostFunction *cost = PoseReprojectionError::Create(object_points[i], image_points[i], fx, fy, cx, cy);
        problem.AddResidualBlock(cost, new ceres::HuberLoss(1.0), pose);
    }

    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_QR;
    options.max_num_iterations = 20;
    options.minimizer_progress_to_stdout = false;

    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    rvec64.at<double>(0, 0) = pose[0];
    rvec64.at<double>(1, 0) = pose[1];
    rvec64.at<double>(2, 0) = pose[2];
    tvec64.at<double>(0, 0) = pose[3];
    tvec64.at<double>(1, 0) = pose[4];
    tvec64.at<double>(2, 0) = pose[5];

    rmse_after = ComputeReprojectionRmse(object_points, image_points, k64, rvec64, tvec64);

    if (!summary.IsSolutionUsable())
    {
        rmse_after = rmse_before;
        return false;
    }

    if (rmse_after > rmse_before)
    {
        rvec_before.convertTo(rvec, rvec.type());
        tvec_before.convertTo(tvec, tvec.type());
        return false;
    }

    rvec64.convertTo(rvec, rvec.type());
    tvec64.convertTo(tvec, tvec.type());

    return true;
}

void StereoVoNode::updatePoseWithPnp(const cv::Mat &rvec, const cv::Mat &tvec)
{
    cv::Mat r_cp;
    cv::Rodrigues(rvec, r_cp);
    cv::Mat r_cp64, t_cp64;
    r_cp.convertTo(r_cp64, CV_64F);
    tvec.convertTo(t_cp64, CV_64F);

    // solvePnP 给出上一帧坐标系到当前帧坐标系的变换，需转换到 world->current pose。
    const cv::Mat r_pc = r_cp64.t();
    const cv::Mat r_w_c_new = r_w_c_ * r_pc;
    const cv::Mat t_w_c_new = t_w_c_ - r_w_c_ * r_pc * t_cp64;

    r_w_c_ = r_w_c_new;
    t_w_c_ = t_w_c_new;
}

void StereoVoNode::publishOdometry(const ros::Time &stamp)
{
    nav_msgs::Odometry odom;
    odom.header.stamp = stamp;
    odom.header.frame_id = "map";
    odom.child_frame_id = "camera_left";

    odom.pose.pose.position.x = t_w_c_.at<double>(0, 0);
    odom.pose.pose.position.y = t_w_c_.at<double>(1, 0);
    odom.pose.pose.position.z = t_w_c_.at<double>(2, 0);

    const double r00 = r_w_c_.at<double>(0, 0);
    const double r01 = r_w_c_.at<double>(0, 1);
    const double r02 = r_w_c_.at<double>(0, 2);
    const double r10 = r_w_c_.at<double>(1, 0);
    const double r11 = r_w_c_.at<double>(1, 1);
    const double r12 = r_w_c_.at<double>(1, 2);
    const double r20 = r_w_c_.at<double>(2, 0);
    const double r21 = r_w_c_.at<double>(2, 1);
    const double r22 = r_w_c_.at<double>(2, 2);

    const double trace = r00 + r11 + r22;
    double qw, qx, qy, qz;
    if (trace > 0.0)
    {
        const double s = std::sqrt(trace + 1.0) * 2.0;
        qw = 0.25 * s;
        qx = (r21 - r12) / s;
        qy = (r02 - r20) / s;
        qz = (r10 - r01) / s;
    }
    else if (r00 > r11 && r00 > r22)
    {
        const double s = std::sqrt(1.0 + r00 - r11 - r22) * 2.0;
        qw = (r21 - r12) / s;
        qx = 0.25 * s;
        qy = (r01 + r10) / s;
        qz = (r02 + r20) / s;
    }
    else if (r11 > r22)
    {
        const double s = std::sqrt(1.0 + r11 - r00 - r22) * 2.0;
        qw = (r02 - r20) / s;
        qx = (r01 + r10) / s;
        qy = 0.25 * s;
        qz = (r12 + r21) / s;
    }
    else
    {
        const double s = std::sqrt(1.0 + r22 - r00 - r11) * 2.0;
        qw = (r10 - r01) / s;
        qx = (r02 + r20) / s;
        qy = (r12 + r21) / s;
        qz = 0.25 * s;
    }

    odom.pose.pose.orientation.w = qw;
    odom.pose.pose.orientation.x = qx;
    odom.pose.pose.orientation.y = qy;
    odom.pose.pose.orientation.z = qz;

    odom_pub_.publish(odom);

    geometry_msgs::PoseStamped pose_stamped;
    pose_stamped.header = odom.header;
    pose_stamped.pose = odom.pose.pose;
    path_msg_.header.stamp = stamp;
    path_msg_.poses.push_back(pose_stamped);
    if (path_msg_.poses.size() > 3000)
    {
        path_msg_.poses.erase(path_msg_.poses.begin(), path_msg_.poses.begin() + 1000);
    }
    path_pub_.publish(path_msg_);

    geometry_msgs::TransformStamped tf_msg;
    tf_msg.header = odom.header;
    tf_msg.child_frame_id = odom.child_frame_id;
    tf_msg.transform.translation.x = odom.pose.pose.position.x;
    tf_msg.transform.translation.y = odom.pose.pose.position.y;
    tf_msg.transform.translation.z = odom.pose.pose.position.z;
    tf_msg.transform.rotation = odom.pose.pose.orientation;
    tf_broadcaster_.sendTransform(tf_msg);
}

void StereoVoNode::stereoCallback(const sensor_msgs::ImageConstPtr &left_msg,
                                  const sensor_msgs::ImageConstPtr &right_msg)
{
    cv::Mat left_raw;
    cv::Mat right_raw;
    // 若任一图像转换失败，则丢弃当前回调。
    if (!toMono(left_msg, left_raw) || !toMono(right_msg, right_raw))
    {
        return;
    }

    // 首帧按图像尺寸初始化整流映射。
    if (!maps_ready_)
    {
        initRectifyMaps(left_raw.size());
    }

    cv::Mat left_rect;
    cv::Mat right_rect;
    // 对左右图执行去畸变 + 整流。
    cv::remap(left_raw, left_rect, left_map1_, left_map2_, cv::INTER_LINEAR);
    cv::remap(right_raw, right_rect, right_map1_, right_map2_, cv::INTER_LINEAR);

    cv::Mat rect_pair;
    // 拼接整流图并画水平线，观察极线是否对齐。
    cv::hconcat(left_rect, right_rect, rect_pair);
    for (int y = 20; y < rect_pair.rows; y += 40)
    {
        cv::line(rect_pair, cv::Point(0, y), cv::Point(rect_pair.cols - 1, y), cv::Scalar(255, 255, 255), 1);
    }

    std::vector<cv::KeyPoint> keypoints_left, keypoints_right;
    cv::Mat descriptions_left;
    std::vector<cv::DMatch> stereo_matches;
    const bool has_matches = feature_tracer(left_rect,
                                            right_rect,
                                            keypoints_left,
                                            keypoints_right,
                                            descriptions_left,
                                            stereo_matches);

    if (has_matches)
    {
        std::vector<cv::Point3f> curr_points3d;
        std::vector<int> valid_match_indices;
        triangulate(keypoints_left, keypoints_right, stereo_matches, curr_points3d, valid_match_indices);

        ROS_INFO_STREAM_THROTTLE(1.0,
                                 "stereo matches=" << stereo_matches.size()
                                                   << ", triangulated=" << curr_points3d.size());

        cv::Mat rvec, tvec;
        int pnp_inliers = 0;
        if (estimatePnpMotion(descriptions_left, keypoints_left, rvec, tvec, pnp_inliers))
        {
            updatePoseWithPnp(rvec, tvec);
            ROS_INFO_STREAM("PnP success. inliers=" << pnp_inliers
                                                    << ", pose = ["
                                                    << t_w_c_.at<double>(0, 0) << ", "
                                                    << t_w_c_.at<double>(1, 0) << ", "
                                                    << t_w_c_.at<double>(2, 0) << "]");
        }
        else
        {
            ROS_WARN_STREAM_THROTTLE(1.0,
                                     "PnP failed. prev_landmarks=" << prev_landmark_points3d_.size()
                                                                   << ", curr_desc_rows=" << descriptions_left.rows
                                                                   << ", curr_triangulated=" << curr_points3d.size());
        }

        prev_landmark_points3d_.clear();
        prev_landmark_descriptions_.release();
        for (size_t i = 0; i < valid_match_indices.size(); ++i)
        {
            const cv::DMatch &m = stereo_matches[valid_match_indices[i]];
            if (m.queryIdx < 0 || m.queryIdx >= descriptions_left.rows)
                continue;
            prev_landmark_points3d_.push_back(curr_points3d[i]);
            prev_landmark_descriptions_.push_back(descriptions_left.row(m.queryIdx));
        }
        has_prev_landmarks_ = !prev_landmark_points3d_.empty();
    }
    else
    {
        ROS_WARN_STREAM_THROTTLE(1.0, "Stereo matching failed on current frame.");
    }

    publishOdometry(left_msg->header.stamp);
    // cv::imshow("left_rectified", left_rect);
    // cv::imshow("right_rectified", right_rect);
    // cv::imshow("rectified_pair", rect_pair);
    cv::waitKey(1);
}


int main(int argc, char **argv)
{
    // ROS 节点入口。
    // TODO: 后续在这里分阶段恢复并实现以下功能：
    // 1) ORB 特征提取与左右目匹配；
    // 2) 双目三角化构建 3D 点；
    // 3) 时序匹配 + PnP 位姿估计；
    // 4) 发布 odom/path/tf 与轨迹可视化。
    ros::init(argc, argv, "stereo_vo_node");
    ros::NodeHandle nh;
    if (!readParameters())
    {
        ROS_FATAL("Failed to load YAML parameters, exit.");
        return 1;
    }
    StereoVoNode node(nh);
    ros::spin();
    return 0;
}
