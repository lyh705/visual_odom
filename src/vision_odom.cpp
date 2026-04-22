#include "vision_odom/vision_odom.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    std::string g_left_topic;
    std::string g_right_topic;

    cv::Mat g_left_k;
    cv::Mat g_left_d;
    cv::Mat g_right_k;
    cv::Mat g_right_d;
    cv::Mat g_stereo_r;
    cv::Mat g_stereo_t;
    bool g_params_loaded = false;
} // namespace

// 读取双目标定参数。
// 输出包含：左右相机内参矩阵 K 与畸变系数 D。
// 参数必须先由 readParameters() 从 YAML 成功加载。
void getStereoCalibration(cv::Mat &left_camera_matrix, cv::Mat &left_distortion_coeffs, cv::Mat &right_camera_matrix, cv::Mat &right_distortion_coeffs)
{
    if (!g_params_loaded)
    {
        ROS_FATAL("Stereo parameters are not loaded. Call readParameters() before creating node.");
        throw std::runtime_error("Stereo parameters are not loaded");
    }

    left_camera_matrix = g_left_k.clone();
    left_distortion_coeffs = g_left_d.clone();
    right_camera_matrix = g_right_k.clone();
    right_distortion_coeffs = g_right_d.clone();
}

void getStereoExtrinsics(cv::Mat &stereo_r, cv::Mat &stereo_t)
{
    if (!g_params_loaded)
    {
        ROS_FATAL("Stereo extrinsics are not loaded. Call readParameters() before creating node.");
        throw std::runtime_error("Stereo extrinsics are not loaded");
    }

    stereo_r = g_stereo_r.clone();
    stereo_t = g_stereo_t.clone();
}

// 使用给定相机模型对图像去畸变。
// 该函数是通用工具函数，供其它模块按需调用。
cv::Mat undistortImage(const cv::Mat &input_image,
                       const cv::Mat &camera_matrix,
                       const cv::Mat &distortion_coeffs)
{
    cv::Mat output_image;
    cv::undistort(input_image, output_image, camera_matrix, distortion_coeffs);
    return output_image;
}

bool readParameters()
{
    const std::vector<std::string> candidates = {
        "/workspace/vision_odom/src/vision_odom/src/config.yaml"};

    cv::FileStorage fsSettings;
    std::string used_path;
    for (size_t i = 0; i < candidates.size(); ++i)
    {
        try
        {
            fsSettings.open(candidates[i], cv::FileStorage::READ);
        }
        catch (const cv::Exception &e)
        {
            ROS_WARN_STREAM("Failed to parse config file " << candidates[i] << ": " << e.what());
            continue;
        }
        if (fsSettings.isOpened())
        {
            used_path = candidates[i];
            break;
        }
    }

    if (!fsSettings.isOpened())
    {
        ROS_ERROR("Failed to open config.yaml.");
        return false;
    }

    fsSettings["topics"]["left"] >> g_left_topic;
    fsSettings["topics"]["right"] >> g_right_topic;

    std::vector<double> lk, ld, rk, rd, sr, st;
    fsSettings["left"]["K"] >> lk;
    fsSettings["left"]["D"] >> ld;
    fsSettings["right"]["K"] >> rk;
    fsSettings["right"]["D"] >> rd;
    fsSettings["self"]["R"] >> sr;
    fsSettings["self"]["T"] >> st;

    // 最少尺寸校验，避免数组维度错误导致后续崩溃。
    if (g_left_topic.empty() || g_right_topic.empty() ||
        lk.size() != 9 || rk.size() != 9 || sr.size() != 9 || st.size() != 3 ||
        ld.empty() || rd.empty())
    {
        ROS_ERROR_STREAM("YAML parameters invalid: " << used_path);
        fsSettings.release();
        return false;
    }

    g_left_k = (cv::Mat_<double>(3, 3) << lk[0], lk[1], lk[2],
                lk[3], lk[4], lk[5],
                lk[6], lk[7], lk[8]);
    g_right_k = (cv::Mat_<double>(3, 3) << rk[0], rk[1], rk[2],
                 rk[3], rk[4], rk[5],
                 rk[6], rk[7], rk[8]);
    g_stereo_r = (cv::Mat_<double>(3, 3) << sr[0], sr[1], sr[2],
                  sr[3], sr[4], sr[5],
                  sr[6], sr[7], sr[8]);

    g_left_d = cv::Mat((int)ld.size(), 1, CV_64F);
    g_right_d = cv::Mat((int)rd.size(), 1, CV_64F);
    for (size_t i = 0; i < ld.size(); ++i)
    {
        g_left_d.at<double>((int)i, 0) = ld[i];
    }
    for (size_t i = 0; i < rd.size(); ++i)
    {
        g_right_d.at<double>((int)i, 0) = rd[i];
    }

    g_stereo_t = (cv::Mat_<double>(3, 1) << st[0], st[1], st[2]);
    g_params_loaded = true;

    fsSettings.release();
    ROS_INFO_STREAM("Loaded stereo parameters from YAML: " << used_path);
    return true;
}


const std::string &getLeftImageTopic()
{
    return g_left_topic;
}

const std::string &getRightImageTopic()
{
    return g_right_topic;
}
