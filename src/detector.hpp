#ifndef PATHSENSE_DETECTOR_HPP
#define PATHSENSE_DETECTOR_HPP

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

namespace pathsense {

// cau hinh mac dinh cho bo nhan dien yolo onnx
struct DetectorConfig {
    int input_width = 640;
    int input_height = 640;
    float confidence_threshold = 0.35f;
    float nms_iou_threshold = 0.45f;
    int intra_op_num_threads = 4;
    int inter_op_num_threads = 1;
    bool all_coco_classes = false;
    std::filesystem::path labels_path;
};

// thong tin mot vat the sau khi hau xu ly va nms
struct Detection {
    int class_id = -1;
    std::string class_name;
    float confidence = 0.0f;
    cv::Rect bbox;
};

// thong tin letterbox de anh xa nguoc toa do ve frame goc
struct LetterboxInfo {
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    int pad_x = 0;
    int pad_y = 0;
    int resized_width = 0;
    int resized_height = 0;
};

class Detector {
public:
    Detector(const std::filesystem::path& model_path, const DetectorConfig& config = DetectorConfig{});
    ~Detector() = default;

    // cam sao chep vi doi tuong so huu onnx runtime session
    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;
    Detector(Detector&&) = default;
    Detector& operator=(Detector&&) = default;

    // chay nhan dien tren mot frame bgr 8-bit va tra ve danh sach detection
    std::vector<Detection> detect(const cv::Mat& frame, double* inference_ms = nullptr);

    const DetectorConfig& config() const noexcept { return config_; }
    const std::string& input_name() const noexcept { return input_name_; }
    const std::string& output_name() const noexcept { return output_name_; }
    const std::vector<int64_t>& last_output_shape() const noexcept { return last_output_shape_; }
    int num_classes() const noexcept { return num_classes_; }
    bool is_coco_model() const noexcept { return num_classes_ == 80 && !using_custom_labels_; }

    // kiem tra class id co thuoc danh sach 6 class uu tien coco hay khong
    static bool is_allowed_class(int class_id) noexcept;
    std::string resolve_class_name(int class_id) const;
    static std::string class_name_from_id(int class_id);

private:
    void validate_model_io();
    void load_labels(const std::filesystem::path& model_path);
    LetterboxInfo preprocess(const cv::Mat& frame);
    std::vector<Detection> postprocess(
        const Ort::Value& output_tensor,
        const LetterboxInfo& letterbox,
        int frame_width,
        int frame_height);

    DetectorConfig config_;
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    Ort::Session session_;
    Ort::MemoryInfo memory_info_;

    std::string input_name_;
    std::string output_name_;
    std::vector<int64_t> input_shape_;
    std::vector<int64_t> last_output_shape_;
    int num_classes_ = 80;
    bool using_custom_labels_ = false;
    std::vector<std::string> class_names_;

    // buffer tai su dung giua cac frame de giam cap phat bo nho
    cv::Mat resized_buffer_;
    cv::Mat letterbox_buffer_;
    cv::Mat rgb_buffer_;
    std::vector<float> input_tensor_values_;
    std::vector<float> best_scores_buffer_;
    std::vector<int> best_classes_buffer_;
};

}  // namespace pathsense

#endif  // ket thuc include guard detector
