#include "detector.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <unordered_map>

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

namespace pathsense {
namespace {

constexpr int kCocoNumClasses = 80;
constexpr int kYoloBoxChannels = 4;
constexpr int kMaxSupportedClasses = 2000;
constexpr int kLetterboxPadValue = 114;

std::string trim_line_endings(std::string s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    return s;
}

std::string shape_to_string(const std::vector<int64_t>& shape) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << shape[i];
    }
    oss << "]";
    return oss.str();
}

// chi chap nhan 6 class vat can chinh tren mo hinh coco
struct AllowedClassEntry {
    int id;
    const char* name;
};

constexpr std::array<AllowedClassEntry, 6> kAllowedClasses = {{
    {0, "person"},
    {1, "bicycle"},
    {2, "car"},
    {3, "motorcycle"},
    {5, "bus"},
    {7, "truck"},
}};

constexpr std::array<const char*, kCocoNumClasses> kCocoClassNames = {{
    "person",        "bicycle",      "car",           "motorcycle",    "airplane",
    "bus",           "train",        "truck",         "boat",          "traffic light",
    "fire hydrant",  "stop sign",    "parking meter", "bench",         "bird",
    "cat",           "dog",          "horse",         "sheep",         "cow",
    "elephant",      "bear",         "zebra",         "giraffe",       "backpack",
    "umbrella",      "handbag",      "tie",           "suitcase",      "frisbee",
    "skis",          "snowboard",    "sports ball",   "kite",          "baseball bat",
    "baseball glove","skateboard",   "surfboard",     "tennis racket", "bottle",
    "wine glass",    "cup",          "fork",          "knife",         "spoon",
    "bowl",          "banana",       "apple",         "sandwich",      "orange",
    "broccoli",      "carrot",       "hot dog",       "pizza",         "donut",
    "cake",          "chair",        "couch",         "potted plant",  "bed",
    "dining table",  "toilet",       "tv",            "laptop",        "mouse",
    "remote",        "keyboard",     "cell phone",    "microwave",     "oven",
    "toaster",       "sink",         "refrigerator",  "book",          "clock",
    "vase",          "scissors",     "teddy bear",    "hair drier",    "toothbrush",
}};

Ort::SessionOptions build_session_options(const DetectorConfig& config) {
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (config.intra_op_num_threads > 0) {
        options.SetIntraOpNumThreads(config.intra_op_num_threads);
    }
    if (config.inter_op_num_threads > 0) {
        options.SetInterOpNumThreads(config.inter_op_num_threads);
    }
    return options;
}

Ort::Session create_session(
    Ort::Env& env,
    const std::filesystem::path& model_path,
    const Ort::SessionOptions& options) {
    if (!std::filesystem::exists(model_path) || !std::filesystem::is_regular_file(model_path)) {
        throw std::runtime_error("khong tim thay file model onnx: " + model_path.string());
    }
#ifdef _WIN32
    const std::wstring wide_path = model_path.wstring();
    return Ort::Session(env, wide_path.c_str(), options);
#else
    const std::string narrow_path = model_path.string();
    return Ort::Session(env, narrow_path.c_str(), options);
#endif
}

}  // namespace

Detector::Detector(const std::filesystem::path& model_path, const DetectorConfig& config)
    : config_(config),
      env_(ORT_LOGGING_LEVEL_WARNING, "pathsense"),
      session_options_(build_session_options(config_)),
      session_(create_session(env_, model_path, session_options_)),
      memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
      input_shape_{1, 3, config_.input_height, config_.input_width} {
    if (config_.input_width <= 0 || config_.input_height <= 0) {
        throw std::invalid_argument("kich thuoc input cua model phai lon hon 0");
    }
    if (config_.confidence_threshold < 0.0f || config_.confidence_threshold > 1.0f) {
        throw std::invalid_argument("confidence_threshold phai nam trong khoang [0, 1]");
    }
    if (config_.nms_iou_threshold < 0.0f || config_.nms_iou_threshold > 1.0f) {
        throw std::invalid_argument("nms_iou_threshold phai nam trong khoang [0, 1]");
    }

    validate_model_io();
    load_labels(model_path);

    // cap phat truoc cac buffer cho tien xu ly anh
    letterbox_buffer_.create(config_.input_height, config_.input_width, CV_8UC3);
    rgb_buffer_.create(config_.input_height, config_.input_width, CV_8UC3);
    const size_t tensor_element_count =
        static_cast<size_t>(3) * static_cast<size_t>(config_.input_height) *
        static_cast<size_t>(config_.input_width);
    input_tensor_values_.resize(tensor_element_count);
}

bool Detector::is_allowed_class(int class_id) noexcept {
    for (const auto& entry : kAllowedClasses) {
        if (entry.id == class_id) {
            return true;
        }
    }
    return false;
}

std::string Detector::class_name_from_id(int class_id) {
    if (class_id >= 0 && class_id < kCocoNumClasses) {
        return kCocoClassNames[static_cast<size_t>(class_id)];
    }
    return "unknown";
}

std::string Detector::resolve_class_name(int class_id) const {
    if (class_id >= 0 && static_cast<size_t>(class_id) < class_names_.size()) {
        return class_names_[static_cast<size_t>(class_id)];
    }
    if (is_coco_model()) {
        return class_name_from_id(class_id);
    }
    return "class_" + std::to_string(class_id);
}

void Detector::load_labels(const std::filesystem::path& model_path) {
    class_names_.clear();
    using_custom_labels_ = false;

    std::filesystem::path labels_file = config_.labels_path;
    const bool explicit_labels = !labels_file.empty();
    if (!explicit_labels) {
        // tu dong tim file .names cung ten dat canh file onnx
        std::filesystem::path candidate = model_path;
        candidate.replace_extension(".names");
        std::error_code ec;
        if (std::filesystem::exists(candidate, ec) && !ec &&
            std::filesystem::is_regular_file(candidate, ec) && !ec) {
            labels_file = candidate;
        }
    }

    if (!labels_file.empty()) {
        std::ifstream ifs(labels_file);
        if (!ifs.is_open()) {
            if (explicit_labels) {
                throw std::runtime_error("khong mo duoc file nhan labels: " + labels_file.string());
            }
        } else {
            std::string line;
            while (std::getline(ifs, line)) {
                line = trim_line_endings(line);
                if (!line.empty()) {
                    class_names_.push_back(std::move(line));
                }
            }
            if (!class_names_.empty()) {
                using_custom_labels_ = true;
                if (static_cast<int>(class_names_.size()) != num_classes_) {
                    std::cerr << "[detector] canh bao: so nhan trong " << labels_file.string()
                              << " (" << class_names_.size() << ") khong khop so class cua model ("
                              << num_classes_ << ").\n";
                }
                return;
            }
        }
    }

    if (num_classes_ == kCocoNumClasses) {
        class_names_.assign(kCocoClassNames.begin(), kCocoClassNames.end());
    } else {
        std::cerr << "[detector] khong tim thay file .names cho model " << num_classes_
                  << " class, se dung ten mac dinh class_<id>.\n";
    }
}

void Detector::validate_model_io() {
    const size_t input_count = session_.GetInputCount();
    const size_t output_count = session_.GetOutputCount();
    if (input_count != 1) {
        throw std::runtime_error(
            "model phai co dung 1 input tensor, nhung tim thay: " + std::to_string(input_count));
    }
    if (output_count != 1) {
        throw std::runtime_error(
            "model phai co dung 1 output tensor, nhung tim thay: " + std::to_string(output_count));
    }

    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name_alloc = session_.GetInputNameAllocated(0, allocator);
    auto output_name_alloc = session_.GetOutputNameAllocated(0, allocator);
    input_name_ = input_name_alloc.get();
    output_name_ = output_name_alloc.get();

    // kiem tra kieu du lieu va shape cua input tensor
    Ort::TypeInfo input_type_info = session_.GetInputTypeInfo(0);
    auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
    if (input_tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("input tensor phai co kieu du lieu float32 (fp32)");
    }

    const std::vector<int64_t> model_input_shape = input_tensor_info.GetShape();
    if (model_input_shape.size() != 4) {
        throw std::runtime_error(
            "input tensor phai co 4 chieu [1, 3, h, w], nhung nhan duoc: " +
            shape_to_string(model_input_shape));
    }
    if ((model_input_shape[0] != -1 && model_input_shape[0] != 1) ||
        (model_input_shape[1] != -1 && model_input_shape[1] != 3)) {
        throw std::runtime_error(
            "input tensor khong dung dinh dang [1, 3, h, w]: " +
            shape_to_string(model_input_shape));
    }
    if ((model_input_shape[2] != -1 && model_input_shape[2] != config_.input_height) ||
        (model_input_shape[3] != -1 && model_input_shape[3] != config_.input_width)) {
        throw std::runtime_error(
            "kich thuoc input cua model khong khop cau hinh " +
            std::to_string(config_.input_width) + "x" + std::to_string(config_.input_height) +
            ": " + shape_to_string(model_input_shape));
    }

    // kiem tra kieu du lieu va shape so bo cua output tensor
    Ort::TypeInfo output_type_info = session_.GetOutputTypeInfo(0);
    auto output_tensor_info = output_type_info.GetTensorTypeAndShapeInfo();
    if (output_tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("output tensor phai co kieu du lieu float32 (fp32)");
    }

    const std::vector<int64_t> model_output_shape = output_tensor_info.GetShape();
    if (model_output_shape.size() != 3) {
        throw std::runtime_error(
            "output tensor phai co 3 chieu [1, 4+c, n] hoac [1, n, 4+c], nhung nhan duoc: " +
            shape_to_string(model_output_shape));
    }
    if (model_output_shape[0] != -1 && model_output_shape[0] != 1) {
        throw std::runtime_error(
            "batch size cua output tensor phai la 1, nhung nhan duoc: " +
            shape_to_string(model_output_shape));
    }
    if (model_output_shape[1] > 0 && model_output_shape[2] > 0) {
        const int64_t d1 = model_output_shape[1];
        const int64_t d2 = model_output_shape[2];
        // xac dinh chieu kenh (4 + so class) theo chieu nho hon
        const int64_t channel_dim = (d1 < d2) ? d1 : d2;
        const int64_t detected_classes = channel_dim - kYoloBoxChannels;
        if (detected_classes < 1 || detected_classes > kMaxSupportedClasses) {
            throw std::runtime_error(
                "output shape khong ho tro (ky vong [1, 4+c, n] hoac [1, n, 4+c]): " +
                shape_to_string(model_output_shape));
        }
        // bao ve truong hop yolov5 cu co kenh objectness (85 = 4 + 1 + 80)
        if (detected_classes == 81 && !config_.labels_path.empty()) {
            num_classes_ = static_cast<int>(detected_classes);
        } else if (detected_classes == 81) {
            throw std::runtime_error(
                "phat hien 85 kenh output (co the la yolov5 co objectness, khong ho tro mac dinh): " +
                shape_to_string(model_output_shape));
        } else {
            num_classes_ = static_cast<int>(detected_classes);
        }
    }
    last_output_shape_ = model_output_shape;
}

LetterboxInfo Detector::preprocess(const cv::Mat& frame) {
    const int src_w = frame.cols;
    const int src_h = frame.rows;
    const int dst_w = config_.input_width;
    const int dst_h = config_.input_height;

    const float scale = std::min(
        static_cast<float>(dst_w) / static_cast<float>(src_w),
        static_cast<float>(dst_h) / static_cast<float>(src_h));

    int new_w = std::max(1, static_cast<int>(std::round(static_cast<float>(src_w) * scale)));
    int new_h = std::max(1, static_cast<int>(std::round(static_cast<float>(src_h) * scale)));
    new_w = std::min(new_w, dst_w);
    new_h = std::min(new_h, dst_h);

    const int pad_x = (dst_w - new_w) / 2;
    const int pad_y = (dst_h - new_h) / 2;

    // luu ty le thuc te tren tung truc sau khi lam tron kich thuoc pixel
    LetterboxInfo info;
    info.scale_x = static_cast<float>(new_w) / static_cast<float>(src_w);
    info.scale_y = static_cast<float>(new_h) / static_cast<float>(src_h);
    info.pad_x = pad_x;
    info.pad_y = pad_y;
    info.resized_width = new_w;
    info.resized_height = new_h;

    // buoc 1-3: resize giu ty le va pad mau xam (114, 114, 114)
    cv::resize(frame, resized_buffer_, cv::Size(new_w, new_h), 0.0, 0.0, cv::INTER_LINEAR);
    letterbox_buffer_.setTo(cv::Scalar(kLetterboxPadValue, kLetterboxPadValue, kLetterboxPadValue));
    resized_buffer_.copyTo(letterbox_buffer_(cv::Rect(pad_x, pad_y, new_w, new_h)));

    // buoc 4: chuyen doi bgr sang rgb
    cv::cvtColor(letterbox_buffer_, rgb_buffer_, cv::COLOR_BGR2RGB);

    // buoc 5-7: chuyen uint8 hwc sang fp32 nchw chuan hoa ve [0, 1]
    const size_t plane_size = static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h);
    float* dst_r = input_tensor_values_.data();
    float* dst_g = dst_r + plane_size;
    float* dst_b = dst_g + plane_size;
    constexpr float kInv255 = 1.0f / 255.0f;

    for (int y = 0; y < dst_h; ++y) {
        const uint8_t* src_row = rgb_buffer_.ptr<uint8_t>(y);
        const size_t row_offset = static_cast<size_t>(y) * static_cast<size_t>(dst_w);
        for (int x = 0; x < dst_w; ++x) {
            const size_t dst_idx = row_offset + static_cast<size_t>(x);
            const size_t src_idx = static_cast<size_t>(x) * 3;
            dst_r[dst_idx] = static_cast<float>(src_row[src_idx + 0]) * kInv255;
            dst_g[dst_idx] = static_cast<float>(src_row[src_idx + 1]) * kInv255;
            dst_b[dst_idx] = static_cast<float>(src_row[src_idx + 2]) * kInv255;
        }
    }

    return info;
}

std::vector<Detection> Detector::detect(const cv::Mat& frame, double* inference_ms) {
    if (frame.empty()) {
        throw std::invalid_argument("frame dau vao rong");
    }
    if (frame.type() != CV_8UC3) {
        throw std::invalid_argument("frame dau vao phai co dinh dang bgr 8-bit 3 kenh (cv_8uc3)");
    }

    const LetterboxInfo letterbox = preprocess(frame);

    // buoc 8: tao input tensor tu buffer da tien xu ly
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info_,
        input_tensor_values_.data(),
        input_tensor_values_.size(),
        input_shape_.data(),
        input_shape_.size());

    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};

    const auto t_start = std::chrono::steady_clock::now();
    std::vector<Ort::Value> outputs = session_.Run(
        Ort::RunOptions{nullptr},
        input_names,
        &input_tensor,
        1,
        output_names,
        1);
    const auto t_end = std::chrono::steady_clock::now();

    if (inference_ms != nullptr) {
        *inference_ms =
            std::chrono::duration<double, std::milli>(t_end - t_start).count();
    }

    if (outputs.empty() || !outputs[0].IsTensor()) {
        throw std::runtime_error("onnx runtime khong tra ve output tensor hop le");
    }

    return postprocess(outputs[0], letterbox, frame.cols, frame.rows);
}

std::vector<Detection> Detector::postprocess(
    const Ort::Value& output_tensor,
    const LetterboxInfo& letterbox,
    int frame_width,
    int frame_height) {
    const auto tensor_info = output_tensor.GetTensorTypeAndShapeInfo();
    if (tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("kieu du lieu output tensor thuc te khong phai float32");
    }

    const std::vector<int64_t> shape = tensor_info.GetShape();
    last_output_shape_ = shape;
    if (shape.size() != 3 || shape[0] != 1) {
        throw std::runtime_error(
            "output tensor thuc te khong ho tro: " + shape_to_string(shape));
    }

    bool channels_first = false;
    int64_t num_channels = 0;
    int64_t num_anchors = 0;

    if (shape[1] > kYoloBoxChannels && shape[2] > 0 && shape[1] < shape[2]) {
        channels_first = true;
        num_channels = shape[1];
        num_anchors = shape[2];
    } else if (shape[2] > kYoloBoxChannels && shape[1] > 0 && shape[2] < shape[1]) {
        channels_first = false;
        num_anchors = shape[1];
        num_channels = shape[2];
    } else {
        throw std::runtime_error(
            "output shape thuc te khong ho tro (ky vong [1, 4+c, n] hoac [1, n, 4+c]): " +
            shape_to_string(shape));
    }

    const int detected_classes = static_cast<int>(num_channels - kYoloBoxChannels);
    if (detected_classes < 1 || detected_classes > kMaxSupportedClasses) {
        throw std::runtime_error(
            "so class thuc te khong hop le: " + std::to_string(detected_classes));
    }
    if (detected_classes == 81 && !using_custom_labels_) {
        throw std::runtime_error(
            "phat hien 85 kenh output (co the la model co objectness, khong ho tro mac dinh): " +
            shape_to_string(shape));
    }
    num_classes_ = detected_classes;

    const float* raw_data = output_tensor.GetTensorData<float>();
    if (raw_data == nullptr) {
        throw std::runtime_error("khong the truy cap du lieu output tensor");
    }

    // ham truy cap gia tri theo layout [1, c, n] hoac [1, n, c]
    auto at_value = [raw_data, channels_first, num_channels, num_anchors](
                        int64_t channel, int64_t anchor) -> float {
        if (channels_first) {
            return raw_data[channel * num_anchors + anchor];
        }
        return raw_data[anchor * num_channels + channel];
    };

    // quet argmax toi uu cache cho ca model nhieu class (vd: 601 class oiv7)
    const size_t anchor_count = static_cast<size_t>(num_anchors);
    best_scores_buffer_.assign(anchor_count, 0.0f);
    best_classes_buffer_.assign(anchor_count, -1);

    if (channels_first) {
        for (int c = 0; c < detected_classes; ++c) {
            const float* class_row =
                raw_data + static_cast<int64_t>(kYoloBoxChannels + c) * num_anchors;
            for (size_t i = 0; i < anchor_count; ++i) {
                const float score = class_row[i];
                if (score > best_scores_buffer_[i]) {
                    best_scores_buffer_[i] = score;
                    best_classes_buffer_[i] = c;
                }
            }
        }
    } else {
        for (size_t i = 0; i < anchor_count; ++i) {
            const float* anchor_row =
                raw_data + static_cast<int64_t>(i) * num_channels + kYoloBoxChannels;
            float best_score = 0.0f;
            int best_class = -1;
            for (int c = 0; c < detected_classes; ++c) {
                const float score = anchor_row[c];
                if (score > best_score) {
                    best_score = score;
                    best_class = c;
                }
            }
            best_scores_buffer_[i] = best_score;
            best_classes_buffer_[i] = best_class;
        }
    }

    // chi ap dung bo loc 6 class coco khi model la coco 80 class va khong bat --all-classes
    const bool apply_coco_filter = is_coco_model() && !config_.all_coco_classes;

    // gom candidate theo tung class de chay nms doc lap theo class
    std::unordered_map<int, std::vector<cv::Rect>> boxes_by_class;
    std::unordered_map<int, std::vector<float>> scores_by_class;

    for (int64_t i = 0; i < num_anchors; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const float best_score = best_scores_buffer_[idx];
        const int best_class_id = best_classes_buffer_[idx];

        if (best_score < config_.confidence_threshold || best_class_id < 0) {
            continue;
        }
        if (apply_coco_filter && !is_allowed_class(best_class_id)) {
            continue;
        }

        const float cx = at_value(0, i);
        const float cy = at_value(1, i);
        const float bw = at_value(2, i);
        const float bh = at_value(3, i);

        if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(bw) || !std::isfinite(bh) ||
            bw <= 0.0f || bh <= 0.0f) {
            continue;
        }

        // anh xa nguoc tu toa do letterbox ve toa do frame goc
        float x1 = (cx - 0.5f * bw - static_cast<float>(letterbox.pad_x)) / letterbox.scale_x;
        float y1 = (cy - 0.5f * bh - static_cast<float>(letterbox.pad_y)) / letterbox.scale_y;
        float x2 = (cx + 0.5f * bw - static_cast<float>(letterbox.pad_x)) / letterbox.scale_x;
        float y2 = (cy + 0.5f * bh - static_cast<float>(letterbox.pad_y)) / letterbox.scale_y;

        // cat bounding box vao gioi han frame goc
        x1 = std::clamp(x1, 0.0f, static_cast<float>(frame_width));
        y1 = std::clamp(y1, 0.0f, static_cast<float>(frame_height));
        x2 = std::clamp(x2, 0.0f, static_cast<float>(frame_width));
        y2 = std::clamp(y2, 0.0f, static_cast<float>(frame_height));

        const int ix1 = static_cast<int>(std::floor(x1));
        const int iy1 = static_cast<int>(std::floor(y1));
        const int ix2 = static_cast<int>(std::ceil(x2));
        const int iy2 = static_cast<int>(std::ceil(y2));

        const int rect_w = std::min(ix2, frame_width) - std::max(ix1, 0);
        const int rect_h = std::min(iy2, frame_height) - std::max(iy1, 0);
        if (rect_w <= 0 || rect_h <= 0) {
            continue;
        }

        boxes_by_class[best_class_id].emplace_back(
            std::max(ix1, 0), std::max(iy1, 0), rect_w, rect_h);
        scores_by_class[best_class_id].push_back(best_score);
    }

    // chay nms rieng cho tung class de tranh loai nham cac loai vat the khac nhau
    std::vector<Detection> results;
    std::vector<int> keep_indices;

    for (const auto& kv : boxes_by_class) {
        const int class_id = kv.first;
        const auto& class_boxes = kv.second;
        if (class_boxes.empty()) {
            continue;
        }

        const auto& class_scores = scores_by_class.at(class_id);
        keep_indices.clear();

        cv::dnn::NMSBoxes(
            class_boxes,
            class_scores,
            config_.confidence_threshold,
            config_.nms_iou_threshold,
            keep_indices);

        const std::string label = resolve_class_name(class_id);
        for (int idx : keep_indices) {
            Detection det;
            det.class_id = class_id;
            det.class_name = label;
            det.confidence = class_scores[static_cast<size_t>(idx)];
            det.bbox = class_boxes[static_cast<size_t>(idx)];
            results.push_back(std::move(det));
        }
    }

    std::sort(results.begin(), results.end(), [](const Detection& a, const Detection& b) {
        return a.confidence > b.confidence;
    });

    return results;
}

}  // namespace pathsense
