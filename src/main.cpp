#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <system_error>

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "audio_alert.hpp"
#include "detector.hpp"
#include "spatial_logic.hpp"

namespace {

constexpr const char* kWindowName = "PathSense - Debug View";
constexpr double kFpsSmoothingAlpha = 0.2;
constexpr int kMaxConsecutiveCameraFailures = 10;

struct AppOptions {
    bool use_camera = true;
    int camera_index = 0;
    std::filesystem::path video_path;
    std::filesystem::path model_path;
    std::filesystem::path labels_path;
    std::filesystem::path sounds_dir;
    bool custom_model = false;
    bool custom_labels = false;
    bool custom_sounds = false;
    bool custom_threads = false;
    bool custom_conf = false;
    int intra_op_threads = 4;
    float conf_threshold = 0.35f;
    float nms_iou_threshold = 0.45f;
    int cooldown_ms = 3000;
    bool all_classes = false;
};

std::filesystem::path get_executable_dir(const char* argv0) {
#ifdef _WIN32
    std::wstring buffer(MAX_PATH, L'\0');
    DWORD len = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    while (len == buffer.size() && buffer.size() < 32768) {
        buffer.resize(buffer.size() * 2, L'\0');
        len = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    }
    if (len > 0 && len < buffer.size()) {
        buffer.resize(len);
        return std::filesystem::path(buffer).parent_path();
    }
#endif
    if (argv0 != nullptr && argv0[0] != '\0') {
        std::error_code ec;
        const std::filesystem::path p = std::filesystem::absolute(std::filesystem::path(argv0), ec);
        if (!ec && p.has_parent_path()) {
            return p.parent_path();
        }
    }
    return std::filesystem::current_path();
}

std::filesystem::path resolve_default_resource(
    const std::filesystem::path& exe_dir,
    const std::filesystem::path& relative_path) {
    const std::filesystem::path beside_exe = exe_dir / relative_path;
    std::error_code ec;
    if (std::filesystem::exists(beside_exe, ec) && !ec) {
        return beside_exe;
    }
    const std::filesystem::path from_cwd = std::filesystem::current_path() / relative_path;
    if (std::filesystem::exists(from_cwd, ec) && !ec) {
        return from_cwd;
    }
    return beside_exe;
}

void print_usage(const char* prog_name) {
    std::cout
        << "Su dung:\n"
        << "  " << prog_name << "                          mo webcam mac dinh (0)\n"
        << "  " << prog_name << " \"duong/dan/video.mp4\"    doc tu file video\n"
        << "Tuy chon:\n"
        << "  --model <duong_dan>      duong dan toi file onnx (mac dinh: yolov8s-oiv7/yolo26s/yolo26n/yolo11n)\n"
        << "  --labels <duong_dan>     file .names chua ten cac class (tu dong tim canh model neu bo qua)\n"
        << "  --sounds <thu_muc>       thu muc chua trai.wav, giua.wav, phai.wav\n"
        << "  --camera <chi_so>        chi so webcam (mac dinh: 0)\n"
        << "  --threads <so_luong>     so thread intra-op (mac dinh: 8 cho oiv7, 4 cho coco)\n"
        << "  --conf <nguong>          nguong confidence tu 0 den 1 (mac dinh: 0.25 cho oiv7, 0.35 cho coco)\n"
        << "  --iou <nguong>           nguong iou cho nms tu 0 den 1 (mac dinh: 0.45)\n"
        << "  --cooldown <ms>          thoi gian cho canh bao am thanh (mac dinh: 3000)\n"
        << "  --all-classes            hien thi toan bo 80 class coco (voi model oiv7 luon hien du 601 class)\n"
        << "  --help                   hien thi huong dan\n";
}

bool parse_int_arg(const std::string& value, int& out) {
    try {
        size_t pos = 0;
        const int parsed = std::stoi(value, &pos);
        if (pos != value.size()) {
            return false;
        }
        out = parsed;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool parse_float_arg(const std::string& value, float& out) {
    try {
        size_t pos = 0;
        const float parsed = std::stof(value, &pos);
        if (pos != value.size() || !std::isfinite(parsed)) {
            return false;
        }
        out = parsed;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool parse_args(int argc, char* argv[], AppOptions& options, bool& show_help) {
    show_help = false;
    bool positional_video_set = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            show_help = true;
            return true;
        }
        if (arg == "--model") {
            if (i + 1 >= argc) {
                std::cerr << "[loi] thieu gia tri cho --model\n";
                return false;
            }
            options.model_path = std::filesystem::path(argv[++i]);
            options.custom_model = true;
            continue;
        }
        if (arg == "--labels") {
            if (i + 1 >= argc) {
                std::cerr << "[loi] thieu gia tri cho --labels\n";
                return false;
            }
            options.labels_path = std::filesystem::path(argv[++i]);
            options.custom_labels = true;
            continue;
        }
        if (arg == "--sounds") {
            if (i + 1 >= argc) {
                std::cerr << "[loi] thieu gia tri cho --sounds\n";
                return false;
            }
            options.sounds_dir = std::filesystem::path(argv[++i]);
            options.custom_sounds = true;
            continue;
        }
        if (arg == "--camera") {
            if (i + 1 >= argc || !parse_int_arg(argv[++i], options.camera_index) ||
                options.camera_index < 0) {
                std::cerr << "[loi] gia tri khong hop le cho --camera (phai la so nguyen >= 0)\n";
                return false;
            }
            options.use_camera = true;
            continue;
        }
        if (arg == "--threads") {
            if (i + 1 >= argc || !parse_int_arg(argv[++i], options.intra_op_threads) ||
                options.intra_op_threads < 0) {
                std::cerr << "[loi] gia tri khong hop le cho --threads (phai >= 0)\n";
                return false;
            }
            options.custom_threads = true;
            continue;
        }
        if (arg == "--conf") {
            if (i + 1 >= argc || !parse_float_arg(argv[++i], options.conf_threshold) ||
                options.conf_threshold < 0.0f || options.conf_threshold > 1.0f) {
                std::cerr << "[loi] gia tri khong hop le cho --conf (phai trong [0, 1])\n";
                return false;
            }
            options.custom_conf = true;
            continue;
        }
        if (arg == "--iou") {
            if (i + 1 >= argc || !parse_float_arg(argv[++i], options.nms_iou_threshold) ||
                options.nms_iou_threshold < 0.0f || options.nms_iou_threshold > 1.0f) {
                std::cerr << "[loi] gia tri khong hop le cho --iou (phai trong [0, 1])\n";
                return false;
            }
            continue;
        }
        if (arg == "--all-classes") {
            options.all_classes = true;
            continue;
        }
        if (arg == "--cooldown") {
            if (i + 1 >= argc || !parse_int_arg(argv[++i], options.cooldown_ms) ||
                options.cooldown_ms < 0) {
                std::cerr << "[loi] gia tri khong hop le cho --cooldown (phai >= 0)\n";
                return false;
            }
            continue;
        }
        if (!arg.empty() && arg[0] == '-') {
            std::cerr << "[loi] tham so khong duoc ho tro: " << arg << "\n";
            return false;
        }
        if (positional_video_set) {
            std::cerr << "[loi] chi chap nhan mot duong dan video dau vao: " << arg << "\n";
            return false;
        }
        options.video_path = std::filesystem::path(arg);
        options.use_camera = false;
        positional_video_set = true;
    }

    return true;
}

cv::Scalar color_for_object(const pathsense::AnalyzedObject& obj, bool is_top_alert) {
    if (is_top_alert) {
        // do dam cho canh bao uu tien cao nhat
        return cv::Scalar(0, 0, 255);
    }
    switch (obj.proximity) {
        case pathsense::ProximityLevel::VeryNear:
            return cv::Scalar(0, 128, 255);
        case pathsense::ProximityLevel::Near:
            return cv::Scalar(0, 220, 255);
        case pathsense::ProximityLevel::Small:
            return cv::Scalar(0, 200, 0);
    }
    return cv::Scalar(0, 200, 0);
}

void draw_text_with_bg(
    cv::Mat& frame,
    const std::string& text,
    int x,
    int y,
    double font_scale,
    const cv::Scalar& text_color,
    const cv::Scalar& bg_color,
    int thickness) {
    int baseline = 0;
    const cv::Size text_size =
        cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, font_scale, thickness, &baseline);

    const int pad = 3;
    const int max_x = std::max(0, frame.cols - text_size.width - pad * 2);
    const int clamped_x = std::clamp(x, 0, max_x);
    const int min_y = text_size.height + pad;
    const int max_y = std::max(min_y, frame.rows - baseline - pad);
    const int clamped_y = std::clamp(y, min_y, max_y);

    const cv::Rect bg_rect(
        clamped_x,
        clamped_y - text_size.height - pad,
        std::min(text_size.width + pad * 2, frame.cols - clamped_x),
        std::min(text_size.height + baseline + pad * 2, frame.rows - (clamped_y - text_size.height - pad)));
    cv::rectangle(frame, bg_rect, bg_color, cv::FILLED);
    cv::putText(
        frame,
        text,
        cv::Point(clamped_x + pad, clamped_y),
        cv::FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_color,
        thickness,
        cv::LINE_AA);
}

void draw_debug_overlay(
    cv::Mat& frame,
    const pathsense::SpatialResult& spatial_result,
    double fps,
    double inference_ms,
    double frame_ms) {
    const int w = frame.cols;
    const int h = frame.rows;
    const int line1_x = w / 3;
    const int line2_x = (2 * w) / 3;

    // ve hai duong doc chia khung hinh thanh ba vung bang nhau
    cv::line(frame, cv::Point(line1_x, 0), cv::Point(line1_x, h - 1), cv::Scalar(220, 220, 220), 1);
    cv::line(frame, cv::Point(line2_x, 0), cv::Point(line2_x, h - 1), cv::Scalar(220, 220, 220), 1);

    // ve nhan vung o phia tren moi cot
    draw_text_with_bg(frame, "trai", line1_x / 2 - 18, 26, 0.65, cv::Scalar(255, 255, 255), cv::Scalar(40, 40, 40), 1);
    draw_text_with_bg(frame, "giua", line1_x + (line2_x - line1_x) / 2 - 18, 26, 0.65, cv::Scalar(255, 255, 255), cv::Scalar(40, 40, 40), 1);
    draw_text_with_bg(frame, "phai", line2_x + (w - line2_x) / 2 - 18, 26, 0.65, cv::Scalar(255, 255, 255), cv::Scalar(40, 40, 40), 1);

    const int top_track_id =
        spatial_result.top_alert.has_value() ? spatial_result.top_alert->track_id : -1;

    for (const auto& obj : spatial_result.objects) {
        const bool is_top = (top_track_id != -1 && obj.track_id == top_track_id);
        const cv::Scalar color = color_for_object(obj, is_top);
        const int box_thickness = is_top ? 3 : 2;
        cv::rectangle(frame, obj.detection.bbox, color, box_thickness);

        std::ostringstream line1;
        line1 << obj.detection.class_name << " "
              << std::fixed << std::setprecision(2) << obj.detection.confidence
              << " [" << pathsense::region_to_string(obj.region) << "]";

        std::ostringstream line2;
        line2 << "h:" << std::fixed << std::setprecision(2) << obj.height_ratio
              << " p:" << std::setprecision(2) << obj.priority;
        if (!obj.is_stable) {
            line2 << " (s:" << obj.stable_frames << ")";
        } else if (is_top) {
            line2 << " *TOP*";
        }

        // uu tien dat nhan phia tren box; neu sat mep tren thi dat xuong trong/duoi box
        const int text_y1 = (obj.detection.bbox.y >= 40)
                                ? (obj.detection.bbox.y - 22)
                                : (obj.detection.bbox.y + 18);
        const int text_y2 = text_y1 + 19;

        draw_text_with_bg(frame, line1.str(), obj.detection.bbox.x, text_y1, 0.48, cv::Scalar(255, 255, 255), color, 1);
        draw_text_with_bg(frame, line2.str(), obj.detection.bbox.x, text_y2, 0.45, cv::Scalar(255, 255, 255), cv::Scalar(25, 25, 25), 1);
    }

    // hien thi thong tin hieu nang va canh bao uu tien o goc duoi ben trai
    std::ostringstream perf_text;
    perf_text << "FPS: " << std::fixed << std::setprecision(1) << fps
              << " | Infer: " << std::setprecision(1) << inference_ms << " ms"
              << " | Frame: " << std::setprecision(1) << frame_ms << " ms";
    draw_text_with_bg(frame, perf_text.str(), 8, h - 12, 0.55, cv::Scalar(0, 255, 200), cv::Scalar(20, 20, 20), 1);

    if (spatial_result.top_alert.has_value()) {
        const auto& top = *spatial_result.top_alert;
        std::ostringstream alert_text;
        alert_text << "Uu tien: " << top.detection.class_name
                   << " | vung: " << pathsense::region_to_string(top.region)
                   << " | h: " << std::fixed << std::setprecision(2) << top.height_ratio
                   << " | diem: " << std::setprecision(2) << top.priority;
        draw_text_with_bg(frame, alert_text.str(), 8, h - 38, 0.55, cv::Scalar(255, 255, 255), cv::Scalar(0, 0, 180), 1);
    }
}

void print_safety_notice() {
    std::cout
        << "================================================================\n"
        << "PathSense MVP - Nguyen mau ho tro nhan biet vat the do thi\n"
        << "CANH BAO AN TOAN: Day chi la nguyen mau ho tro nhan dien.\n"
        << "Khong su dung ket qua lam can cu duy nhat de dieu huong.\n"
        << "Ty le chieu cao KHONG phai la khoang cach vat ly tinh bang met.\n"
        << "Nhan 'q' trong cua so hien thi de thoat.\n"
        << "================================================================\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        // buoc 1: xac dinh duong dan tai nguyen va tham so dau vao
        AppOptions options;
        bool show_help = false;
        if (!parse_args(argc, argv, options, show_help)) {
            print_usage(argv[0]);
            return 1;
        }
        if (show_help) {
            print_usage(argv[0]);
            return 0;
        }

        const std::filesystem::path exe_dir = get_executable_dir(argv[0]);
        if (!options.custom_model) {
            const std::filesystem::path candidates[] = {
                std::filesystem::path("models") / "yolov8s-oiv7.onnx",
                std::filesystem::path("models") / "yolo26s.onnx",
                std::filesystem::path("models") / "yolo26n.onnx",
                std::filesystem::path("models") / "yolo11n.onnx",
            };
            bool found = false;
            for (const auto& rel : candidates) {
                const std::filesystem::path p = resolve_default_resource(exe_dir, rel);
                std::error_code ec;
                if (std::filesystem::exists(p, ec) && !ec) {
                    options.model_path = p;
                    found = true;
                    break;
                }
            }
            if (!found) {
                options.model_path = resolve_default_resource(exe_dir, candidates[0]);
            }
        }
        if (!options.custom_sounds) {
            options.sounds_dir = resolve_default_resource(exe_dir, std::filesystem::path("sounds"));
        }

        // toi uu mac dinh thread va conf theo dong model oiv7 (601 class) hay coco (80 class)
        const std::string model_filename = options.model_path.filename().string();
        const bool looks_like_oiv7 = (model_filename.find("oiv7") != std::string::npos);
        if (!options.custom_threads) {
            options.intra_op_threads = looks_like_oiv7 ? 8 : 4;
        }
        if (!options.custom_conf) {
            options.conf_threshold = looks_like_oiv7 ? 0.25f : 0.35f;
        }

        print_safety_notice();
        std::cout << "[info] model: " << options.model_path.string() << "\n";
        std::cout << "[info] sounds: " << options.sounds_dir.string() << "\n";

        // buoc 2-3: load model va khoi tao detector (tai su dung session trong ca vong lap)
        pathsense::DetectorConfig detector_config;
        detector_config.confidence_threshold = options.conf_threshold;
        detector_config.nms_iou_threshold = options.nms_iou_threshold;
        detector_config.intra_op_num_threads = options.intra_op_threads;
        detector_config.all_coco_classes = options.all_classes;
        if (options.custom_labels) {
            detector_config.labels_path = options.labels_path;
        }

        pathsense::Detector detector(options.model_path, detector_config);
        std::string class_mode;
        if (!detector.is_coco_model()) {
            class_mode = "all-" + std::to_string(detector.num_classes());
        } else {
            class_mode = detector.config().all_coco_classes ? "all-80-coco" : "6-urban";
        }
        std::cout << "[info] da load model thanh cong. input=" << detector.input_name()
                  << ", output=" << detector.output_name()
                  << ", total_classes=" << detector.num_classes()
                  << ", mode=" << class_mode
                  << ", threads=" << detector.config().intra_op_num_threads
                  << ", conf=" << detector.config().confidence_threshold
                  << "\n";

        // khoi tao module logic khong gian
        pathsense::SpatialConfig spatial_config;
        pathsense::SpatialAnalyzer spatial_analyzer(spatial_config);

        // buoc 4: khoi tao audio alert worker
        pathsense::AudioAlert audio_alert(
            options.sounds_dir,
            std::chrono::milliseconds(options.cooldown_ms));

        // buoc 5: mo webcam hoac video
        cv::VideoCapture cap;
        if (options.use_camera) {
            std::cout << "[info] dang mo webcam so " << options.camera_index << "...\n";
            cap.open(options.camera_index);
            if (!cap.isOpened()) {
                std::cerr << "[loi] khong mo duoc webcam so " << options.camera_index << ".\n";
                pathsense::AudioAlert::system_fault();
                audio_alert.stop();
                return 2;
            }
        } else {
            std::error_code ec;
            if (!std::filesystem::exists(options.video_path, ec) || ec) {
                std::cerr << "[loi] khong tim thay file video: " << options.video_path.string() << "\n";
                pathsense::AudioAlert::system_fault();
                audio_alert.stop();
                return 2;
            }
            std::cout << "[info] dang mo video: " << options.video_path.string() << "...\n";
            cap.open(options.video_path.string());
            if (!cap.isOpened()) {
                std::cerr << "[loi] khong mo duoc file video: " << options.video_path.string() << "\n";
                pathsense::AudioAlert::system_fault();
                audio_alert.stop();
                return 2;
            }
        }

        cv::namedWindow(kWindowName, cv::WINDOW_NORMAL);

        cv::Mat frame;
        double smoothed_fps = 0.0;
        double last_frame_ms = 0.0;
        bool has_prev_tick = false;
        auto prev_tick = std::chrono::steady_clock::now();
        int consecutive_failures = 0;
        int exit_code = 0;

        auto dark_since = std::chrono::steady_clock::now();

        // buoc 6-13: vong lap xu ly chinh
        while (true) {
            const auto frame_start = std::chrono::steady_clock::now();
            if (has_prev_tick) {
                const double cycle_ms =
                    std::chrono::duration<double, std::milli>(frame_start - prev_tick).count();
                if (cycle_ms > 0.0) {
                    const double inst_fps = 1000.0 / cycle_ms;
                    if (smoothed_fps <= 0.0) {
                        smoothed_fps = inst_fps;
                    } else {
                        smoothed_fps = kFpsSmoothingAlpha * inst_fps +
                                       (1.0 - kFpsSmoothingAlpha) * smoothed_fps;
                    }
                }
            }
            prev_tick = frame_start;
            has_prev_tick = true;

            if (!cap.read(frame) || frame.empty()) {
                if (!options.use_camera) {
                    std::cout << "[info] video da ket thuc.\n";
                    break;
                }
                if (++consecutive_failures >= kMaxConsecutiveCameraFailures) {
                    // khong tu thoat: bao loi bang am thanh va thu mo lai camera
                    std::cerr << "[loi] mat camera, dang thu ket noi lai...\n";
                    pathsense::AudioAlert::system_fault();
                    cap.release();
                    cap.open(options.camera_index);
                    consecutive_failures = 0;
                }
                const int k = cv::waitKey(100);
                if (k == 'q' || k == 'Q' || k == 27) break;
                continue;
            }
            consecutive_failures = 0;

            // camera bi che hoac qua toi: he thong dang "mu", phai bao cho nguoi dung
            const cv::Scalar mean = cv::mean(frame);
            const bool dark = (mean[0] + mean[1] + mean[2]) / 3.0 < 25.0;
            if (!dark) {
                dark_since = frame_start;
            } else if (frame_start - dark_since > std::chrono::seconds(2)) {
                pathsense::AudioAlert::system_fault();
                dark_since = frame_start + std::chrono::seconds(3);
            }

            double inference_ms = 0.0;
            const std::vector<pathsense::Detection> detections =
                detector.detect(frame, &inference_ms);

            const pathsense::SpatialResult spatial_result =
                spatial_analyzer.analyze(detections, frame.cols, frame.rows);

            if (spatial_result.top_alert.has_value()) {
                audio_alert.submit_alert(
                    spatial_result.top_alert->region,
                    spatial_result.top_alert->priority,
                    spatial_result.top_alert->is_urgent);
            }

            draw_debug_overlay(frame, spatial_result, smoothed_fps, inference_ms, last_frame_ms);
            cv::imshow(kWindowName, frame);

            const auto frame_end = std::chrono::steady_clock::now();
            last_frame_ms =
                std::chrono::duration<double, std::milli>(frame_end - frame_start).count();

            const int key = cv::waitKey(1);
            if (key == 'q' || key == 'Q' || key == 27) {
                std::cout << "[info] nguoi dung nhan phim thoat.\n";
                break;
            }
            if (cv::getWindowProperty(kWindowName, cv::WND_PROP_VISIBLE) < 1.0) {
                std::cout << "[info] cua so hien thi da dong.\n";
                break;
            }
        }

        // buoc 14: giai phong tai nguyen sach se
        audio_alert.stop();
        cap.release();
        cv::destroyAllWindows();
        return exit_code;
    } catch (const Ort::Exception& ex) {
        std::cerr << "[loi onnx runtime] " << ex.what() << "\n";
        pathsense::AudioAlert::system_fault();
        return 10;
    } catch (const cv::Exception& ex) {
        std::cerr << "[loi opencv] " << ex.what() << "\n";
        pathsense::AudioAlert::system_fault();
        return 11;
    } catch (const std::exception& ex) {
        std::cerr << "[loi] " << ex.what() << "\n";
        pathsense::AudioAlert::system_fault();
        return 12;
    }
}
