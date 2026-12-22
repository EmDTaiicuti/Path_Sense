#ifndef PATHSENSE_SPATIAL_LOGIC_HPP
#define PATHSENSE_SPATIAL_LOGIC_HPP

#include <optional>
#include <string>
#include <vector>

#include "detector.hpp"

namespace pathsense {

// ba vung doc tren khung hinh
enum class Region {
    Left,
    Center,
    Right
};

// muc do gan tuong doi dua tren ty le chieu cao bounding box (heuristic)
enum class ProximityLevel {
    Small,
    Near,
    VeryNear
};

// cau hinh cho logic khong gian va chong nhap nhay
struct SpatialConfig {
    float near_height_ratio = 0.25f;
    float very_near_height_ratio = 0.50f;

    float weight_proximity = 0.50f;
    float weight_region = 0.35f;
    float weight_confidence = 0.15f;

    float region_score_left = 0.55f;
    float region_score_center = 1.00f;
    float region_score_right = 0.55f;

    float track_iou_threshold = 0.30f;
    int min_stable_frames = 3;
    int max_missed_frames = 5;
};

// thong tin mot vat the sau khi phan tich vi tri, kich thuoc va do uu tien
struct AnalyzedObject {
    Detection detection;
    Region region = Region::Center;
    ProximityLevel proximity = ProximityLevel::Small;
    float height_ratio = 0.0f;
    float proximity_score = 0.0f;
    float region_score = 0.0f;
    float priority = 0.0f;
    int track_id = -1;
    int stable_frames = 0;
    bool is_stable = false;
    bool is_urgent = false;
};

// ket qua phan tich mot frame gom toan bo vat the va mot canh bao uu tien cao nhat
struct SpatialResult {
    std::vector<AnalyzedObject> objects;
    std::optional<AnalyzedObject> top_alert;
};

std::string region_to_string(Region region);
std::string proximity_to_string(ProximityLevel level);

class SpatialAnalyzer {
public:
    explicit SpatialAnalyzer(const SpatialConfig& config = SpatialConfig{});

    // phan tich danh sach detection trong mot frame va cap nhat trang thai on dinh
    SpatialResult analyze(
        const std::vector<Detection>& detections,
        int frame_width,
        int frame_height);

    // xoa toan bo trang thai theo doi tam thoi
    void reset();

    const SpatialConfig& config() const noexcept { return config_; }

private:
    struct TrackState {
        int id = -1;
        int class_id = -1;
        cv::Rect bbox;
        int hits = 0;
        int missed = 0;
        float smooth_height = 0.0f;
        float growth = 0.0f;  // toc do to ra moi frame
    };

    Region classify_region(const cv::Rect& bbox, int frame_width) const noexcept;
    ProximityLevel classify_proximity(float height_ratio) const noexcept;
    float compute_region_score(Region region) const noexcept;
    static float compute_iou(const cv::Rect& a, const cv::Rect& b) noexcept;

    SpatialConfig config_;
    std::vector<TrackState> tracks_;
    int next_track_id_ = 1;
};

}  // namespace pathsense

#endif  // ket thuc include guard spatial_logic
