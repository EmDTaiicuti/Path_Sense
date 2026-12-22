#include "spatial_logic.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>

namespace pathsense {
namespace {

constexpr float kPriorityEpsilon = 1e-6f;

bool is_higher_priority(
    const AnalyzedObject& candidate,
    const AnalyzedObject& current_best,
    float frame_center_x) {
    if (std::fabs(candidate.priority - current_best.priority) > kPriorityEpsilon) {
        return candidate.priority > current_best.priority;
    }
    // hoa diem: uu tien bounding box cao hon
    if (std::fabs(candidate.height_ratio - current_best.height_ratio) > kPriorityEpsilon) {
        return candidate.height_ratio > current_best.height_ratio;
    }
    // hoa tiep: uu tien vung giua
    const bool cand_center = (candidate.region == Region::Center);
    const bool best_center = (current_best.region == Region::Center);
    if (cand_center != best_center) {
        return cand_center;
    }
    // hoa tiep: uu tien confidence cao hon
    if (std::fabs(candidate.detection.confidence - current_best.detection.confidence) >
        kPriorityEpsilon) {
        return candidate.detection.confidence > current_best.detection.confidence;
    }
    // hoa tiep: uu tien vat the co tam gan truc giua frame hon
    const float cand_cx = static_cast<float>(candidate.detection.bbox.x) +
                          0.5f * static_cast<float>(candidate.detection.bbox.width);
    const float best_cx = static_cast<float>(current_best.detection.bbox.x) +
                          0.5f * static_cast<float>(current_best.detection.bbox.width);
    const float cand_dist = std::fabs(cand_cx - frame_center_x);
    const float best_dist = std::fabs(best_cx - frame_center_x);
    if (std::fabs(cand_dist - best_dist) > kPriorityEpsilon) {
        return cand_dist < best_dist;
    }
    // buoc cuoi: dam bao thu tu on dinh theo class id
    return candidate.detection.class_id < current_best.detection.class_id;
}

// vat nguy hiem can bao som va uu tien cao (ten class COCO va Open Images)
bool is_hazard(std::string n) {
    std::transform(n.begin(), n.end(), n.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    for (const char* k : {"car", "bus", "truck", "motorcycle", "bicycle", "van", "taxi",
                          "vehicle", "land vehicle", "train", "stairs", "pothole", "open manhole"}) {
        if (n == k) return true;
    }
    return false;
}

}  // namespace

std::string region_to_string(Region region) {
    switch (region) {
        case Region::Left:
            return "trai";
        case Region::Center:
            return "giua";
        case Region::Right:
            return "phai";
    }
    return "giua";
}

std::string proximity_to_string(ProximityLevel level) {
    switch (level) {
        case ProximityLevel::Small:
            return "nho";
        case ProximityLevel::Near:
            return "gan";
        case ProximityLevel::VeryNear:
            return "rat_gan";
    }
    return "nho";
}

SpatialAnalyzer::SpatialAnalyzer(const SpatialConfig& config)
    : config_(config) {
    if (config_.near_height_ratio <= 0.0f ||
        config_.very_near_height_ratio <= config_.near_height_ratio) {
        throw std::invalid_argument("nguong near_height_ratio va very_near_height_ratio khong hop le");
    }
    if (config_.min_stable_frames < 1) {
        throw std::invalid_argument("min_stable_frames phai lon hon hoac bang 1");
    }
    if (config_.max_missed_frames < 0) {
        throw std::invalid_argument("max_missed_frames khong duoc am");
    }
}

void SpatialAnalyzer::reset() {
    tracks_.clear();
    next_track_id_ = 1;
}

Region SpatialAnalyzer::classify_region(const cv::Rect& bbox, int frame_width) const noexcept {
    const float center_x =
        static_cast<float>(bbox.x) + 0.5f * static_cast<float>(bbox.width);
    // khung bao che qua nua vung giua thi coi la chan duong di
    const float third = static_cast<float>(frame_width) / 3.0f;
    const float overlap =
        std::min(static_cast<float>(bbox.x + bbox.width), 2.0f * third) -
        std::max(static_cast<float>(bbox.x), third);
    if (overlap >= 0.5f * third) {
        return Region::Center;
    }
    const float norm_x = center_x / static_cast<float>(frame_width);
    if (norm_x < (1.0f / 3.0f)) {
        return Region::Left;
    }
    if (norm_x < (2.0f / 3.0f)) {
        return Region::Center;
    }
    return Region::Right;
}

ProximityLevel SpatialAnalyzer::classify_proximity(float height_ratio) const noexcept {
    if (height_ratio >= config_.very_near_height_ratio) {
        return ProximityLevel::VeryNear;
    }
    if (height_ratio >= config_.near_height_ratio) {
        return ProximityLevel::Near;
    }
    return ProximityLevel::Small;
}

float SpatialAnalyzer::compute_region_score(Region region) const noexcept {
    switch (region) {
        case Region::Left:
            return std::clamp(config_.region_score_left, 0.0f, 1.0f);
        case Region::Center:
            return std::clamp(config_.region_score_center, 0.0f, 1.0f);
        case Region::Right:
            return std::clamp(config_.region_score_right, 0.0f, 1.0f);
    }
    return 0.55f;
}

float SpatialAnalyzer::compute_iou(const cv::Rect& a, const cv::Rect& b) noexcept {
    const int inter_x1 = std::max(a.x, b.x);
    const int inter_y1 = std::max(a.y, b.y);
    const int inter_x2 = std::min(a.x + a.width, b.x + b.width);
    const int inter_y2 = std::min(a.y + a.height, b.y + b.height);

    const int inter_w = std::max(0, inter_x2 - inter_x1);
    const int inter_h = std::max(0, inter_y2 - inter_y1);
    const float inter_area = static_cast<float>(inter_w * inter_h);
    if (inter_area <= 0.0f) {
        return 0.0f;
    }

    const float area_a = static_cast<float>(a.width * a.height);
    const float area_b = static_cast<float>(b.width * b.height);
    const float union_area = area_a + area_b - inter_area;
    if (union_area <= 0.0f) {
        return 0.0f;
    }
    return inter_area / union_area;
}

SpatialResult SpatialAnalyzer::analyze(
    const std::vector<Detection>& detections,
    int frame_width,
    int frame_height) {
    if (frame_width <= 0 || frame_height <= 0) {
        throw std::invalid_argument("kich thuoc frame de phan tich khong gian phai lon hon 0");
    }

    SpatialResult result;
    result.objects.reserve(detections.size());

    // tao danh sach cap (track, detection, iou) cung class id de ghep 1-1 theo iou giam dan
    struct MatchPair {
        size_t track_idx;
        size_t det_idx;
        float iou;
    };

    std::vector<MatchPair> candidates;
    for (size_t t = 0; t < tracks_.size(); ++t) {
        for (size_t d = 0; d < detections.size(); ++d) {
            if (tracks_[t].class_id != detections[d].class_id) {
                continue;
            }
            const float iou = compute_iou(tracks_[t].bbox, detections[d].bbox);
            if (iou >= config_.track_iou_threshold) {
                candidates.push_back(MatchPair{t, d, iou});
            }
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const MatchPair& a, const MatchPair& b) {
        return a.iou > b.iou;
    });

    std::vector<bool> track_matched(tracks_.size(), false);
    std::vector<int> det_track_id(detections.size(), -1);
    std::vector<int> det_stable_frames(detections.size(), 1);

    for (const auto& pair : candidates) {
        if (track_matched[pair.track_idx] || det_track_id[pair.det_idx] != -1) {
            continue;
        }
        track_matched[pair.track_idx] = true;
        TrackState& track = tracks_[pair.track_idx];
        track.bbox = detections[pair.det_idx].bbox;
        track.missed = 0;
        track.hits = std::min(track.hits + 1, 10000);

        det_track_id[pair.det_idx] = track.id;
        det_stable_frames[pair.det_idx] = track.hits;
    }

    // tang so frame mat dau cho cac track khong duoc ghep va xoa track cu
    for (size_t t = 0; t < tracks_.size(); ++t) {
        if (!track_matched[t]) {
            tracks_[t].missed += 1;
        }
    }
    tracks_.erase(
        std::remove_if(
            tracks_.begin(),
            tracks_.end(),
            [this](const TrackState& track) { return track.missed > config_.max_missed_frames; }),
        tracks_.end());

    // tao track moi cho detection chua duoc ghep
    for (size_t d = 0; d < detections.size(); ++d) {
        if (det_track_id[d] != -1) {
            continue;
        }
        TrackState new_track;
        new_track.id = next_track_id_++;
        new_track.class_id = detections[d].class_id;
        new_track.bbox = detections[d].bbox;
        new_track.hits = 1;
        new_track.missed = 0;
        tracks_.push_back(new_track);

        det_track_id[d] = new_track.id;
        det_stable_frames[d] = new_track.hits;
    }

    // tinh diem uu tien va chon mot canh bao cao nhat trong so cac vat the on dinh
    const float frame_center_x = 0.5f * static_cast<float>(frame_width);
    for (size_t d = 0; d < detections.size(); ++d) {
        AnalyzedObject obj;
        obj.detection = detections[d];
        obj.region = classify_region(detections[d].bbox, frame_width);
        obj.height_ratio = std::clamp(
            static_cast<float>(detections[d].bbox.height) / static_cast<float>(frame_height),
            0.0f,
            1.0f);
        obj.proximity = classify_proximity(obj.height_ratio);

        // gioi han tung thanh phan diem trong [0, 1] truoc khi nhan trong so
        obj.proximity_score = std::clamp(obj.height_ratio, 0.0f, 1.0f);
        obj.region_score = compute_region_score(obj.region);
        const float conf_score = std::clamp(detections[d].confidence, 0.0f, 1.0f);

        obj.priority = config_.weight_proximity * obj.proximity_score +
                       config_.weight_region * obj.region_score +
                       config_.weight_confidence * conf_score;

        obj.track_id = det_track_id[d];
        obj.stable_frames = det_stable_frames[d];
        obj.is_stable = (obj.stable_frames >= config_.min_stable_frames);

        const bool hazard = is_hazard(obj.detection.class_name);
        bool approaching = false;
        for (auto& track : tracks_) {
            if (track.id != obj.track_id) continue;
            if (track.smooth_height > 0.0f) {
                const float previous = track.smooth_height;
                track.smooth_height = 0.6f * previous + 0.4f * obj.height_ratio;
                track.growth = 0.7f * track.growth + 0.3f * (track.smooth_height - previous);
            } else {
                track.smooth_height = obj.height_ratio;
            }
            approaching = track.growth > 0.006f && obj.height_ratio > 0.10f;
        }
        // day khung sat mep duoi anh: vat thap nhung co the dang o ngay truoc chan
        const bool at_feet =
            detections[d].bbox.y + detections[d].bbox.height >= 0.92f * frame_height &&
            obj.height_ratio >= 0.12f;
        // nguy hiem duoi mat dat thuong det trong anh: xet theo vi tri day khung
        const std::string& label = obj.detection.class_name;
        const bool ground = (label == "pothole" || label == "open manhole" || label == "curb") &&
            detections[d].bbox.y + detections[d].bbox.height >= 0.70f * frame_height;
        const bool relevant = ground || obj.proximity != ProximityLevel::Small || at_feet ||
                              approaching || (hazard && obj.height_ratio >= 0.15f);
        obj.is_urgent = (ground && label != "curb") || obj.proximity == ProximityLevel::VeryNear ||
                        (hazard && (approaching || obj.proximity == ProximityLevel::Near));
        if (hazard) obj.priority += 0.25f;
        if (obj.is_urgent) obj.priority += 1.0f;

        if (obj.is_stable && relevant) {
            if (!result.top_alert.has_value() ||
                is_higher_priority(obj, *result.top_alert, frame_center_x)) {
                result.top_alert = obj;
            }
        }

        result.objects.push_back(std::move(obj));
    }

    return result;
}

}  // namespace pathsense
