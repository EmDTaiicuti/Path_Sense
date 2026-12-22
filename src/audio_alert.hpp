#ifndef PATHSENSE_AUDIO_ALERT_HPP
#define PATHSENSE_AUDIO_ALERT_HPP

#include <array>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "spatial_logic.hpp"

namespace pathsense {

// quan ly phat canh bao am thanh tren luong rieng voi cooldown
class AudioAlert {
public:
    explicit AudioAlert(
        const std::filesystem::path& sounds_dir,
        std::chrono::milliseconds cooldown = std::chrono::milliseconds(3000));
    ~AudioAlert();

    // cam sao chep va di chuyen vi so huu thread, mutex va condition_variable
    AudioAlert(const AudioAlert&) = delete;
    AudioAlert& operator=(const AudioAlert&) = delete;
    AudioAlert(AudioAlert&&) = delete;
    AudioAlert& operator=(AudioAlert&&) = delete;

    // gui canh bao uu tien cao nhat cua frame hien tai (khong block luong chinh)
    void submit_alert(Region region, float priority, bool urgent = false);

    // am bao loi he thong: nguoi dung khong nhin duoc man hinh nen phai nghe thay
    static void system_fault();

    // dung luong am thanh va cat am thanh dang phat mot cach an toan
    void stop();

    std::chrono::milliseconds cooldown() const noexcept { return cooldown_; }

private:
    struct PendingAlert {
        Region region = Region::Center;
        float priority = 0.0f;
        bool urgent = false;
        std::chrono::steady_clock::time_point created_at;
    };

    static size_t region_index(Region region) noexcept;
    void prepare_wav_paths(const std::filesystem::path& sounds_dir);
    void worker_loop();
    void play_region_alert(Region region, bool urgent);
    bool in_cooldown(std::chrono::steady_clock::time_point now, bool urgent, Region region) const;

    std::chrono::milliseconds cooldown_;
    std::array<std::filesystem::path, 3> wav_paths_;
    std::array<bool, 3> wav_available_{false, false, false};

    std::mutex mutex_;
    std::condition_variable cv_;
    std::optional<PendingAlert> pending_alert_;
    bool has_alerted_ = false;
    std::chrono::steady_clock::time_point last_alert_start_time_{};
    bool last_urgent_ = false;
    Region last_region_ = Region::Center;
    bool stop_requested_ = false;
    bool stopped_ = false;

    std::thread worker_;
};

}  // namespace pathsense

#endif  // ket thuc include guard audio_alert
