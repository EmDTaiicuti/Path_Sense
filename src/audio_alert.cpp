#include "audio_alert.hpp"

#include <algorithm>
#include <iostream>
#include <system_error>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mmsystem.h>
#endif

namespace pathsense {
namespace {

constexpr auto kMaxAlertStaleAge = std::chrono::milliseconds(500);

#ifdef _WIN32
constexpr DWORD kFallbackBeepDurationMs = 180;

DWORD fallback_beep_freq(Region region) noexcept {
    switch (region) {
        case Region::Left:
            return 660;
        case Region::Center:
            return 880;
        case Region::Right:
            return 1040;
    }
    return 880;
}
#endif

const char* wav_filename_for_region(Region region) noexcept {
    switch (region) {
        case Region::Left:
            return "trai.wav";
        case Region::Center:
            return "giua.wav";
        case Region::Right:
            return "phai.wav";
    }
    return "giua.wav";
}

}  // namespace

size_t AudioAlert::region_index(Region region) noexcept {
    switch (region) {
        case Region::Left:
            return 0;
        case Region::Center:
            return 1;
        case Region::Right:
            return 2;
    }
    return 1;
}

AudioAlert::AudioAlert(
    const std::filesystem::path& sounds_dir,
    std::chrono::milliseconds cooldown)
    : cooldown_(cooldown) {
    if (cooldown_.count() < 0) {
        cooldown_ = std::chrono::milliseconds(0);
    }

    // kiem tra wav mot lan duy nhat luc khoi dong de tranh spam log moi frame
    prepare_wav_paths(sounds_dir);

    worker_ = std::thread(&AudioAlert::worker_loop, this);
}

AudioAlert::~AudioAlert() {
    stop();
}

void AudioAlert::prepare_wav_paths(const std::filesystem::path& sounds_dir) {
    constexpr std::array<Region, 3> kRegions = {Region::Left, Region::Center, Region::Right};
    for (Region region : kRegions) {
        const size_t idx = region_index(region);
        const std::filesystem::path candidate = sounds_dir / wav_filename_for_region(region);
        wav_paths_[idx] = candidate;

        std::error_code ec;
        const bool exists = std::filesystem::exists(candidate, ec) &&
                            !ec &&
                            std::filesystem::is_regular_file(candidate, ec) &&
                            !ec;
        wav_available_[idx] = exists;

        if (!exists) {
            std::cerr << "[audio] khong tim thay " << candidate.string()
                      << ", se dung am bao beep du phong cho vung '"
                      << region_to_string(region) << "'.\n";
        }
    }
}

// canh bao khan duoc chen ngang: sau 1.3 s (du het cau noi), neu moi khan hoac doi huong.
// Cung mot nguy hiem thi lap lai sau 2 s.
bool AudioAlert::in_cooldown(
    std::chrono::steady_clock::time_point now, bool urgent, Region region) const {
    if (!has_alerted_) return false;
    auto wait = cooldown_;
    if (urgent) {
        const bool is_new = !last_urgent_ || region != last_region_;
        wait = std::min(wait, std::chrono::milliseconds(is_new ? 1300 : 2000));
    }
    return (now - last_alert_start_time_) < wait;
}

void AudioAlert::system_fault() {
#ifdef _WIN32
    for (int i = 0; i < 3; ++i) Beep(400, 250);
#else
    std::cout << "\a[audio] LOI HE THONG" << std::endl;
#endif
}

void AudioAlert::submit_alert(Region region, float priority, bool urgent) {
    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_requested_) {
            return;
        }
        // bo qua ngay neu dang trong thoi gian cooldown de khong tich luy canh bao cu
        if (in_cooldown(now, urgent, region)) {
            return;
        }
        // chi giu canh bao co do uu tien cao nhat va moi nhat
        if (!pending_alert_.has_value() || priority >= pending_alert_->priority) {
            pending_alert_ = PendingAlert{region, priority, urgent, now};
            cv_.notify_one();
        }
    }
}

void AudioAlert::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopped_) {
            return;
        }
        stop_requested_ = true;
        pending_alert_.reset();
    }
    cv_.notify_all();

#ifdef _WIN32
    // dung am thanh dang phat de tranh cho lau truoc khi join
    PlaySoundW(nullptr, nullptr, 0);
#endif

    if (worker_.joinable()) {
        worker_.join();
    }

#ifdef _WIN32
    // dam bao tat han neu luong worker vua kip bat dau phat ngay truoc luc dung
    PlaySoundW(nullptr, nullptr, 0);
#endif

    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopped_ = true;
    }
}

void AudioAlert::worker_loop() {
    while (true) {
        PendingAlert alert;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this]() { return stop_requested_ || pending_alert_.has_value(); });
            if (stop_requested_) {
                break;
            }
            if (!pending_alert_.has_value()) {
                continue;
            }

            alert = *pending_alert_;
            pending_alert_.reset();

            const auto now = std::chrono::steady_clock::now();
            // kiem tra lai cooldown va tuoi tho canh bao truoc khi phat
            if (in_cooldown(now, alert.urgent, alert.region)) {
                continue;
            }
            if ((now - alert.created_at) > kMaxAlertStaleAge) {
                continue;
            }

            // tinh cooldown tu thoi diem bat dau phat canh bao
            has_alerted_ = true;
            last_alert_start_time_ = now;
            last_urgent_ = alert.urgent;
            last_region_ = alert.region;
        }

        play_region_alert(alert.region, alert.urgent);
    }
}

void AudioAlert::play_region_alert(Region region, bool urgent) {
    const size_t idx = region_index(region);
#ifdef _WIN32
    if (urgent) {
        // hai tieng bip cao truoc cau noi de phan biet nguy hiem
        Beep(1500, 90);
        Beep(1500, 90);
    }
    if (wav_available_[idx]) {
        const std::wstring wide_path = wav_paths_[idx].wstring();
        // snd_async giup ham tra ve ngay va stop() cat duoc am thanh tuc thi
        const BOOL ok = PlaySoundW(
            wide_path.c_str(),
            nullptr,
            SND_FILENAME | SND_ASYNC | SND_NODEFAULT);
        if (ok) {
            return;
        }
    }
    Beep(fallback_beep_freq(region), kFallbackBeepDurationMs);
#else
    (void)idx;
    std::cout << (urgent ? "[audio] KHAN CAP vung: " : "[audio] canh bao vung: ") << region_to_string(region) << "\n";
#endif
}

}  // namespace pathsense
