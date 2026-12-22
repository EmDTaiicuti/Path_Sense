$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$temp = Join-Path $root '.voice-temp'
New-Item -ItemType Directory -Path $temp -Force | Out-Null
$phrases = [ordered]@{
    huong_trai = 'bên trái'
    huong_giua = 'phía trước'
    huong_phai = 'bên phải'
    nguy_hiem = 'Cẩn thận!'
    xe_hoi = 'Xe hơi'
    xe_may = 'Xe máy'
    xe_dap = 'Xe đạp'
    xe_lon = 'Xe lớn'
    cau_thang = 'Cầu thang'
    nguoi = 'Có người'
    vat_can = 'Vật cản'
    khoi_dong = 'Đã bật, hãy tiếp tục dùng gậy'
    mat_camera = 'Mất camera, hãy dừng lại'
    ket_noi_lai = 'Camera đã hoạt động lại'
    che_camera = 'Camera bị che hoặc quá tối'
    loi = 'Ứng dụng bị lỗi, hãy dừng lại'
    cot = 'Cột'
    cay = 'Cây'
    ghe = 'Ghế'
    ban = 'Bàn'
    cua = 'Cửa'
    cho = 'Con chó'
    thung_rac = 'Thùng rác'
}
foreach ($entry in $phrases.GetEnumerator()) {
    $phrase = [Uri]::EscapeDataString($entry.Value)
    $uri = "https://translate.google.com/translate_tts?ie=UTF-8&client=tw-ob&tl=vi&q=$phrase"
    $mp3 = Join-Path $temp ($entry.Key + '.mp3')
    $wav = Join-Path $root ('sounds/' + $entry.Key + '.wav')
    Invoke-WebRequest -UseBasicParsing -Uri $uri -UserAgent 'Mozilla/5.0' -OutFile $mp3
    & ffmpeg -hide_banner -loglevel error -y -i $mp3 -af 'aformat=channel_layouts=mono,silenceremove=start_periods=1:start_duration=0.02:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_duration=0.02:start_threshold=-45dB,areverse' -ar 22050 -c:a pcm_s16le $wav
    if ($LASTEXITCODE -ne 0) { throw "ffmpeg failed for $($entry.Key)" }
    Write-Output $entry.Key
}
