# Path Sense

## Bản ghép v1 và v2

Bản này giữ các model, âm thanh và chức năng nhận diện của v1, đồng thời bổ sung các thay đổi từ v2.

- Ưu tiên một số nhóm vật thể và cảnh báo khẩn bằng hai tiếng bíp trước giọng đọc.
- Theo dõi thay đổi kích thước khung bao để ước lượng xu hướng tiến gần.
- Điều chỉnh phân vùng khi khung bao phủ phần lớn vùng giữa.
- Cảnh báo khi hình ảnh quá tối hoặc khi camera gặp lỗi, đồng thời thử mở lại camera khi mất khung hình.
- Bổ sung `tools/export_street_model.py` để thử xuất model với danh sách nhãn đường phố.

Các dấu hiệu gần, chuyển động và nguy hiểm đều dựa trên quy tắc ước lượng từ ảnh. Cần thử nghiệm thực tế trước khi đánh giá độ tin cậy.

## Model đường phố YOLOE-26s

Đã xuất `models/street.onnx` và `models/street.names` với 21 nhãn, gồm người, xe, cầu thang, lề đường, ổ gà và miệng cống hở. Model dùng nhãn văn bản cố định khi xuất. Đã kiểm tra nạp và chạy suy luận bằng ONNX Runtime trên CPU. Chưa đánh giá độ chính xác với ổ gà hoặc cống trên đường thực tế.

Sau khi biên dịch ứng dụng C++, chạy thử bằng PowerShell

```powershell
.\pathsense.exe --model "models\street.onnx" --labels "models\street.names" --conf 0.2
```

Ngưỡng 0.2 chỉ là điểm bắt đầu để thử nghiệm. Model mặc định vẫn là model cũ. Hãy so sánh hai model trên video thực tế trước khi sử dụng. Luôn dùng gậy và không dựa duy nhất vào cảnh báo của ứng dụng để di chuyển.

## Âm thanh tiếng Việt

Thư mục `sounds/` có 23 câu giọng tổng hợp tiếng Việt theo danh sách hai đợt và trạng thái hệ thống. Các file mới là WAV PCM 16-bit mono, 22.050 Hz. Ba file `trai.wav`, `giua.wav`, `phai.wav` là bản stereo dành cho cơ chế phát hướng hiện tại.

Mã C++ hiện phát hướng và tiếng bíp khẩn cấp. Các câu tên vật thể và trạng thái được cung cấp để tích hợp tiếp, chưa được gọi tự động trong ứng dụng.

Có thể tạo lại giọng bằng `tools/generate-voice.ps1` trên Windows với FFmpeg và kết nối mạng. Script gửi các câu đến dịch vụ đọc văn bản của Google.

Path Sense là nguyên mẫu C++ hỗ trợ nhận biết vật thể trong môi trường xung quanh. Hệ thống xử lý hình ảnh từ webcam hoặc video, xác định vị trí tương đối của vật thể và phát cảnh báo bằng giọng nói tiếng Việt theo ba vùng trái, giữa và phải.

**Lưu ý an toàn:** Đây là nguyên mẫu phục vụ nghiên cứu và thử nghiệm trong môi trường có kiểm soát. Hệ thống có thể bỏ sót hoặc nhận diện sai vật thể. Mức độ gần được ước lượng từ kích thước khung bao trong ảnh, chưa phải khoảng cách đo bằng mét. Không dùng hệ thống làm căn cứ duy nhất để di chuyển hoặc tránh va chạm.

## Chức năng

- Nhận hình ảnh từ webcam hoặc tệp video.
- Nhận diện vật thể bằng mô hình YOLO tương thích định dạng đầu ra ONNX của bộ xử lý.
- Hiển thị khung bao, nhãn, độ tin cậy và vùng của vật thể.
- Phân tích vị trí, chiều cao tương đối của khung bao và độ tin cậy để xếp mức ưu tiên.
- Theo dõi vật thể qua nhiều khung hình để giảm cảnh báo chập chờn.
- Phát một trong ba tệp giọng nói tiếng Việt theo vùng của vật thể được ưu tiên, có thời gian chờ giữa các cảnh báo.
- Cho phép chọn model, file nhãn, thư mục âm thanh và các ngưỡng xử lý qua tham số dòng lệnh.

## Công nghệ

- C++17
- OpenCV cho việc đọc và xử lý hình ảnh, hiển thị kết quả
- ONNX Runtime để chạy mô hình nhận diện
- YOLOv8 Open Images V7 và các model YOLO tương thích khác
- Windows Multimedia API (PlaySoundW) để phát âm thanh trên Windows

## Cấu trúc thư mục

```text
Path_Sense/
  models/
    yolov8s-oiv7.onnx
    yolov8s-oiv7.names
    yolo26s.onnx
    yolo26n.onnx
    yolo11n.onnx
  sounds/
    trai.wav
    giua.wav
    phai.wav
  src/
    main.cpp
    detector.cpp
    detector.hpp
    spatial_logic.cpp
    spatial_logic.hpp
    audio_alert.cpp
    audio_alert.hpp
  yolov8s-oiv7.pt
```

File `.names` chứa tên lớp theo thứ tự của model. File `.pt` là trọng số để phục vụ việc nghiên cứu hoặc xuất model, ứng dụng sử dụng file `.onnx` khi chạy.

## Cài đặt và biên dịch trên Windows

1. Chuẩn bị trình biên dịch hỗ trợ C++17, chẳng hạn Visual Studio với bộ công cụ phát triển C++.
2. Chuẩn bị thư viện phát triển OpenCV và ONNX Runtime. Chọn cùng kiến trúc với trình biên dịch và ứng dụng.
3. Tạo dự án C++ dạng console, thêm các tệp `.cpp` và `.hpp` trong `src`.
4. Cấu hình đường dẫn include tới thư mục chứa header OpenCV và ONNX Runtime.
5. Cấu hình đường dẫn thư viện và liên kết các thư viện OpenCV cần dùng cho core, imgproc, highgui và videoio, thư viện import ONNX Runtime cùng `winmm.lib`.
6. Biên dịch ứng dụng. Đặt các DLL phụ thuộc tương thích cạnh file thực thi hoặc trong đường dẫn mà Windows có thể tìm thấy.
7. Đặt thư mục `models` và `sounds` cạnh file thực thi, hoặc chạy từ thư mục gốc dự án nếu file thực thi nằm ở đó.

Repo có script build bằng MSYS2 MinGW64. Sau khi cài OpenCV cho MinGW64 và tải ONNX Runtime SDK Windows x64 phiên bản tương thích, chạy từ thư mục dự án

```powershell
.\tools\build-windows.ps1 -OnnxSdk "C:\path\to\onnxruntime-win-x64-1.32.0"
```

Script tạo `pathsense.exe` ở thư mục gốc. Khi chạy, Windows cần các DLL của OpenCV và MinGW64 cùng kiến trúc. Có thể thêm thư mục `bin` của MinGW64 vào PATH hoặc đặt các DLL cần thiết cạnh file thực thi. Dùng DLL ONNX Runtime khớp với SDK khi build.

## Cách chạy

Các ví dụ PowerShell dưới đây giả sử file `pathsense.exe` đã được biên dịch và nằm trong thư mục hiện tại.

Mở webcam mặc định

```powershell
.\pathsense.exe
```

Chọn webcam hoặc đọc từ video

```powershell
.\pathsense.exe --camera 1
.\pathsense.exe "D:\Videos\demo.mp4"
```

Chọn model và file nhãn

```powershell
.\pathsense.exe --model "models\yolov8s-oiv7.onnx" --labels "models\yolov8s-oiv7.names"
```

Điều chỉnh ngưỡng và thời gian cảnh báo

```powershell
.\pathsense.exe --conf 0.25 --iou 0.45 --threads 8 --cooldown 3000
```

Xem các tham số

```powershell
.\pathsense.exe --help
```

Nhấn `q` trong cửa sổ hiển thị để thoát.

### Tham số

| Tham số | Ý nghĩa |
| --- | --- |
| `--model <đường_dẫn>` | Chọn model ONNX. |
| `--labels <đường_dẫn>` | Chọn file nhãn. Nếu bỏ qua, chương trình tìm file `.names` cùng tên cạnh model. |
| `--sounds <thư_mục>` | Chọn thư mục chứa ba file WAV. |
| `--camera <chỉ_số>` | Chọn webcam, mặc định là 0. |
| `--threads <số>` | Số luồng xử lý intra-op của ONNX Runtime. |
| `--conf <ngưỡng>` | Ngưỡng độ tin cậy trong khoảng 0 đến 1. |
| `--iou <ngưỡng>` | Ngưỡng IoU cho NMS trong khoảng 0 đến 1. |
| `--cooldown <ms>` | Khoảng chờ giữa các lần cảnh báo, tính bằng mili giây. |
| `--all-classes` | Hiển thị tất cả lớp COCO khi dùng chế độ COCO. |

Khi không chỉ định model, chương trình tìm lần lượt `yolov8s-oiv7.onnx`, `yolo26s.onnx`, `yolo26n.onnx` và `yolo11n.onnx` trong thư mục `models`.

## Luồng xử lý

1. OpenCV đọc khung hình từ camera hoặc video.
2. Bộ phát hiện tiền xử lý ảnh và chạy model qua ONNX Runtime.
3. Kết quả được lọc theo độ tin cậy và xử lý các khung bao trùng lặp bằng NMS.
4. Bộ phân tích xác định vùng, ước lượng mức độ gần tương đối và tính điểm ưu tiên.
5. Khi có vật thể ổn định được chọn, hệ thống phát tệp âm thanh tương ứng với vùng và hiển thị kết quả.

## Xử lý lỗi thường gặp

- **Không tìm thấy model:** Kiểm tra thư mục `models` hoặc truyền đường dẫn tuyệt đối bằng `--model`.
- **Không tìm thấy âm thanh:** Kiểm tra `sounds/trai.wav`, `sounds/giua.wav`, `sounds/phai.wav` hoặc dùng `--sounds`. Trên Windows, chương trình dùng tiếng beep dự phòng nếu không phát được WAV.
- **Không mở được webcam:** Kiểm tra quyền truy cập camera của Windows, thử đóng ứng dụng đang dùng camera hoặc đổi `--camera`.
- **Thiếu DLL khi khởi động:** Kiểm tra DLL của OpenCV và ONNX Runtime có cùng kiến trúc với ứng dụng.
- **Tên lớp không đúng:** Kiểm tra file `.names` có đúng thứ tự và số lượng lớp của model.

## Hướng phát triển

- Nghiên cứu tích hợp cảm biến chiều sâu để bổ sung phép đo khoảng cách.
- Tối ưu độ trễ và thử nghiệm trên thiết bị nhỏ gọn.
- Cải thiện cách phát cảnh báo và đánh giá khả năng sử dụng trong môi trường có kiểm soát.
