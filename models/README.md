# Model Weights

Thư mục này chứa các file trọng số (`.pt`, `.onnx`) của mô hình YOLO dùng cho `smart-ppe-ai-service`.

Các file trọng số **không được commit lên Git** (đã khai báo trong `.gitignore`).

## Tải trọng số mô hình

Tải các file trọng số tại Google Drive:

- **Link Google Drive:** [Thư mục Model Weights](https://drive.google.com/drive/folders/1jwdn7KcJJdzea8p1FQskWlGFwURAE-As?usp=sharing)
- Đường dẫn trực tiếp: https://drive.google.com/drive/folders/1jwdn7KcJJdzea8p1FQskWlGFwURAE-As?usp=sharing

### Hướng dẫn cài đặt

1. Truy cập đường dẫn Google Drive ở trên và tải file trọng số cần sử dụng (mặc định: `yolo11s_joint_phase3.pt`).
2. Đặt các file `.pt` (hoặc `.onnx`) trực tiếp vào thư mục `smart-ppe-ai-service/models/`.
3. Cấu hình đường dẫn tương ứng trong file `.env` của `smart-ppe-ai-service`.

## Cấu hình trong `.env`

Mặc định service sử dụng `models/yolo11s_joint_phase3.pt` (theo `.env.example` và `app/config.py`):

```env
YOLO_MODEL_PATH=models/yolo11s_joint_phase3.pt
MODEL_IMGSZ=640
DEVICE=
```

- `YOLO_MODEL_PATH`: đường dẫn đến file trọng số trong thư mục `models/`.
- `MODEL_IMGSZ`: kích thước ảnh đầu vào (mặc định `640`).
- `DEVICE`: để trống để hệ thống tự động chọn thiết bị suy luận phù hợp.

## Nguồn dữ liệu & Video tham khảo

- **Kaggle Dataset (PPE):** https://www.kaggle.com/datasets/ndomalau/personal-protective-equipment-ppe-dataset/data
- **YouTube Playlist 1:** https://youtube.com/playlist?list=PLDOLPspWIA90&si=R6Lsz5FuIC3sM6Yd
- **YouTube Playlist 2:** https://youtube.com/playlist?list=PLDSluuAXSlMs&si=M3EizL2q7H8Lu5Uq
