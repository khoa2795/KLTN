# Báo Cáo Triển Khai MultiResUNet Trên CVC-ClinicDB

## 1. Mục tiêu

Mục tiêu của dự án này là xây dựng một bản reproduction bằng PyTorch cho bài toán phân đoạn polyp nhị phân trên tập dữ liệu CVC-ClinicDB, dựa trên bài báo `1902.04049v1` và đối chiếu với mã tham chiếu tại `references/original_multiresunet/pytorch/MultiResUNet.py`.

Phạm vi hiện tại của repo không phải là tái hiện đầy đủ toàn bộ protocol trong bài báo, mà là:
- reimplement lại kiến trúc và pipeline train theo hướng bám sát paper/reference
- dùng dataset PNG hiện có trong môi trường local
- tạo một workflow dễ kiểm tra bằng notebook, CLI và Streamlit

## 2. Những phần đã implement tương đồng với paper và reference

### 2.1. Kiến trúc MultiResUNet

Phần cốt lõi của MultiResUNet đã được reimplement lại trong:
- `src/models/blocks.py`
- `src/models/multiresunet.py`

Các điểm đang bám sát paper/reference:
- dùng `alpha = 1.67`
- với mỗi stage, tính `W = alpha * U`
- chia số kênh theo ba nhánh:
  - `f1 = floor(W * 0.167)`
  - `f2 = floor(W * 0.333)`
  - `f3 = floor(W * 0.5)`
- shortcut dùng `Conv 1x1 + BatchNorm`
- nhánh chính dùng chuỗi tích chập `3x3 -> 3x3 -> 3x3`
- ghép ba nhánh bằng phép nối kênh
- thực hiện residual add
- sau residual add có `BatchNorm + ReLU`

Số kênh đầu ra của MultiResBlock hiện được giữ đúng:
- `U=32 -> 51`
- `U=64 -> 105`
- `U=128 -> 212`
- `U=256 -> 426`
- `U=512 -> 853`

### 2.2. ResPath

ResPath đã được cài đặt lại theo đúng tinh thần của reference:
- mỗi bước có một nhánh shortcut `1x1`
- mỗi bước có một nhánh chính `3x3`
- block đầu dùng số kênh đầu vào gốc
- các block sau dùng `out_channels`
- độ dài các ResPath là `4, 3, 2, 1`

### 2.3. Encoder và decoder

Luồng encoder-decoder hiện tại bám sát reference:
- 5 mức encoder
- 4 ResPath nối các skip connection
- decoder dùng `ConvTranspose2d`
- sau mỗi lần upsample sẽ concat với feature tương ứng từ encoder
- sau concat dùng MultiResBlock

Repo hiện có thêm các assertion để kiểm tra rõ luồng số kênh trong decoder:
- `853 -> 256 -> concat 256 -> 426`
- `426 -> 128 -> concat 128 -> 212`
- `212 -> 64 -> concat 64 -> 105`
- `105 -> 32 -> concat 32 -> 51`

### 2.4. Tiền xử lý dữ liệu

Phần preprocessing hiện được chuẩn hóa trong `src/utils.py` và được dùng chung cho train, evaluate, predict và app.

Các điểm bám sát setup reproduction:
- resize ảnh về `(width, height) = (256, 192)`
- ảnh đầu vào được chuyển sang RGB
- chuẩn hóa ảnh bằng chia `255`
- mask được chuyển sang grayscale
- resize mask bằng nearest-neighbor
- nhị phân hóa mask bằng điều kiện `mask > 0`

Tensor đầu ra thống nhất:
- ảnh: `[3, 192, 256]`
- mask: `[1, 192, 256]`

### 2.5. Epoch train

Repo giữ mặc định:
- `150 epochs`

Điểm này phù hợp với horizon train được mô tả trong paper.

## 3. Những điểm đã điều chỉnh hoặc fine-tune cho phù hợp với repo hiện tại

### 3.1. Đầu ra phân đoạn nhị phân

Trong reference, lớp cuối được viết theo kiểu tổng quát hơn. Trong repo này, đầu ra đã được điều chỉnh thành:
- `1` channel logits

Lý do:
- bài toán hiện tại là phân đoạn nhị phân `background / polyp`
- toàn bộ pipeline downstream đang thiết kế xoay quanh một mask nhị phân

### 3.2. Dùng `BCEWithLogitsLoss`

Thay vì tách riêng `sigmoid + BCE`, repo dùng:
- `torch.nn.BCEWithLogitsLoss`

Lý do:
- ổn định số tốt hơn
- về logic train là tương đương với `sigmoid + BCE`

Sigmoid chỉ được áp dụng tường minh ở các bước:
- tính metric validation
- evaluate
- predict
- hiển thị trong Streamlit

### 3.3. 5-fold cross validation được giữ theo paper

Paper gốc dùng:
- `5-fold cross validation`

Repo hiện tại đã chuyển sang:
- persisted `5-fold cross validation`
- lưu phân hoạch tại `outputs/logs/folds.csv`
- train trên `4` fold và validation trên fold còn lại trong từng lần chạy

### 3.4. Baseline U-Net đơn giản hơn

Baseline U-Net trong `src/models/unet.py` hiện dùng:
- `Conv2d + ReLU`
- không dùng BatchNorm

Mục đích:
- giữ baseline gần với U-Net gốc hơn
- giúp việc so sánh với MultiResUNet rõ hơn

### 3.5. Workflow notebook-first

Repo có notebook:
- `multiresunet_workflow.ipynb`

Mục đích:
- dễ quan sát ảnh mẫu
- dễ theo dõi metric, checkpoint, output
- dễ thao tác hơn so với chỉ dùng CLI

Đây là phần mở rộng về mặt trải nghiệm sử dụng, không phải một phần của paper.

### 3.6. Shared utilities

Repo đã gom các phần lặp lại vào code dùng chung:
- preprocessing helpers
- split management
- model factory
- overlay generation
- device fallback

Mục đích:
- tránh sai khác giữa train, evaluate, predict, app và notebook
- dễ bảo trì hơn

Đây là cải tiến kỹ thuật phục vụ việc triển khai, không phải là chi tiết mô tả trong bài báo.

## 4. Những khác biệt còn tồn tại so với protocol gốc của paper

### 4.1. Dataset local được ưu tiên theo định dạng PNG

Repo hiện ưu tiên dataset local:
- `/home/khoa/KLTN/Dataset/PNG/Original`
- `/home/khoa/KLTN/Dataset/PNG/Ground Truth`

Đây là quyết định theo môi trường thực tế đang dùng, không phải ràng buộc từ paper.

### 4.2. Có thêm các tiện ích không thuộc protocol paper

Ví dụ:
- notebook
- Streamlit app
- persisted fold assignment
- parameter counting
- CUDA fallback

Các phần này giúp triển khai thuận tiện hơn, nhưng không phải thành phần của protocol nghiên cứu gốc.

## 5. Đánh giá mức độ reproduction hiện tại

Ở thời điểm hiện tại, có thể mô tả repo này là:
- một bản reimplementation PyTorch độc lập
- bám khá sát kiến trúc MultiResUNet trong paper/reference
- có pipeline train, evaluate, predict và app tương đối hoàn chỉnh
- ưu tiên khả năng kiểm tra, tái lập và thao tác trong môi trường local

Tuy nhiên, chưa nên mô tả repo này là:
- một bản reproduction đầy đủ toàn bộ protocol nghiên cứu của paper

Lý do:
- có thêm các quyết định engineering để phục vụ triển khai thực tế
- chưa có bảo đảm về việc tái hiện chính xác toàn bộ metric như bài báo công bố

## 6. Kết luận

Repo hiện tại đã triển khai được phần quan trọng nhất của bài toán:
- kiến trúc MultiResUNet được reimplement theo hướng bám sát reference
- preprocessing được chuẩn hóa
- training pipeline hoạt động trên dataset local với `5-fold CV`
- có thêm các công cụ thực dụng như notebook và app

Tóm lại:
- về mặt kiến trúc và pipeline train cơ bản, repo đang khá gần với paper/reference
- về mặt protocol thực nghiệm, repo đã bám paper sát hơn trước, nhưng vẫn còn các tiện ích triển khai bổ sung

## 7. Tài liệu tham chiếu nội bộ

- `IMPLEMENTATION_ALIGNMENT.md`
- `README.md`
- `src/models/blocks.py`
- `src/models/multiresunet.py`
- `src/models/unet.py`
- `src/train.py`
- `src/utils.py`
- `src/datasets/cvc_dataset.py`
