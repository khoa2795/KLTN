# BAO CAO TIEN DO REPRODUCE MULTIRESUNET

## 1. Thong tin chung

- Ten de tai: Reproduce mo hinh MultiResUNet cho bai toan phan doan polyp tren tap du lieu CVC-ClinicDB
- Huong nghien cuu: Thi nghiem reproduce bai bao `1902.04049v1` trong moi truong PyTorch
- Pham vi bao cao: Tien do thuc hien den thoi diem hien tai
- Tep tham chieu bai bao: `1902.04049v1.docx`

Thong tin sinh vien, lop, giang vien huong dan co the bo sung truc tiep trong file Word sau khi tao:

- Sinh vien: ................................
- MSSV: ................................
- Lop: ................................
- Giang vien huong dan: ................................
- Ngay bao cao: 20/06/2026

## 2. Muc tieu giai doan reproduce

Muc tieu cua giai doan hien tai la xay dung mot pipeline reproduce tuong doi bam sat bai bao MultiResUNet cho bai toan phan doan polyp, bao gom cac thanh phan chinh:

- xu ly du lieu va nap du lieu tu bo `CVC-ClinicDB`
- cai dat hai mo hinh `U-Net` va `MultiResUNet`
- huan luyen theo giao thuc `5-fold cross validation`
- ghi log, checkpoint, metric va output de co the doi chieu voi bai bao
- bo tri notebook de quan sat qua trinh train, metric va ket qua trung gian

## 3. Noi dung da thuc hien

### 3.1. Du lieu va tien xu ly

Da su dung bo du lieu local:

- `/home/khoa/KLTN/Dataset/PNG/Original`
- `/home/khoa/KLTN/Dataset/PNG/Ground Truth`

Pipeline tien xu ly da duoc thong nhat:

- resize toan bo anh ve kich thuoc `(width, height) = (256, 192)`
- tensor dau vao co dang `[C, 192, 256]`
- anh RGB duoc chuan hoa bang phep chia `/255.0`
- mask duoc chuyen sang xam, resize bang `nearest interpolation`, sau do nhi phan hoa theo dieu kien `mask > 0`

### 3.2. Cai dat mo hinh

Da cai dat hai baseline chinh:

- `U-Net`
- `MultiResUNet`

Trong do:

- `MultiResUNet` duoc canh chinh lai theo reference repo `references/original_multiresunet/` o cac thanh phan `Multiresblock`, `Respath` va decoder wiring
- `U-Net` duoc giu lam baseline de so sanh

Thong so mo hinh da kiem tra:

- U-Net: `7,760,097` trainable parameters
- MultiResUNet: `7,244,774` trainable parameters

### 3.3. Giao thuc huan luyen

Pipeline train hien tai da chuyen sang huong bam sat bai bao hon:

- su dung `5-fold cross validation`
- moi fold huan luyen `150 epochs`
- optimizer: `Adam`
- ham mat mat: `BCEWithLogitsLoss`
- metric chinh: `IoU/Jaccard`

Luu y ky thuat:

- `BCEWithLogitsLoss` la cach cai dat on dinh so cua bai toan `sigmoid + BCE`
- trong luc train, model tra ve logits thuan
- `sigmoid` chi duoc ap dung tuong minh khi tinh metric, evaluate, predict va hien thi

### 3.4. Workflow va cong cu ho tro

Da xay dung workflow `notebook-first` thong qua file:

- `multiresunet_workflow.ipynb`

Notebook nay giup:

- quan sat mau du lieu
- theo doi train theo tung fold
- xem checkpoint, log va metric
- thuc hien evaluate/predict tu cac ham trong `src/`

Ngoai ra, repo da co them cac shared utilities de dam bao train, evaluate, predict va app dung chung logic tien xu ly.

## 4. Muc do bam sat bai bao va reference

### 4.1. Nhung diem da bam sat

Den thoi diem hien tai, he thong da bam sat bai bao/reference o cac diem chinh sau:

- bai toan muc tieu la phan doan polyp nhi phan
- du lieu thuoc dung domain `CVC-ClinicDB`
- resize anh ve `256 x 192`
- huan luyen theo `5-fold cross validation`
- so epoch mac dinh la `150`
- su dung `Adam`
- su dung objective thuoc ho `binary cross-entropy`
- metric chinh la `IoU/Jaccard`
- kien truc `MultiResUNet` duoc canh chinh theo reference code

### 4.2. Nhung dieu chinh ky thuat chap nhan

Mot so diem duoc giu lai de phuc vu trien khai thuc te, nhung khong lam thay doi ban chat thi nghiem:

- workflow `notebook-first`
- shared preprocessing/utilities
- dung `BCEWithLogitsLoss` thay cho viec tach rieng `sigmoid + BCE`, nhung ve logic huan luyen la tuong duong

## 5. Ket qua hien tai

### 5.1. Tong hop ket qua 5-fold

Ket qua tong hop tu cac file:

- `outputs/logs/unet_cv_metrics.csv`
- `outputs/logs/multiresunet_cv_metrics.csv`

| Mo hinh | So fold | Mean IoU | Mean Dice | Mean Pixel Accuracy | Mean Inference Time (s/anh) | So tham so |
|---|---:|---:|---:|---:|---:|---:|
| U-Net | 5 | 0.7268 | 0.8120 | 0.9746 | 0.0035 | 7,760,097 |
| MultiResUNet | 5 | 0.7991 | 0.8630 | 0.9835 | 0.0098 | 7,244,774 |

### 5.2. Nhan xet nhanh

- `MultiResUNet` cho ket qua tot hon `U-Net` tren ca `IoU`, `Dice` va `Pixel Accuracy`
- `MultiResUNet` co so tham so it hon `U-Net` trong cai dat hien tai, nhung thoi gian suy luan moi anh cao hon
- ket qua 5-fold cho thay mo hinh `MultiResUNet` phat huy uu the ro rang tren bo du lieu dang dung

### 5.3. Ket qua theo tung fold

Ket qua chi tiet tung fold cho `U-Net`:

| Fold | IoU | Dice | Pixel Accuracy |
|---|---:|---:|---:|
| 1 | 0.7720 | 0.8522 | 0.9763 |
| 2 | 0.7465 | 0.8289 | 0.9777 |
| 3 | 0.7392 | 0.8222 | 0.9777 |
| 4 | 0.6816 | 0.7724 | 0.9687 |
| 5 | 0.6939 | 0.7838 | 0.9725 |

Ket qua chi tiet tung fold cho `MultiResUNet`:

| Fold | IoU | Dice | Pixel Accuracy |
|---|---:|---:|---:|
| 1 | 0.8290 | 0.8949 | 0.9828 |
| 2 | 0.8159 | 0.8759 | 0.9850 |
| 3 | 0.7778 | 0.8390 | 0.9846 |
| 4 | 0.8038 | 0.8711 | 0.9823 |
| 5 | 0.7684 | 0.8336 | 0.9828 |

## 6. Danh gia tien do hien tai

Den hien tai, cac muc tieu reproduce cot loi da hoan thanh o muc kha day du:

- da xay dung xong pipeline train cho `U-Net` va `MultiResUNet`
- da chay xong `5-fold cross validation`
- da sinh ra checkpoint, log va metric cho ca hai mo hinh
- da co notebook va app de kiem tra ket qua

Co the xem giai doan hien tai la:

- da hoan thanh phan reproduce ky thuat co ban
- da co ket qua so sanh ban dau giua `U-Net` va `MultiResUNet`
- chuan bi tot cho giai doan viet bao cao, phan tich sau hon va doi chieu voi bai bao

## 7. Kho khan va gioi han

Mot so gioi han hoac diem can luu y:

- cai dat hien tai la mot ban reproduce bang PyTorch, khong phai ma nguon goc cua tac gia
- mot so chi tiet trien khai thuc te da duoc to chuc lai de de su dung hon trong repo
- ket qua hien tai can duoc doi chieu them voi noi dung bai bao goc de xac dinh muc do sat khop cuoi cung

## 8. Ke hoach tiep theo

Trong giai doan tiep theo, cac cong viec nen thuc hien gom:

- doi chieu chi tiet hon ket qua hien tai voi bai bao `1902.04049v1`
- tong hop hinh anh minh hoa tot nhat tu output du doan
- viet phan bao cao chinh thuc cho de tai KLTN
- neu can, thu nghiem them cac cai dat gan paper hon o cac diem con khac biet

## 9. Ket luan

Tinh den thoi diem hien tai, de tai da reproduce thanh cong pipeline huan luyen `U-Net` va `MultiResUNet` tren bo du lieu `CVC-ClinicDB` theo huong bam sat bai bao. Ket qua thu duoc cho thay `MultiResUNet` vuot troi hon `U-Net` tren bo metric chinh, dac biet la `IoU` va `Dice`. Day la co so tot de tiep tuc hoan thien bao cao va phan danh gia khoa hoc cho de tai.
