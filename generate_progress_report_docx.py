from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = PROJECT_ROOT / "BAO_CAO_TIEN_DO_REPRODUCE.docx"


def set_base_style(document: Document) -> None:
    style = document.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)


def add_title(document: Document, text: str) -> None:
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(16)


def add_subtitle(document: Document, text: str) -> None:
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.italic = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)


def add_bullet_list(document: Document, items: list[str]) -> None:
    for item in items:
        document.add_paragraph(item, style="List Bullet")


def format_float(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def format_int(value: int) -> str:
    return f"{value:,}"


def add_metrics_table(document: Document, rows: list[dict[str, str]]) -> None:
    table = document.add_table(rows=1, cols=7)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    headers = [
        "Mo hinh",
        "So fold",
        "Mean IoU",
        "Mean Dice",
        "Mean Pixel Accuracy",
        "Mean Inference Time (s/anh)",
        "So tham so",
    ]
    for idx, header in enumerate(headers):
        table.rows[0].cells[idx].text = header

    for row in rows:
        cells = table.add_row().cells
        cells[0].text = row["model"]
        cells[1].text = row["num_folds"]
        cells[2].text = row["mean_iou"]
        cells[3].text = row["mean_dice"]
        cells[4].text = row["mean_pixel_accuracy"]
        cells[5].text = row["mean_inference_time_sec"]
        cells[6].text = row["num_trainable_params"]


def add_fold_table(document: Document, title: str, df: pd.DataFrame) -> None:
    document.add_paragraph(title)
    table = document.add_table(rows=1, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    headers = ["Fold", "IoU", "Dice", "Pixel Accuracy"]
    for idx, header in enumerate(headers):
        table.rows[0].cells[idx].text = header
    for _, row in df.iterrows():
        cells = table.add_row().cells
        cells[0].text = str(int(row["fold"]))
        cells[1].text = format_float(float(row["mean_iou"]))
        cells[2].text = format_float(float(row["mean_dice"]))
        cells[3].text = format_float(float(row["mean_pixel_accuracy"]))


def main() -> None:
    unet_metrics = pd.read_csv(PROJECT_ROOT / "outputs/logs/unet_cv_metrics.csv").iloc[0]
    multires_metrics = pd.read_csv(PROJECT_ROOT / "outputs/logs/multiresunet_cv_metrics.csv").iloc[0]
    unet_folds = pd.read_csv(PROJECT_ROOT / "outputs/logs/unet_cv_fold_metrics.csv")
    multires_folds = pd.read_csv(PROJECT_ROOT / "outputs/logs/multiresunet_cv_fold_metrics.csv")

    document = Document()
    set_base_style(document)

    add_title(document, "BAO CAO TIEN DO THUC HIEN DE TAI")
    add_subtitle(document, "Reproduce MultiResUNet cho bai toan phan doan polyp tren CVC-ClinicDB")
    document.add_paragraph()

    info = [
        "Sinh vien: ................................",
        "MSSV: ................................",
        "Lop: ................................",
        "Giang vien huong dan: ................................",
        f"Ngay bao cao: {date.today().strftime('%d/%m/%Y')}",
    ]
    add_bullet_list(document, info)

    document.add_heading("1. Thong tin chung", level=1)
    document.add_paragraph(
        "De tai hien tai tap trung reproduce bai bao 1902.04049v1 bang PyTorch "
        "cho bai toan phan doan polyp nhi phan tren bo du lieu CVC-ClinicDB."
    )
    add_bullet_list(
        document,
        [
            "Dataset local dang dung: /home/khoa/KLTN/Dataset/PNG/Original va /home/khoa/KLTN/Dataset/PNG/Ground Truth",
            "Tep tham chieu bai bao local: 1902.04049v1.docx",
            "Pham vi bao cao: tien do reproduce ky thuat den thoi diem hien tai",
        ],
    )

    document.add_heading("2. Muc tieu giai doan", level=1)
    add_bullet_list(
        document,
        [
            "Xay dung pipeline train/evaluate/predict cho U-Net va MultiResUNet.",
            "Bam sat bai bao o cac diem cot loi: kich thuoc anh 256x192, 5-fold cross validation, 150 epochs, IoU la metric chinh.",
            "Tao duoc checkpoint, log huan luyen va metric de phuc vu bao cao va doi chieu.",
        ],
    )

    document.add_heading("3. Noi dung da thuc hien", level=1)
    document.add_paragraph("3.1. Du lieu va tien xu ly")
    add_bullet_list(
        document,
        [
            "Da nap truc tiep du lieu PNG cua CVC-ClinicDB trong repo local.",
            "Anh RGB duoc resize ve (256, 192) va chuan hoa bang /255.0.",
            "Mask duoc chuyen grayscale, resize nearest va nhi phan hoa theo mask > 0.",
            "Toan bo tensor duoc dua ve dang [C, 192, 256].",
        ],
    )
    document.add_paragraph("3.2. Cai dat mo hinh")
    add_bullet_list(
        document,
        [
            "Da cai dat U-Net lam baseline.",
            "Da cai dat MultiResUNet va canh chinh theo reference repo references/original_multiresunet/.",
            f"So tham so trainable cua U-Net: {format_int(int(unet_metrics['num_trainable_params']))}.",
            f"So tham so trainable cua MultiResUNet: {format_int(int(multires_metrics['num_trainable_params']))}.",
        ],
    )
    document.add_paragraph("3.3. Giao thuc huan luyen")
    add_bullet_list(
        document,
        [
            "Da chuyen sang 5-fold cross validation.",
            "Moi fold huan luyen 150 epochs.",
            "Optimizer su dung Adam.",
            "Ham mat mat su dung BCEWithLogitsLoss, tuong duong sigmoid + BCE ve logic train nhung on dinh so hon.",
            "Sigmoid chi ap dung khi tinh metric, evaluate, predict va visualization.",
        ],
    )
    document.add_paragraph("3.4. Workflow ho tro")
    add_bullet_list(
        document,
        [
            "Da co notebook multiresunet_workflow.ipynb de theo doi train va metric.",
            "Da co shared utilities de dung chung preprocessing, model factory va cac helper khac.",
        ],
    )

    document.add_heading("4. Muc do bam sat bai bao", level=1)
    add_bullet_list(
        document,
        [
            "Giu dung domain du lieu polyp segmentation tren CVC-ClinicDB.",
            "Giu resize 256x192.",
            "Giu giao thuc 5-fold cross validation va 150 epochs.",
            "Giu objective binary segmentation va IoU/Jaccard lam metric quan trong.",
            "Kien truc MultiResUNet duoc doi chieu voi reference implementation trong references/.",
            "Khac biet chap nhan: notebook-first workflow va shared utilities de de van hanh, nhung khong thay doi ban chat thi nghiem.",
        ],
    )

    document.add_heading("5. Ket qua hien tai", level=1)
    document.add_paragraph("5.1. Tong hop ket qua 5-fold")
    add_metrics_table(
        document,
        [
            {
                "model": "U-Net",
                "num_folds": str(int(unet_metrics["num_folds"])),
                "mean_iou": format_float(float(unet_metrics["mean_iou"])),
                "mean_dice": format_float(float(unet_metrics["mean_dice"])),
                "mean_pixel_accuracy": format_float(float(unet_metrics["mean_pixel_accuracy"])),
                "mean_inference_time_sec": format_float(float(unet_metrics["mean_inference_time_sec"])),
                "num_trainable_params": format_int(int(unet_metrics["num_trainable_params"])),
            },
            {
                "model": "MultiResUNet",
                "num_folds": str(int(multires_metrics["num_folds"])),
                "mean_iou": format_float(float(multires_metrics["mean_iou"])),
                "mean_dice": format_float(float(multires_metrics["mean_dice"])),
                "mean_pixel_accuracy": format_float(float(multires_metrics["mean_pixel_accuracy"])),
                "mean_inference_time_sec": format_float(float(multires_metrics["mean_inference_time_sec"])),
                "num_trainable_params": format_int(int(multires_metrics["num_trainable_params"])),
            },
        ],
    )

    document.add_paragraph()
    document.add_paragraph("5.2. Nhan xet nhanh")
    add_bullet_list(
        document,
        [
            "MultiResUNet dat ket qua tot hon U-Net tren ca IoU, Dice va Pixel Accuracy.",
            "MultiResUNet co it tham so hon trong cai dat hien tai, nhung thoi gian suy luan moi anh cao hon U-Net.",
            "Ket qua 5-fold cho thay uu the on dinh cua MultiResUNet tren bo du lieu dang dung.",
        ],
    )

    document.add_paragraph("5.3. Chi tiet theo tung fold")
    add_fold_table(document, "Bang ket qua U-Net", unet_folds)
    document.add_paragraph()
    add_fold_table(document, "Bang ket qua MultiResUNet", multires_folds)

    document.add_heading("6. Danh gia tien do", level=1)
    add_bullet_list(
        document,
        [
            "Da hoan thanh pipeline reproduce cot loi cho U-Net va MultiResUNet.",
            "Da chay xong 5-fold cross validation va sinh ra checkpoint, log, metric.",
            "Da co co so so sanh ban dau giua baseline U-Net va MultiResUNet.",
            "Da san sang cho giai doan tong hop bao cao va doi chieu chi tiet hon voi bai bao.",
        ],
    )

    document.add_heading("7. Kho khan va gioi han", level=1)
    add_bullet_list(
        document,
        [
            "Day la ban reproduce bang PyTorch, khong phai ma goc cua tac gia.",
            "Can tiep tuc doi chieu chi tiet hon cac chi so cuoi cung voi bai bao de danh gia muc do sat khop.",
            "Mot so thanh phan to chuc code duoc toi uu cho kha nang su dung va bao tri trong repo.",
        ],
    )

    document.add_heading("8. Ke hoach tiep theo", level=1)
    add_bullet_list(
        document,
        [
            "Tong hop va phan tich sau hon ket qua reproduce so voi bai bao 1902.04049v1.",
            "Chon cac hinh minh hoa tieu bieu tu outputs/predictions/ de dua vao bao cao.",
            "Hoan thien bao cao KLTN va phan bao cao voi giang vien huong dan.",
        ],
    )

    document.add_heading("9. Ket luan", level=1)
    document.add_paragraph(
        "Tinh den hien tai, qua trinh reproduce MultiResUNet tren CVC-ClinicDB da dat duoc "
        "ket qua ky thuat ro rang. MultiResUNet vuot troi hon U-Net tren bo metric chinh, "
        "tao nen co so tot cho giai doan viet bao cao va phan tich khoa hoc tiep theo."
    )

    for section in document.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(0.8)

    document.save(OUTPUT_PATH)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
