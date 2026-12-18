import cv2
import torch
import tkinter as tk
from tkinter import filedialog
from PIL import Image
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer

# 1. โหลดโมเดล Image-to-Text (ดึงจาก Cache ในเครื่อง โหลดเร็วขึ้น)
model_name = "nlpconnect/vit-gpt2-image-captioning"
print("กำลังเตรียมโมเดล กรุณารอสักครู่...")
processor = ViTImageProcessor.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = VisionEncoderDecoderModel.from_pretrained(model_name)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()
print("โมเดลพร้อมใช้งาน! กรุณาเลือกรูปภาพจากหน้าต่างที่เด้งขึ้นมา...")

# ตั้งค่าหน้าต่างเลือกไฟล์ของ Windows
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)

while True:
    # 2. เปิดหน้าต่างให้ผู้ใช้เลือกรูปภาพ
    file_path = filedialog.askopenfilename(
        title="เลือกรูปภาพเพื่อให้ AI บรรยายภาพ (กด Cancel เพื่อออก)",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.webp *.bmp")]
    )

    # หากผู้ใช้กด Cancel หรือปิดหน้าต่างเลือกไฟล์ ให้จบโปรแกรม
    if not file_path:
        print("ยกเลิกการเลือกไฟล์ จบการทำงาน")
        break

    print(f"\nกำลังวิเคราะห์รูปภาพ: {file_path}")

    # 3. โหลดรูปภาพและส่งให้โมเดลสร้างคำบรรยาย
    pil_image = Image.open(file_path).convert("RGB")
    pixel_values = processor(images=pil_image, return_tensors="pt").pixel_values.to(device)

    with torch.no_grad():
        output_ids = model.generate(
            pixel_values,
            max_length=25,
            num_beams=4,
            pad_token_id=tokenizer.eos_token_id
        )

    caption_text = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    print(f"คำบรรยายภาพ (Caption): {caption_text}")

    # 4. แสดงผลรูปภาพพร้อมข้อความบรรยายผ่าน OpenCV
    frame = cv2.imread(file_path)

    # ปรับขนาดภาพให้พอดีหน้าจอ (กว้าง 800px) เพื่อให้อ่านข้อความง่าย
    h, w, _ = frame.shape
    new_w = 800
    new_h = int(h * (new_w / w))
    frame = cv2.resize(frame, (new_w, new_h))

    # สร้างแถบพื้นหลังสีดำด้านล่างและเขียนข้อความ (แบ่ง 2 บรรทัดถ้ายาวเกินไป)
    cv2.rectangle(frame, (0, new_h - 70), (new_w, new_h), (0, 0, 0), -1)
    if len(caption_text) > 55:
        line1 = caption_text[:55]
        line2 = caption_text[55:]
        cv2.putText(frame, f"Caption: {line1}", (15, new_h - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.putText(frame, f"         {line2}", (15, new_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    else:
        cv2.putText(frame, f"Caption: {caption_text}", (15, new_h - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("AI Image Captioning - กดปุ่มใดก็ได้เพื่อเลือกรูปถัดไป / กด 'q' เพื่อออก", frame)

    # รอให้ผู้ใช้กดปุ่มบนคีย์บอร์ด
    key = cv2.waitKey(0) & 0xFF
    cv2.destroyAllWindows()

    if key == ord("q"):
        break

print("ปิดโปรแกรมเรียบร้อย")