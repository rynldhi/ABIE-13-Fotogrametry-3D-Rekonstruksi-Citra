import cv2
import os
from pathlib import Path
from tqdm import tqdm

# ═════════════════════════════════════════════════════════════════════════
# KONFIGURASI
# ═════════════════════════════════════════════════════════════════════════
VIDEO_PATH = "/Users/rahardian.aldhi0924icloud.com/Desktop/tes.mp4"              
OUTPUT_DIR = "/Users/rahardian.aldhi0924icloud.com/Desktop/enhancement"   
FRAME_INTERVAL = 15                          

def enhance_frame(frame):
    # 1. CLAHE pada kanal Y (pencahayaan) agar warna tidak hancur/noise
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    y_enhanced = clahe.apply(y)
    merged = cv2.merge([y_enhanced, cr, cb])
    enhanced_color = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)
    
    # 2. Sharpening (Unsharp Masking) mempertegas batas objek
    gaussian = cv2.GaussianBlur(enhanced_color, (5, 5), 0)
    sharpened = cv2.addWeighted(enhanced_color, 1.5, gaussian, -0.5, 0)
    return sharpened

def main():
    video_path = Path(VIDEO_PATH)
    if not video_path.exists():
        print(f"[ERROR] Video tidak ditemukan!"); return
        
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"[INFO] Menjalankan Metode: CLAHE + Sharpening")
    frame_idx = 0
    saved_count = 0
    pbar = tqdm(total=total_frames, desc="Enhancing Frames")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        if frame_idx % FRAME_INTERVAL == 0:
            enhanced_img = enhance_frame(frame)
            out_path = out_dir / f"img_enhanced_{saved_count:04d}.jpg"
            cv2.imwrite(str(out_path), enhanced_img, [cv2.IMWRITE_JPEG_QUALITY, 100])
            saved_count += 1
            
        frame_idx += 1
        pbar.update(1)
        
    cap.release()
    pbar.close()
    print(f"[SELESAI] Selesai. Hasil disimpan di: {out_dir.resolve()}")

if __name__ == "__main__":
    main()
