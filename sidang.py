import time
import threading
from datetime import datetime
from pathlib import Path

import cv2
import RPi.GPIO as GPIO
from ultralytics import YOLO
from flask import Flask, Response, jsonify, render_template_string

# ═════════════════════════════════════════════════════════════════════════
# 1. KONFIGURASI — ubah di sini
# ═════════════════════════════════════════════════════════════════════════

# ── Kamera ───────────────────────────────────────────────────────────────
CAMERA_INDEX   = 0          # kalau salah, auto-scan index 0..3 tetap jalan
FRAME_WIDTH    = 1920
FRAME_HEIGHT   = 1080
FRAME_FPS      = 30

# ── Jarak target & kalibrasi pinhole ─────────────────────────────────────
TARGET_DIST_CM      = 30.0
DIST_TOLERANCE      = 2.0    # 28–32 cm dianggap "pas" (state APPROACH)
# Toleransi radius saat ORBIT. Sekarang dicek TIAP siklus orbit (bukan
# periodik 3 detik seperti sebelumnya), jadi ambangnya dibuat lebih kecil
# dari toleransi APPROACH supaya drift ditangkap & dikoreksi sejak dini,
# sebelum sempat melebar (lihat catatan di blok ORBIT).
DIST_TOLERANCE_ORBIT = 10.0
FOCAL_LENGTH        = 424.26 # kalibrasi kamera (BAB 4, subbab 4.2.2)

# ── PROFIL OBJEK ─────────────────────────────────────────────────────────
# Tombol di UI memilih salah satu profil ini. "real_width_cm" HARUS cocok
# dengan kalibrasi FOCAL_LENGTH di atas (jarak = real_width*focal/pixel_w).
#   - "buah" : kelas COCO apple (id 47)
#   - "kaki" : kelas COCO person (id 0) -> ganti id/lebar kalau kamu
#              kalibrasi objek kaki secara khusus.
OBJECTS = {
    "buah": {"label": "Buah",  "classes": {47: "apple"},  "real_width_cm": 27.69},
    "kaki": {"label": "Kaki",  "classes": {0:  "person"}, "real_width_cm": 45.0},
}
DEFAULT_OBJECT = "buah"

# Tandai profil yang BELUM dikalibrasi jarak aktualnya. Untuk profil di
# daftar ini, robot TIDAK akan melakukan koreksi mundur/maju saat APPROACH
# (cukup luruskan ke tengah lalu diam), supaya robot tidak kabur menyerong
# selagi kamu mengambil data kalibrasi. Hapus "kaki" dari sini setelah
# real_width_cm-nya sudah diisi nilai hasil kalibrasi.
UNCALIBRATED_OBJECTS = set()  # kaki sudah dikalibrasi real_width=45cm

# ── Lock-on bounding box (cegah robot bereaksi ke noise bbox) ─────────────
LOCK_MIN_FRAMES      = 2
LOCK_W_TOLERANCE     = 0.25
LOCK_CX_TOLERANCE_PX = 60

# Objek harus di TENGAH frame sebelum mulai orbit
CENTER_TOLERANCE_PX = 80

# Toleransi tengah KHUSUS untuk koreksi arah hadap selama ORBIT (bukan saat
# APPROACH). Dibuat lebih longgar dari CENTER_TOLERANCE_PX karena selama
# orbit wajar kalau objek sedikit goyang dari tengah; kalau terlalu ketat,
# robot akan terus-terusan berhenti untuk koreksi kecil dan orbit jadi
# patah-patah / tidak progres.
CENTER_TOLERANCE_ORBIT_PX = 140
# Pulse putar kecil untuk menarik objek balik ke tengah saat orbit
ORBIT_RECENTER_PULSE = 0.08

# ── YOLOv8 ───────────────────────────────────────────────────────────────
YOLO_MODEL      = "yolov8n.pt"
YOLO_CONF       = 0.45
YOLO_INFER_SIZE = 480       # turunkan ke 320 kalau masih delay

# ── Orbit ────────────────────────────────────────────────────────────────
# CATATAN PENTING (fix "cuma 180 derajat"):
# Sebelumnya orbit berhenti murni berdasarkan WAKTU (elapsed >= ORBIT_DURATION),
# jadi kalau kecepatan fisik robot meleset dari asumsi, orbit bisa berhenti
# di setengah lingkaran (~180°) walau timer belum habis 1 lap penuh, atau
# sebaliknya. Sekarang orbit berhenti berdasarkan SUDUT (orbit_deg, sudah
# diakumulasi tiap siklus di _fsm_loop) mencapai ORBIT_TARGET_DEG = 360.
# ORBIT_DURATION tetap dipertahankan sebagai SAFETY CAP (durasi maksimum)
# supaya kalau akumulasi sudut meleset/macet, robot tidak orbit selamanya.
ORBIT_TARGET_DEG = 360.0    # sudut orbit yang mau dicapai (ubah kalau perlu)
ORBIT_DURATION = 64         # detik, SAFETY CAP (naik dari 32 -> 64 supaya
                             # cukup waktu buat menempuh 360° penuh, bukan
                             # cuma separuh lap)
# ── Orientasi kamera terhadap badan robot ────────────────────────────────
# Kamera dipindah ke BELAKANG (180 deg dari posisi lama yang di antara
# M1-M3, sekarang di antara M4-M2). Robot harus mendekat ke arah kamera
# MENGHADAP, jadi semua arah gerak "logis" (maju=mendekat objek) perlu
# dibalik ke arah fisik yang benar.
#   CAM_FACING = "front" -> kamera di posisi lama (depan), tidak ada balik
#   CAM_FACING = "back"  -> kamera di belakang, arak gerak dibalik 180 deg
CAM_FACING = "back"
ORBIT_DIR  = 1          # 1 = CW, -1 = CCW (lihat juga efek CAM_FACING)

# Pulsing: motor nyala PULSE_T_ON detik -> mati -> jeda PULSE_T_OFF detik
PULSE_T_ON  = 0.30
PULSE_T_OFF = 0.12          # jeda pendek = orbit lebih cepat

# ── Video ────────────────────────────────────────────────────────────────
VIDEO_DIR   = Path("/home/rey/orbit_videos")
VIDEO_CODEC = "mp4v"  # terbukti jalan di Raspi

# ── Kecepatan motor (PWM duty 0–100) ─────────────────────────────────────
SPD_ORBIT    = 100
SPD_APPROACH = 100
SPD_TURN     = 95
SPD_CARI     = 90

# Orbit (REDESAIN, Opsi A): tiap orbit_step() = 1x rotasi singkat
# (putar_kiri/kanan) lalu 1x translasi singkat maju, BUKAN satu langkah
# dengan arah motor campuran. Durasi translasi tiap pulse di sini;
# durasi rotasi dihitung dinamis di orbit_step() lewat radius_bias.
# Dinaikkan dari 0.10 -> 0.13: porsi rotasi dikurangi (lihat orbit_step)
# karena rotasi-di-tempat terbukti drift ke M3 di lapangan; translasi
# dinaikkan supaya total siklus tetap menghasilkan progress orbit yang
# wajar walau rotasinya lebih singkat.
ORBIT_TRANSLATE_T = 0.22

# Server
WEB_HOST = "0.0.0.0"
WEB_PORT = 5000

# ═════════════════════════════════════════════════════════════════════════
# 2. GPIO / MOTOR SETUP  (pin sama persis hardware kamu)
# ═════════════════════════════════════════════════════════════════════════

GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)

ENA1, IN1, IN2 = 12, 16, 20     # M1 Front
ENB1, IN3, IN4 = 13, 21, 26     # M2 Back
ENA2, IN5, IN6 = 18, 23, 24     # M3 Right
ENB2, IN7, IN8 = 19, 25,  5     # M4 Left

MOTOR_PINS  = [IN1, IN2, IN3, IN4, IN5, IN6, IN7, IN8]
ENABLE_PINS = [ENA1, ENB1, ENA2, ENB2]

for p in MOTOR_PINS:
    GPIO.setup(p, GPIO.OUT)
    GPIO.output(p, GPIO.LOW)
for p in ENABLE_PINS:
    GPIO.setup(p, GPIO.OUT)

pwm1A = GPIO.PWM(ENA1, 1000); pwm1A.start(0)
pwm1B = GPIO.PWM(ENB1, 1000); pwm1B.start(0)
pwm2A = GPIO.PWM(ENA2, 1000); pwm2A.start(0)
pwm2B = GPIO.PWM(ENB2, 1000); pwm2B.start(0)

# Lock supaya FSM-thread dan tombol UI tidak adu set GPIO bersamaan
_motor_lock = threading.Lock()


def _set_speed(spd):
    pwm1A.ChangeDutyCycle(spd)
    pwm1B.ChangeDutyCycle(spd)
    pwm2A.ChangeDutyCycle(spd)
    pwm2B.ChangeDutyCycle(spd)


def stop():
    with _motor_lock:
        for p in MOTOR_PINS:
            GPIO.output(p, GPIO.LOW)
        _set_speed(0)


def _phys_maju(spd=SPD_APPROACH):
    with _motor_lock:
        GPIO.output(IN1, 1); GPIO.output(IN2, 0)
        GPIO.output(IN3, 1); GPIO.output(IN4, 0)
        GPIO.output(IN5, 1); GPIO.output(IN6, 0)
        GPIO.output(IN7, 1); GPIO.output(IN8, 0)
        _set_speed(spd)


def _phys_mundur(spd=SPD_APPROACH):
    with _motor_lock:
        GPIO.output(IN1, 0); GPIO.output(IN2, 1)
        GPIO.output(IN3, 0); GPIO.output(IN4, 1)
        GPIO.output(IN5, 0); GPIO.output(IN6, 1)
        GPIO.output(IN7, 0); GPIO.output(IN8, 1)
        _set_speed(spd)


def _phys_putar_kiri(spd=SPD_TURN):
    with _motor_lock:
        GPIO.output(IN1, 0); GPIO.output(IN2, 1)
        GPIO.output(IN3, 0); GPIO.output(IN4, 1)
        GPIO.output(IN5, 1); GPIO.output(IN6, 0)
        GPIO.output(IN7, 1); GPIO.output(IN8, 0)
        _set_speed(spd)


def _phys_putar_kanan(spd=SPD_TURN):
    with _motor_lock:
        GPIO.output(IN1, 1); GPIO.output(IN2, 0)
        GPIO.output(IN3, 1); GPIO.output(IN4, 0)
        GPIO.output(IN5, 0); GPIO.output(IN6, 1)
        GPIO.output(IN7, 0); GPIO.output(IN8, 1)
        _set_speed(spd)


# ── Wrapper "logis" (sadar orientasi kamera) ─────────────────────────────
# FSM memanggil maju()=mendekat objek, mundur()=menjauh, dst. secara LOGIS.
#
# CATATAN HASIL TES LAPANGAN (penting, jangan diubah tanpa tes ulang):
# Saat CAM_FACING="back" sempat dicoba dengan _FLIP=True, hasilnya FSM
# panggil maju() (karena dist 45-50cm > target) tapi robot malah menjauh
# (mundur fisik). Artinya _phys_maju/_phys_mundur SUDAH benar secara fisik
# apa adanya (mundur=menjauh, sesuai namanya) -- yang salah adalah
# membalikkannya. Kesimpulan: meski kamera dipindah ke M4-M2, arah fisik
# "maju robot" tetap = "ke arah kamera menghadap", TIDAK perlu dibalik
# untuk pasangan maju/mundur. _FLIP dipertahankan ada (bukan dihapus)
# supaya kalau suatu saat orientasi badan robot betul2 dibalik (bukan
# cuma kameranya), tinggal set True lagi tanpa bongkar kode.
_FLIP = False   # <- hasil tes lapangan: JANGAN diubah ke True lagi
                #    kecuali sudah dites ulang dan terbukti perlu.


def maju(spd=SPD_APPROACH):
    (_phys_mundur if _FLIP else _phys_maju)(spd)


def mundur(spd=SPD_APPROACH):
    (_phys_maju if _FLIP else _phys_mundur)(spd)


def putar_kiri(spd=SPD_TURN):
    (_phys_putar_kanan if _FLIP else _phys_putar_kiri)(spd)


def putar_kanan(spd=SPD_TURN):
    (_phys_putar_kiri if _FLIP else _phys_putar_kanan)(spd)


def orbit_step(direction=1, spd=SPD_ORBIT, radius_bias=0.0):
    """
    REDESAIN (Opsi A): orbit BUKAN lagi satu langkah dengan arah motor
    campuran (M1/M2 satu arah vs M3/M4 arah berlawanan dengan speed beda
    sedikit). Itu secara fisik adalah ROTASI MURNI berlabel 'orbit', dan
    untuk roda formasi-X 45 deg, mode itu bikin motor saling melawan
    radius satu sama lain -> motor dengung/bunyi, bukan gerak arc halus.

    Tidak ada kinematika omni formal di proyek ini (threshold+pulsing,
    bukan PID/inverse-kinematics -- lihat BAB 4), jadi orbit didekati
    sebagai 2 gerak kecil berurutan yang MASING-MASING sudah tervalidasi:
      1) rotasi kecil di tempat (putar_kiri/kanan) -> ubah arah hadap
      2) translasi pendek maju -> badan robot ikut bergeser
    Berurutan (bukan campur jadi satu langkah), tiap motor di tiap
    sub-langkah punya SATU pasangan arah yang konsisten (sama seperti
    saat dites manual & terbukti lurus), jadi tidak ada motor yang
    dipaksa melawan motor lain.

    radius_bias: dipertahankan utk kompatibilitas signature lama, tapi
    pengaruhnya sekarang ke porsi rotasi vs translasi tiap pulse, bukan
    ke delta speed motor (radius_bias>0 -> sedikit lebih banyak rotasi,
    radius_bias<0 -> sedikit lebih banyak translasi).

    CATATAN LAPANGAN: rotasi-di-tempat (putar_kanan/kiri) pada roda
    formasi-X 45 deg ternyata punya drift halus ke motor tertentu (M3)
    -- pengelompokan motor yang dipakai didesain & tervalidasi utk gerak
    LURUS, bukan rotasi di tempat utk geometri roda-X, jadi rotasi punya
    ketidakseimbangan kecil yang tidak muncul saat translasi murni.
    Porsi rotasi per-siklus DIKURANGI (0.07s -> 0.045s default) dan porsi
    translasi DINAIKKAN (0.10s -> 0.13s) supaya total waktu robot
    menghabiskan dalam mode rotasi yang rawan drift itu lebih singkat,
    sambil tetap menghasilkan efek mengitari objek lewat akumulasi kecil
    yang lebih sering.
    """
    rotate_t = max(0.02, min(0.05, 0.03 + radius_bias * 0.01))

    if direction == 1:        # CW
        putar_kanan(spd=min(100, spd))
    else:                      # CCW
        putar_kiri(spd=min(100, spd))
    time.sleep(rotate_t)
    stop()

    _phys_mundur(spd=spd)  # belok arah berlawanan = arc orbit CW
    time.sleep(ORBIT_TRANSLATE_T)
    stop()


def orbit_pulse(direction=1, spd=SPD_ORBIT, t_on=PULSE_T_ON):
    """
    Satu pulse orbit. orbit_step() sekarang SUDAH mengurus timing & stop
    di dalamnya sendiri (rotasi singkat -> translasi singkat -> stop),
    jadi di sini tidak perlu sleep/stop tambahan lagi (dulu ada, tapi
    jadi delay kosong yang mubazir karena motor sudah berhenti dari
    dalam orbit_step). t_on dipertahankan di signature utk kompatibilitas
    pemanggil lama, tapi tidak lagi dipakai untuk nge-delay di sini.
    """
    orbit_step(direction=direction, spd=spd)


# ═════════════════════════════════════════════════════════════════════════
# 3. ESTIMASI JARAK (pinhole model)
# ═════════════════════════════════════════════════════════════════════════

def estimasi_jarak(bbox_width_px, real_width_cm):
    """distance = (real_width × focal_length) / pixel_width"""
    if bbox_width_px <= 0:
        return 9999.0
    return (real_width_cm * FOCAL_LENGTH) / bbox_width_px


# ═════════════════════════════════════════════════════════════════════════
# 4. DETECTOR (kamera + YOLO di thread terpisah, jalan terus)
# ═════════════════════════════════════════════════════════════════════════

class Detector:
    def __init__(self, model_path):
        print(f"[YOLO] Memuat model {model_path} ...")
        self.model = YOLO(model_path)

        self.object_key = DEFAULT_OBJECT       # "buah" / "kaki"
        self.dist  = None
        self.cx    = None
        self.label = None
        self.frame = None        # frame mentah (untuk rekam)
        self.annotated = None    # frame + kotak deteksi (untuk stream)
        self.ts     = 0.0
        self.locked = False
        self.bbox_w = None       # lebar bbox mentah (px) utk kalibrasi live
        self.bbox_h = None

        self._lock = threading.Lock()
        self._stop = False

        self._last_w   = None
        self._last_cx  = None
        self._stable_n = 0

    # — dipanggil dari Flask saat tombol Kaki/Buah ditekan —
    def set_object(self, key):
        if key not in OBJECTS:
            return
        with self._lock:
            self.object_key = key
            # reset lock-on supaya tidak pakai bbox objek lama
            self._last_w = None
            self._last_cx = None
            self._stable_n = 0
            self.dist = self.cx = self.label = None
            self.locked = False

    def start(self, cap):
        self._cap = cap
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def shutdown(self):
        self._stop = True

    def _loop(self):
        while not self._stop:
            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            with self._lock:
                cfg = OBJECTS[self.object_key]
            target_classes = cfg["classes"]
            real_width     = cfg["real_width_cm"]

            results = self.model(
                frame, conf=YOLO_CONF,
                classes=list(target_classes.keys()),
                imgsz=YOLO_INFER_SIZE, verbose=False,
            )

            best_box, best_area = None, 0
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    if cls_id not in target_classes:
                        continue
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    area = (x2 - x1) * (y2 - y1)
                    if area > best_area:
                        best_area = area
                        best_box  = (x1, y1, x2, y2, cls_id)

            ann = results[0].plot() if results else frame.copy()

            # Lock-on: bbox harus stabil beberapa frame berturut-turut
            is_locked = False
            if best_box:
                x1, y1, x2, y2, cls_id = best_box
                w  = x2 - x1
                cx = (x1 + x2) / 2
                if self._last_w is not None:
                    dw_ratio = abs(w - self._last_w) / max(self._last_w, 1)
                    dcx_px   = abs(cx - self._last_cx)
                    if dw_ratio < LOCK_W_TOLERANCE and dcx_px < LOCK_CX_TOLERANCE_PX:
                        self._stable_n += 1
                    else:
                        self._stable_n = 0
                else:
                    self._stable_n = 0
                self._last_w, self._last_cx = w, cx
                is_locked = self._stable_n >= LOCK_MIN_FRAMES
            else:
                self._stable_n = 0
                self._last_w = self._last_cx = None

            with self._lock:
                self.frame = frame.copy()
                self.annotated = ann
                self.ts = time.time()
                self.locked = is_locked
                if best_box and is_locked:
                    x1, y1, x2, y2, cls_id = best_box
                    w = x2 - x1
                    h = y2 - y1
                    self.dist  = estimasi_jarak(w, real_width)
                    self.cx    = (x1 + x2) / 2
                    self.label = target_classes[cls_id]
                    self.bbox_w = w        # lebar bbox mentah (px) utk kalibrasi
                    self.bbox_h = h
                    # DEBUG SEMENTARA: cetak ukuran bbox penuh badan (px)
                    # buat kalibrasi rasio kaki/badan. Hapus baris print ini
                    # setelah CALIB_RATIO_KAKI di config diisi nilai final.
                    if self.object_key == "kaki":
                        print(f"[CALIB-KAKI] bbox penuh: w={w:.0f}px h={h:.0f}px "
                              f"-> dist(asumsi badan penuh)={self.dist:.1f}cm "
                              f"| ukur jarak ASLI pakai meteran sekarang, lalu "
                              f"catat w di sini.")
                elif not best_box:
                    self.dist = self.cx = self.label = None
                    self.bbox_w = None

    def get_with_age(self):
        with self._lock:
            age = time.time() - self.ts if self.ts else 9999.0
            return (self.dist, self.cx, self.label,
                    self.frame, self.annotated, age, self.locked)

    def snapshot_raw(self):
        with self._lock:
            return None if self.frame is None else self.frame.copy()

    def snapshot_annotated(self):
        with self._lock:
            return None if self.annotated is None else self.annotated.copy()


# ═════════════════════════════════════════════════════════════════════════
# 5. RECORDER (thread terpisah, rekam pada FPS tetap supaya timing benar)
# ═════════════════════════════════════════════════════════════════════════

class RecorderManager:
    """
    Rekam frame sebagai JPEG ke folder sementara, lalu
    gabungkan jadi MP4 berkualitas tinggi via ffmpeg.
    Target bitrate 5 Mbps -> ~20MB per 30 detik.
    """
    def __init__(self, detector):
        self.det = detector
        self._stop_evt = None
        self._thread   = None
        self._lock     = threading.Lock()
        self.recording = False
        self.last_path = None
        self._tmp_dir  = None

    def start(self):
        with self._lock:
            if self.recording:
                return False, "Sudah merekam."
            VIDEO_DIR.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.last_path = VIDEO_DIR / f"orbit_{ts}.mp4"
            self._tmp_dir  = VIDEO_DIR / f"_tmp_{ts}"
            self._tmp_dir.mkdir(parents=True, exist_ok=True)
            self._stop_evt = threading.Event()
            self._thread   = threading.Thread(
                target=self._loop,
                args=(self.last_path, self._tmp_dir, self._stop_evt),
                daemon=True)
            self.recording = True
            self._thread.start()
            print(f"[REC] Mulai rekam -> {self.last_path}")
            return True, str(self.last_path)

    def stop(self):
        with self._lock:
            if not self.recording:
                return False, "Tidak sedang merekam."
            self._stop_evt.set()
            self.recording = False
            path = self.last_path
        print(f"[REC] Stop, encoding video...")
        return True, str(path)

    def _loop(self, out_path, tmp_dir, stop_evt):
        import subprocess, shutil
        interval = 1.0 / FRAME_FPS
        next_t   = time.time()
        idx      = 0
        while not stop_evt.is_set():
            frame = self.det.snapshot_raw()
            if frame is not None:
                fname = tmp_dir / f"f{idx:06d}.jpg"
                cv2.imwrite(str(fname), frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                idx += 1
            next_t += interval
            sl = next_t - time.time()
            if sl > 0:
                time.sleep(sl)
            else:
                next_t = time.time()

        if idx > 0:
            cmd = [
                "ffmpeg", "-y",
                "-framerate", str(FRAME_FPS),
                "-i", str(tmp_dir / "f%06d.jpg"),
                "-c:v", "libx264",
                "-b:v", "5M",
                "-pix_fmt", "yuv420p",
                str(out_path)
            ]
            print(f"[REC] ffmpeg encode {idx} frame...")
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                import os
                sz = os.path.getsize(out_path) / 1024 / 1024
                print(f"[REC] Selesai: {out_path.name} ({sz:.1f} MB)")
            else:
                print(f"[REC] ffmpeg error: {r.stderr[:300]}")
        try:
            shutil.rmtree(str(tmp_dir))
        except Exception:
            pass


# ═════════════════════════════════════════════════════════════════════════
# 6. ROBOT CONTROLLER (FSM: CARI -> APPROACH -> ORBIT), bisa start/stop
# ═════════════════════════════════════════════════════════════════════════

STATE_IDLE     = "IDLE"
STATE_CARI     = "CARI"
STATE_APPROACH = "APPROACH"
STATE_ORBIT    = "ORBIT"


class RobotController:
    def __init__(self, detector):
        self.det = detector
        self.state = STATE_IDLE
        self._running = False           # True kalau tombol START ditekan
        self._stop_thread = False
        self._lock = threading.Lock()

        self._orbit_start = 0.0
        self.orbit_deg = 0.0
        self.STALE_LIMIT = 0.5
        # CHECK_INTERVAL/_last_check_t (cek radius periodik tiap 3 detik)
        # DIHAPUS -- koreksi radius sekarang dicek TIAP siklus orbit utk
        # mencegah drift membesar (lihat blok ORBIT & DIST_TOLERANCE_ORBIT).

        self._thread = threading.Thread(target=self._fsm_loop, daemon=True)
        self._thread.start()

    def start(self):
        with self._lock:
            if self._running:
                return False
            self._running = True
            self.state = STATE_CARI
            self.orbit_deg = 0.0
        print("[ROBOT] START -> mulai baca jarak + orbit")
        return True

    def stop(self):
        with self._lock:
            self._running = False
            self.state = STATE_IDLE
        stop()
        print("[ROBOT] STOP -> motor berhenti")
        return True

    def shutdown(self):
        self._stop_thread = True

    def status(self):
        with self._lock:
            return self._running, self.state, self.orbit_deg

    # ── loop FSM, hidup sepanjang program; hanya bertindak saat _running ──
    def _fsm_loop(self):
        while not self._stop_thread:
            with self._lock:
                running = self._running
                state   = self.state

            if not running:
                time.sleep(0.05)
                continue

            dist, cx, label, _, _, age, locked = self.det.get_with_age()

            # ───────────── CARI ─────────────
            if state == STATE_CARI:
                if dist is None:
                    putar_kanan(spd=SPD_CARI)
                    time.sleep(0.1)
                    stop()
                else:
                    stop()
                    print(f"[CARI] '{label}' terdeteksi @ {dist:.1f} cm")
                    self._set_state(STATE_APPROACH)

            # ─────────── APPROACH ───────────
            elif state == STATE_APPROACH:
                if dist is None:
                    stop()
                    self._set_state(STATE_CARI)
                    continue

                # PENTING: cek lock-on & kesegaran data DULU, sebelum
                # menghitung err apa pun. Kalau bbox belum locked, nilai
                # dist/cx yang dikembalikan Detector adalah nilai LAMA
                # (lihat komentar di Detector._loop) -- bisa jadi diambil
                # sebelum objek benar-benar di posisi sekarang. Kalau ini
                # dipakai langsung untuk maju/mundur, robot bergerak
                # berdasarkan data basi (misal masih dianggap <30cm padahal
                # sekarang sudah pas) -> robot mundur padahal sudah pas.
                if not locked or age > self.STALE_LIMIT:
                    stop()
                    time.sleep(0.05)
                    continue

                cx_err = (cx - FRAME_WIDTH / 2) if cx is not None else 0
                err    = dist - TARGET_DIST_CM

                if abs(cx_err) > CENTER_TOLERANCE_PX:
                    if cx_err > 0:
                        putar_kanan(spd=45)
                    else:
                        putar_kiri(spd=45)
                    # durasi dinaikkan dari 0.06s -> 0.15s: untuk pulse
                    # SEPENDEK itu, delay startup antar 4x ChangeDutyCycle()
                    # yang dipanggil berurutan (bukan benar2 serentak) jadi
                    # proporsinya besar -> gerakan kelihatan serong/miring.
                    # Pulse lebih panjang membuat delay startup itu jadi
                    # proporsi kecil dari total gerak -> lurus lagi.
                    time.sleep(0.15); stop()
                    continue

                # Kalau objek belum dikalibrasi (mis. "kaki"), JANGAN koreksi
                # jarak maju/mundur -- nilai dist-nya belum bisa dipercaya,
                # jadi koreksi mundur malah bikin robot kabur menyerong.
                # Cukup pastikan di tengah (sudah dicek di atas), lalu diam.
                if self.det.object_key in UNCALIBRATED_OBJECTS:
                    stop()
                    time.sleep(0.1)
                    continue

                # Durasi pulse koreksi jarak PROPORSIONAL ke besar error.
                # Sebelumnya selalu 0.15s tetap, tidak peduli selisihnya
                # 28cm atau 1cm. Untuk selisih besar (mis. 58cm -> target
                # 30cm), pulse sependek itu membuat motor selalu di-stop
                # sebelum sempat lewat starting-torque/inrush -> decit
                # start berulang tiap pulse, gerakan tersendat. Sekarang
                # makin besar |err|, makin panjang pulse-nya (motor sempat
                # capai kecepatan stabil dulu), dan tetap pendek (halus)
                # saat sudah mendekati target untuk presisi.
                def _approach_pulse_t(abs_err):
                    # 0.15s di dekat toleransi -> naik bertahap -> cap 0.4s
                    # supaya tetap aman (tidak overshoot jauh per pulse)
                    return max(0.15, min(0.40, 0.15 + abs_err * 0.01))

                if err > DIST_TOLERANCE:
                    t = _approach_pulse_t(abs(err))
                    maju(spd=SPD_APPROACH); time.sleep(t); stop()
                    continue
                if err < -DIST_TOLERANCE:
                    t = _approach_pulse_t(abs(err))
                    mundur(spd=SPD_APPROACH); time.sleep(t); stop()
                    continue

                # Sampai sini: data sudah locked & segar, posisi tengah,
                # dan jarak sudah dalam toleransi -> baru benar2 mulai ORBIT
                stop()
                print(f"[APPROACH] PAS: {dist:.1f}cm, tengah, locked -> ORBIT")
                self._orbit_start  = time.time()
                self.orbit_deg = 0.0
                self._set_state(STATE_ORBIT)

            # ───────────── ORBIT ─────────────
            elif state == STATE_ORBIT:
                elapsed = time.time() - self._orbit_start
                # BERHENTI kalau sudah mencapai target sudut (360°) ATAU
                # kalau waktu sudah melewati safety cap (ORBIT_DURATION) --
                # yang mana lebih dulu tercapai. Dulu HANYA dicek elapsed,
                # jadi kalau timer belum habis tapi robot sudah muter
                # kurang/lebih dari 1 lap, orbit tetap lanjut/berhenti
                # tanpa memperhatikan sudah berapa derajat sebenarnya.
                if self.orbit_deg >= ORBIT_TARGET_DEG or elapsed >= ORBIT_DURATION:
                    stop()
                    print(f"[ORBIT] Selesai {elapsed:.1f}s | {self.orbit_deg:.0f}° -> ulang")
                    self.orbit_deg = 0.0
                    self._orbit_start = time.time()
                    continue

                # Koreksi jarak DULU sebelum cek bbox
                if dist is not None:
                    e = dist - TARGET_DIST_CM
                    if abs(e) > 8.0:
                        print(f"[KOREKSI] dist={dist:.1f}cm -> {'maju' if e>0 else 'mundur'}")
                        stop(); time.sleep(1.0)
                        for _ in range(20):
                            d, _, _, _, _, _, _ = self.det.get_with_age()
                            if d is None: time.sleep(0.2); continue
                            if abs(d - TARGET_DIST_CM) <= 8.0:
                                print(f"[KOREKSI] OK {d:.1f}cm"); break
                            if d - TARGET_DIST_CM > 0: maju(spd=88)
                            else: mundur(spd=88)
                            time.sleep(0.40); stop(); time.sleep(1.0)
                        stop(); time.sleep(1.0); continue

                # Bbox hilang = pause
                if cx is None or age > self.STALE_LIMIT:
                    stop(); time.sleep(0.3); continue

                orbit_pulse(direction=ORBIT_DIR, spd=SPD_ORBIT)
                time.sleep(PULSE_T_OFF)
                self.orbit_deg += 2.5  # deg per pulse, dikalibrasi ulang

    def _set_state(self, new_state):
        with self._lock:
            # kalau di tengah jalan tombol STOP ditekan, jangan timpa IDLE
            if self._running:
                self.state = new_state


# ═════════════════════════════════════════════════════════════════════════
# 7. FLASK WEB UI
# ═════════════════════════════════════════════════════════════════════════

app = Flask(__name__)
det = None            # diisi di main()
recorder = None
robot = None

PAGE = """
<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Robot Omni Fotogrametri</title>
<style>
  :root { --bg:#0f1115; --card:#1a1d24; --line:#2a2f3a; --txt:#e6e9ef;
          --muted:#9aa3b2; --accent:#4f8cff; --green:#2ecc71; --red:#ff5160;
          --amber:#ffb020; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
         background:var(--bg); color:var(--txt); }
  .wrap { max-width:880px; margin:0 auto; padding:16px; }
  h1 { font-size:18px; margin:6px 0 14px; font-weight:600; letter-spacing:.2px; }
  .stream { width:100%; border-radius:14px; border:1px solid var(--line);
            background:#000; display:block; aspect-ratio:16/9; object-fit:contain; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-top:14px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:14px;
          padding:14px; }
  .card h2 { font-size:12px; text-transform:uppercase; letter-spacing:1px;
             color:var(--muted); margin:0 0 10px; }
  .row { display:flex; gap:10px; }
  button { flex:1; padding:14px 10px; border-radius:11px; border:1px solid var(--line);
           background:#232733; color:var(--txt); font-size:15px; font-weight:600;
           cursor:pointer; transition:.12s; }
  button:active { transform:scale(.97); }
  button.on { border-color:transparent; }
  .obj.on    { background:var(--accent); }
  .rec-go.on { background:var(--red); }
  .run-go.on { background:var(--green); color:#06210f; }
  .stop      { background:#2b2f3a; }
  .status { margin-top:14px; }
  .stat-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px 16px; }
  .stat { display:flex; justify-content:space-between; padding:7px 0;
          border-bottom:1px dashed var(--line); font-size:14px; }
  .stat span:first-child { color:var(--muted); }
  .pill { padding:2px 10px; border-radius:999px; font-size:12px; font-weight:700; }
  .pill.idle { background:#2b2f3a; color:var(--muted); }
  .pill.live { background:rgba(46,204,113,.15); color:var(--green); }
  .pill.rec  { background:rgba(255,81,96,.15); color:var(--red); }
  .hint { color:var(--muted); font-size:12px; margin-top:8px; line-height:1.5; }
</style>
</head>
<body>
<div class="wrap">
  <h1>🤖 Robot Omni Fotogrametri</h1>
  <img class="stream" src="/video_feed" alt="stream kamera">

  <div class="grid">
    <div class="card">
      <h2>Objek di-scan</h2>
      <div class="row">
        <button class="obj" id="btn-kaki" onclick="setObj('kaki')">Kaki</button>
        <button class="obj" id="btn-buah" onclick="setObj('buah')">Buah</button>
      </div>
      <p class="hint">Pilih objek yang mau dideteksi & di-orbit.</p>
    </div>

    <div class="card">
      <h2>Rekam Video</h2>
      <div class="row">
        <button class="rec-go" id="btn-rec" onclick="rec('start')">● Record</button>
        <button class="stop" onclick="rec('stop')">Stop</button>
      </div>
      <p class="hint">Rekam stream kamera ke file mp4 di Raspberry Pi.</p>
    </div>

    <div class="card" style="grid-column:1 / -1;">
      <h2>Kontrol Robot</h2>
      <div class="row">
        <button class="run-go" id="btn-run" onclick="rob('start')">▶ Start</button>
        <button class="stop" onclick="rob('stop')">■ Stop</button>
      </div>
      <p class="hint">Start = robot mulai baca jarak lalu orbit otomatis. Stop = motor berhenti.</p>
    </div>
  </div>

  <div class="card status" style="margin-top:10px;background:#1a1d24;border:1px solid #2a2f3a;border-radius:14px;padding:14px">
    <h2 style="font-size:11px;text-transform:uppercase;letter-spacing:1.2px;color:#9aa3b2;margin:0 0 10px">Kirim ke Mac</h2>
    <button id="btn-send" onclick="sendMac()" style="width:100%;padding:13px;background:#2b1a00;border:1px solid #ffb020;color:#ffb020;border-radius:11px;font-size:14px;font-weight:700;cursor:pointer">📤 Kirim Video Terakhir ke Mac</button>
    <p id="send-log" style="color:#9aa3b2;font-size:11px;margin:8px 0 0">Kirim ke Desktop: /Users/rahardian.aldhi0924icloud.com/Desktop</p>
  </div>

  <div class="card status">
    <h2>Status</h2>
    <div class="stat-grid">
      <div class="stat"><span>State</span><span class="pill idle" id="s-state">-</span></div>
      <div class="stat"><span>Objek</span><span id="s-obj">-</span></div>
      <div class="stat"><span>Label</span><span id="s-label">-</span></div>
      <div class="stat"><span>Jarak</span><span id="s-dist">-</span></div>
      <div class="stat"><span>Lock-on</span><span id="s-lock">-</span></div>
      <div class="stat"><span>Sudut orbit</span><span id="s-deg">-</span></div>
      <div class="stat"><span>Robot</span><span class="pill idle" id="s-run">OFF</span></div>
      <div class="stat"><span>Rekam</span><span class="pill idle" id="s-rec">OFF</span></div>
    </div>
  </div>
</div>

<script>
const post = (u) => fetch(u, {method:'POST'}).then(r=>r.json());
function setObj(k){ post('/set_object/'+k); }
function rec(a){ post('/record/'+a); }
function rob(a){ post('/robot/'+a); }

async function sendMac(){
  const btn = document.getElementById('btn-send');
  const log = document.getElementById('send-log');
  btn.textContent = '⏳ Mengirim...'; btn.disabled = true;
  try{
    const r = await (await fetch('/send_to_mac',{method:'POST'})).json();
    log.textContent = r.ok ? '✅ '+r.msg : '❌ '+r.msg;
    log.style.color = r.ok ? '#2ecc71' : '#ff5160';
  }catch(e){ log.textContent = '❌ Error koneksi'; }
  btn.textContent = '📤 Kirim Video Terakhir ke Mac'; btn.disabled = false;
}
async function poll(){
  try {
    const s = await (await fetch('/status')).json();
    document.getElementById('s-state').textContent = s.state;
    document.getElementById('s-obj').textContent   = s.object_label;
    document.getElementById('s-label').textContent = s.label || '-';
    document.getElementById('s-dist').textContent  = s.dist!=null ? s.dist.toFixed(1)+' cm' : '-';
    document.getElementById('s-lock').textContent  = s.locked ? '✓ terkunci' : 'belum';
    document.getElementById('s-deg').textContent   = s.orbit_deg.toFixed(0)+'°';

    const run = document.getElementById('s-run');
    run.textContent = s.running ? 'ON' : 'OFF';
    run.className = 'pill ' + (s.running ? 'live' : 'idle');

    const rec = document.getElementById('s-rec');
    rec.textContent = s.recording ? '● REC' : 'OFF';
    rec.className = 'pill ' + (s.recording ? 'rec' : 'idle');

    const st = document.getElementById('s-state');
    st.className = 'pill ' + (s.state==='IDLE' ? 'idle' : 'live');

    // highlight tombol aktif
    document.getElementById('btn-kaki').classList.toggle('on', s.object==='kaki');
    document.getElementById('btn-buah').classList.toggle('on', s.object==='buah');
    document.getElementById('btn-rec').classList.toggle('on', s.recording);
    document.getElementById('btn-run').classList.toggle('on', s.running);
  } catch(e) {}
}
setInterval(poll, 500); poll();
</script>
</body>
</html>
"""


def _overlay(frame, lines):
    y = 28
    for ln in lines:
        cv2.putText(frame, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 120), 2, cv2.LINE_AA)
        y += 26
    return frame


def gen_frames():
    while True:
        ann = det.snapshot_annotated()
        if ann is None:
            time.sleep(0.03)
            continue
        dist, cx, label, _, _, age, locked = det.get_with_age()
        running, state, deg = robot.status()
        info = [
            f"State: {state}",
            f"Obj  : {OBJECTS[det.object_key]['label']}",
            f"Dist : {dist:.1f} cm" if dist else "Dist : -",
            f"Lock : {'YES' if locked else 'no'}",
            f"REC  : {'ON' if recorder.recording else 'off'}",
        ]
        # Saat profil kaki: tampilkan lebar bbox mentah (px) di layar
        # supaya bisa kalibrasi langsung dari browser tanpa buka terminal.
        if det.object_key == "kaki" and det.bbox_w:
            info.append(f"bbox_w: {det.bbox_w:.0f}px  (utk kalibrasi)")
        disp = _overlay(ann, info)
        ok, buf = cv2.imencode(".jpg", disp, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
               + buf.tobytes() + b"\r\n")
        time.sleep(1.0 / 20)   # ~20 fps stream


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/set_object/<key>", methods=["POST"])
def set_object(key):
    det.set_object(key)
    return jsonify(ok=True, object=det.object_key)


@app.route("/record/<action>", methods=["POST"])
def record(action):
    if action == "start":
        ok, msg = recorder.start()
    elif action == "stop":
        ok, msg = recorder.stop()
    else:
        ok, msg = False, "aksi tidak dikenal"
    return jsonify(ok=ok, msg=msg, recording=recorder.recording)


@app.route("/robot/<action>", methods=["POST"])
def robot_ctl(action):
    if action == "start":
        robot.start()
    elif action == "stop":
        robot.stop()
    running, state, _ = robot.status()
    return jsonify(ok=True, running=running, state=state)


@app.route("/send_to_mac", methods=["POST"])
def send_to_mac():
    import subprocess, glob, os
    files = sorted(glob.glob("/home/rey/orbit_videos/*.mp4"), key=os.path.getmtime)
    if not files:
        return jsonify(ok=False, msg="Tidak ada video di orbit_videos/")
    latest = files[-1]
    cmd = ["scp", "-o", "StrictHostKeyChecking=no", latest,
           "rahardian.aldhi0924icloud.com@10.47.233.113:/Users/rahardian.aldhi0924icloud.com/Desktop/"]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if result.returncode == 0:
        return jsonify(ok=True, msg=f"Terkirim: {os.path.basename(latest)}")
    return jsonify(ok=False, msg=result.stderr.strip() or "Gagal - pastikan SSH diaktifkan di Mac")

@app.route("/status")
def status():
    dist, cx, label, _, _, age, locked = det.get_with_age()
    running, state, deg = robot.status()
    cfg = OBJECTS[det.object_key]
    return jsonify(
        state=state, running=running, recording=recorder.recording,
        object=det.object_key, object_label=cfg["label"],
        label=label, dist=dist, locked=bool(locked), orbit_deg=deg,
    )


# ═════════════════════════════════════════════════════════════════════════
# 8. KAMERA & MAIN
# ═════════════════════════════════════════════════════════════════════════

def open_camera():
    for idx in range(4):
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                print(f"[CAM] Kamera berfungsi di index {idx}")
                return cap, idx
        cap.release()
    return None, None


def main():
    global det, recorder, robot

    cap, found_idx = open_camera()
    if cap is None:
        raise RuntimeError("Kamera tidak ditemukan di index 0-3! Cek 'ls /dev/video*'.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)  # frame selalu fresh
    cap.set(cv2.CAP_PROP_FPS,          FRAME_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
    print(f"[CAM] {FRAME_WIDTH}x{FRAME_HEIGHT} @ {FRAME_FPS} fps (index {found_idx})")

    det = Detector(YOLO_MODEL)
    det.start(cap)
    time.sleep(2)   # warm-up

    recorder = RecorderManager(det)
    robot    = RobotController(det)

    print(f"[WEB] Buka  http://<IP-raspi>:{WEB_PORT}  di browser")
    try:
        app.run(host=WEB_HOST, port=WEB_PORT, threaded=True, debug=False)
    except KeyboardInterrupt:
        print("\n[EXIT] Ctrl+C")
    finally:
        try: robot.stop()
        except Exception: pass
        if recorder.recording:
            recorder.stop()
        det.shutdown()
        stop()
        pwm1A.stop(); pwm1B.stop(); pwm2A.stop(); pwm2B.stop()
        cap.release()
        GPIO.cleanup()
        print("[DONE] GPIO bersih, program keluar.")


if __name__ == "__main__":
    main()