import cv2
import ctypes
import numpy as np
import time
import torch
import threading
import sqlite3
import sys
import os
import traceback
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageFont

# ==========================================
# 离线与断网隔离设定
# ==========================================
import ultralytics.utils.downloads

original_attempt_download = ultralytics.utils.downloads.attempt_download_asset


def patched_attempt_download_asset(file, *args, **kwargs): return file


ultralytics.utils.downloads.attempt_download_asset = patched_attempt_download_asset
ultralytics.utils.downloads.get_github_assets = lambda *args, **kwargs: (None, [])
import urllib3

urllib3.disable_warnings()
import requests

requests.get = lambda *args, **kwargs: Exception("Network disabled")
torch.hub._validate_not_a_forked_repo = lambda a, b, c: None
torch.hub.download_url_to_file = lambda *args, **kwargs: None

from ultralytics import YOLO

# ==========================================
# 系统核心参数配置区
# ==========================================
CONFIG = {
    'YOLO_CONF_THRESH': 0.40,  # 提高已知零件的置信度阈值，执行“严进”策略
    'YOLO_IOU_THRESH': 0.55,
    'YOLO_IMGSZ': 640,
    'TRACKER_REG_LINE_X': 150,
    'TRACKER_KILL_LINE_X': 30,
    'TRACKER_VOTE_FRAMES': 3,
    'TRACKER_MAX_DISAPPEAR': 2,
    'TRACKER_IOU_THRESH': 0.25,
    'WASHER_CLS_ID': 9,
    'WASHER_MIN_CONF': 0.50,
    'WASHER_AR_MIN': 0.82,
    'WASHER_AR_MAX': 1.22,
    'CV_AREA_MIN': 1000,
    'CV_AREA_MAX': 400000,  # 提高面积上限，兼容大型零件
    'MOG2_HISTORY': 500,
    'MOG2_VAR_THRESH': 36.0,
    'TEMPLATE_MATCH_THRESH': 0.65,
    'IGNORE_CLASSES': [99, 100]
}

YOLO_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "world_industrial_cbam_baked.pt")

torch.set_num_threads(4)
torch.set_grad_enabled(False)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, 'factory_data.db')
DATASET_DIR = os.path.join(BASE_DIR, 'untrained_dataset')
os.makedirs(DATASET_DIR, exist_ok=True)

print("正在初始化混合双流推理引擎 (YOLO + MOG2)...")
model = None
if not os.path.exists(YOLO_MODEL_PATH):
    print(f"警告: 可选 YOLO-World 模型文件 {YOLO_MODEL_PATH} 不存在，请先放入 models/ 目录或修改路径。")
else:
    model = YOLO(YOLO_MODEL_PATH)

CUSTOM_NAMES = {
    0: "alloy_socket_cap_bolt (合金内六角螺栓)",
    1: "carbon_socket_cap_bolt (碳钢内六角螺栓)",
    2: "cross_countersunk_tapping_screw (十字沉头自攻螺钉)",
    3: "cross_pan_head_machine_screw (十字盘头机螺钉)",
    4: "hex_bolt (外六角螺栓)",
    5: "nut (螺母)",
    6: "socket_pan_head_bolt (内六角盘头螺栓)",
    7: "spring_washer (弹簧垫圈)",
    8: "step_bolt (阶梯螺栓)",
    9: "washer (平垫圈)"
}


class SharedData:
    def __init__(self):
        self.frame = None
        self.frame_id = 0
        self.frame_time = 0.0
        self.tracked_objects = []
        self.running = True
        self.ai_error = ""


data_bus = SharedData()
DB_CACHE = {}
DYNAMIC_TEMPLATES = []
hCam = None

COLORS = [
    (0, 50, 255), (255, 150, 0), (0, 255, 255), (255, 0, 255),
    (0, 165, 255), (255, 255, 0), (0, 255, 0), (150, 50, 200)
]
current_bayer_idx = 0
bayer_formats = [
    ("BayerBG", cv2.COLOR_BayerBG2BGR), ("BayerRG", cv2.COLOR_BayerRG2BGR),
    ("BayerGB", cv2.COLOR_BayerGB2BGR), ("BayerGR", cv2.COLOR_BayerGR2BGR)
]


def extract_features(image_crop):
    """提取物体的 HSV 颜色与 LBP 纹理特征，用于未知零件的记忆跟踪"""
    if image_crop.size == 0: return None
    hsv = cv2.cvtColor(image_crop, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    crop_w, crop_h = int(w * 0.6), int(h * 0.6)
    if crop_w > 0 and crop_h > 0:
        cx, cy = w // 2, h // 2
        x1 = max(0, cx - crop_w // 2)
        y1 = max(0, cy - crop_h // 2)
        x2 = min(w, cx + crop_w // 2)
        y2 = min(h, cy + crop_h // 2)
        core_img = hsv[y1:y2, x1:x2]
    else:
        core_img = hsv

    hist_color = cv2.calcHist([core_img], [0, 1], None, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hist_color, hist_color, 0, 1, cv2.NORM_MINMAX)
    hist_color = hist_color.flatten()

    gray = cv2.cvtColor(image_crop, cv2.COLOR_BGR2GRAY)
    lbp = np.zeros_like(gray)
    for i in range(1, gray.shape[0] - 1):
        for j in range(1, gray.shape[1] - 1):
            center = gray[i, j]
            code = 0
            code |= (gray[i - 1, j - 1] > center) << 7
            code |= (gray[i - 1, j] > center) << 6
            code |= (gray[i - 1, j + 1] > center) << 5
            code |= (gray[i, j + 1] > center) << 4
            code |= (gray[i + 1, j + 1] > center) << 3
            code |= (gray[i + 1, j] > center) << 2
            code |= (gray[i + 1, j - 1] > center) << 1
            code |= (gray[i, j - 1] > center) << 0
            lbp[i, j] = code

    hist_lbp = cv2.calcHist([lbp], [0], None, [256], [0, 256])
    cv2.normalize(hist_lbp, hist_lbp, 0, 1, cv2.NORM_MINMAX)
    hist_lbp = hist_lbp.flatten()
    return np.concatenate([hist_color, hist_lbp])


def compute_iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0: return 0.0
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)


def compute_iocv(box_cv, box_yolo):
    """计算传统视觉框与YOLO框的重合度，用于判定视觉孤岛"""
    xA, yA = max(box_cv[0], box_yolo[0]), max(box_cv[1], box_yolo[1])
    xB, yB = min(box_cv[2], box_yolo[2]), min(box_cv[3], box_yolo[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0: return 0.0
    box_cv_Area = (box_cv[2] - box_cv[0]) * (box_cv[3] - box_cv[1])
    if box_cv_Area == 0: return 0.0
    return interArea / float(box_cv_Area)


class IoUTracker:
    def __init__(self):
        self.next_id = 1
        self.objects = {}

    def register(self, det, frame_time):
        cls_id = det[4]
        obj = {
            'bbox': list(det[:4]),
            'votes': [(cls_id, det[5])],
            'age': 1,
            'is_locked': False,
            'confirmed_cls': None,
            'pending_db_action': None,
            'disappeared': 0,
            'burst_count': 0,
            'cls_history': [],
            'vx': 0.0,
            'vy': 0.0,
            'last_capture_time': frame_time
        }
        if cls_id == -2:
            obj['is_locked'] = False
            obj['confirmed_cls'] = -2
        self.objects[self.next_id] = obj
        self.next_id += 1

    def update(self, detections, frame_w, frame_time):
        input_bboxes = [det[:4] for det in detections]
        max_disp = int(CONFIG['TRACKER_MAX_DISAPPEAR'])

        if len(input_bboxes) == 0:
            for oid in list(self.objects.keys()):
                self.objects[oid]['disappeared'] += 1
                if self.objects[oid]['disappeared'] >= max_disp * 3:
                    del self.objects[oid]
            return self.objects

        if not self.objects:
            for det in detections:
                if det[0] > CONFIG['TRACKER_REG_LINE_X']:
                    self.register(det, frame_time)
            return self.objects

        obj_ids = list(self.objects.keys())
        obj_bboxes = [self.objects[oid]['bbox'] for oid in obj_ids]
        iou_matrix = np.zeros((len(obj_ids), len(input_bboxes)))

        for i, obox in enumerate(obj_bboxes):
            for j, ibox in enumerate(input_bboxes):
                iou_matrix[i, j] = compute_iou(obox, ibox)

        used_rows, used_cols = set(), set()
        for _ in range(min(iou_matrix.shape[0], iou_matrix.shape[1])):
            if np.max(iou_matrix) < CONFIG['TRACKER_IOU_THRESH']: break
            r, c = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
            oid = obj_ids[r]
            obj = self.objects[oid]
            det = detections[c]
            cls_id, conf = det[4], det[5]

            dt = frame_time - obj.get('last_capture_time', frame_time)
            if 0 < dt < 1.0:
                new_cx, old_cx = (det[0] + det[2]) / 2.0, (obj['bbox'][0] + obj['bbox'][2]) / 2.0
                new_cy, old_cy = (det[1] + det[3]) / 2.0, (obj['bbox'][1] + obj['bbox'][3]) / 2.0
                inst_vx, inst_vy = (new_cx - old_cx) / dt, (new_cy - old_cy) / dt
                if obj.get('vx', 0.0) == 0.0:
                    obj['vx'], obj['vy'] = inst_vx, inst_vy
                else:
                    obj['vx'] = 0.6 * obj['vx'] + 0.4 * inst_vx
                    obj['vy'] = 0.6 * obj['vy'] + 0.4 * inst_vy

            obj['bbox'] = list(det[:4])
            obj['disappeared'] = 0
            obj['age'] += 1
            obj['last_capture_time'] = frame_time
            obj['cls_history'].append((cls_id, conf))
            if len(obj['cls_history']) > 8:
                obj['cls_history'].pop(0)

            if not obj['is_locked']:
                obj['votes'].append((cls_id, conf))

            used_rows.add(r);
            used_cols.add(c)
            iou_matrix[r, :] = -1;
            iou_matrix[:, c] = -1

        for i, oid in enumerate(obj_ids):
            if i not in used_rows:
                obj = self.objects[oid]
                obj['disappeared'] += 1
                if obj['bbox'][2] < CONFIG['TRACKER_KILL_LINE_X'] or obj['disappeared'] >= max_disp * 3:
                    del self.objects[oid]

        for j in range(len(input_bboxes)):
            if j not in used_cols and detections[j][0] > CONFIG['TRACKER_REG_LINE_X']:
                self.register(detections[j], frame_time)

        vote_frames = int(CONFIG['TRACKER_VOTE_FRAMES'])
        for obj in self.objects.values():
            obj['pending_db_action'] = None
            if not obj['is_locked'] and obj['age'] >= vote_frames:
                obj['is_locked'] = True
                score_dict = {}
                for cls_id, conf in obj['votes']:
                    score_dict[cls_id] = score_dict.get(cls_id, 0.0) + conf
                best_cls = max(score_dict, key=score_dict.get)
                obj['confirmed_cls'] = best_cls

                if best_cls == -1:
                    obj['pending_db_action'] = ('register_and_reject', list(obj['bbox']))
                elif best_cls >= 9000:
                    obj['pending_db_action'] = ('recognize_dynamic', best_cls)
                elif best_cls in CONFIG['IGNORE_CLASSES']:
                    obj['pending_db_action'] = ('ignore', best_cls)
                elif best_cls == -2:
                    obj['pending_db_action'] = None
                else:
                    obj['pending_db_action'] = ('decrement', best_cls)

        for obj in self.objects.values():
            if obj['is_locked'] and obj['confirmed_cls'] == -2:
                history_cls = [c for c, _ in obj['cls_history']]
                if len(history_cls) >= 8 and history_cls.count(-2) >= 8 * 0.7:
                    existing_ids = [int(k) for k in DB_CACHE.keys() if str(k).isdigit() and int(k) >= 9000]
                    dyn_ids = [int(t['id']) for t in DYNAMIC_TEMPLATES]
                    all_ids = existing_ids + dyn_ids
                    new_pseudo_id = max(all_ids) + 1 if all_ids else 9000
                    obj['confirmed_cls'] = new_pseudo_id
                    obj['pending_db_action'] = ('register_and_reject', list(obj['bbox']))

        return self.objects


def init_database_cache():
    global DB_CACHE
    try:
        if os.path.exists(DB_PATH):
            conn = sqlite3.connect(DB_PATH, timeout=10.0)
            cursor = conn.cursor()
            cursor.execute('''CREATE TABLE IF NOT EXISTS parts_info
                              (
                                  cls_id
                                  INTEGER
                                  PRIMARY
                                  KEY,
                                  part_name
                                  TEXT,
                                  material
                                  TEXT,
                                  stock
                                  INTEGER
                              )''')

            cursor.execute("SELECT count(*) FROM parts_info")
            if cursor.fetchone()[0] == 0:
                for i in range(10):
                    name = CUSTOM_NAMES.get(i, f"Class_{i}")
                    cursor.execute(
                        "INSERT INTO parts_info (cls_id, part_name, material, stock) VALUES (?, ?, '标准件', 0)",
                        (i, name))
                conn.commit()

            cursor.execute("SELECT cls_id, part_name, material, stock FROM parts_info")
            for row in cursor.fetchall():
                DB_CACHE[row[0]] = {'name': row[1], 'mat': row[2], 'stock': row[3]}
            conn.close()
    except Exception as e:
        print(f"数据库初始化错误: {e}")


def update_real_database(cls_id, delta, default_name=None):
    global DB_CACHE
    if default_name is None:
        default_name = CUSTOM_NAMES.get(cls_id, f"零件ID_{cls_id}")
    try:
        conn = sqlite3.connect(DB_PATH, timeout=10.0)
        cursor = conn.cursor()
        cursor.execute("SELECT stock FROM parts_info WHERE cls_id = ?", (cls_id,))
        if cursor.fetchone() is None:
            cursor.execute("INSERT INTO parts_info (cls_id, part_name, material, stock) VALUES (?, ?, ?, ?)",
                           (cls_id, default_name, "混合架构拦截件", 0))
            DB_CACHE[cls_id] = {'name': default_name, 'mat': '混合架构拦截件', 'stock': 0}

        cursor.execute("UPDATE parts_info SET stock = stock + ? WHERE cls_id = ?", (delta, cls_id))
        if cls_id in DB_CACHE: DB_CACHE[cls_id]['stock'] += delta
        conn.commit();
        conn.close()
    except Exception:
        pass


# ==========================================
# 混合双流 AI 推理线程
# ==========================================
def ai_thread(frame_w, frame_h):
    tracker = IoUTracker()
    last_id = -1

    backSub = cv2.createBackgroundSubtractorMOG2(history=int(CONFIG['MOG2_HISTORY']),
                                                 varThreshold=CONFIG['MOG2_VAR_THRESH'], detectShadows=True)

    while data_bus.running:
        try:
            if data_bus.frame is None or data_bus.frame_id <= last_id:
                time.sleep(0.005)
                continue

            last_id = data_bus.frame_id
            frame_for_ai = data_bus.frame.copy()
            current_frame_time = data_bus.frame_time

            # --- 1. MOG2 物理轮廓探测分支 (解除圆度等形状限制) ---
            backSub.setHistory(int(CONFIG['MOG2_HISTORY']))
            backSub.setVarThreshold(CONFIG['MOG2_VAR_THRESH'])

            small_frame = cv2.resize(frame_for_ai, (frame_w // 4, frame_h // 4))
            fgMask = backSub.apply(small_frame)
            _, fgMask = cv2.threshold(fgMask, 200, 255, cv2.THRESH_BINARY)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_OPEN, kernel)
            kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_CLOSE, kernel2)
            contours, _ = cv2.findContours(fgMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            cv_boxes = []
            for cnt in contours:
                cnt_large = (cnt * 4).astype(np.int32)
                x, y, w, h = cv2.boundingRect(cnt_large)
                area = w * h

                # 仅保留面积与极端长宽比过滤，确保大尺寸及长条形异物均能被检出
                if area < CONFIG['CV_AREA_MIN'] or area > CONFIG['CV_AREA_MAX']: continue
                aspect_ratio = float(w) / h if h > 0 else 0
                if aspect_ratio < 0.15 or aspect_ratio > 6.0: continue

                cv_boxes.append([x, y, x + w, y + h])

            # --- 2. YOLO 深度特征分类分支 (严格筛选) ---
            res = model.predict(source=frame_for_ai, imgsz=int(CONFIG['YOLO_IMGSZ']),
                                conf=CONFIG['YOLO_CONF_THRESH'], iou=CONFIG['YOLO_IOU_THRESH'], verbose=False)

            dets = []
            if res and len(res[0].boxes) > 0:
                for b in res[0].boxes:
                    conf = float(b.conf[0])
                    cls_id = int(b.cls[0])

                    # 仅接受确信的 10 个标准件
                    if cls_id < 0 or cls_id >= 10: continue

                    xy = b.xyxy[0].cpu().numpy().astype(int)
                    x1, y1, x2, y2 = xy[0], xy[1], xy[2], xy[3]

                    if cls_id == int(CONFIG['WASHER_CLS_ID']):
                        if conf < CONFIG['WASHER_MIN_CONF']: continue
                        w_box = x2 - x1
                        h_box = y2 - y1
                        aspect = float(w_box) / h_box if h_box > 0 else 0
                        if aspect < CONFIG['WASHER_AR_MIN'] or aspect > CONFIG['WASHER_AR_MAX']: continue

                    dets.append((max(0, x1), y1, min(x2, frame_w + 50), y2, cls_id, conf, None))

            # --- 3. 视觉孤岛融合与动态模板匹配 ---
            for cv_b in cv_boxes:
                is_unknown = True
                for y_b in dets:
                    pad_expand = 20
                    yolo_expanded = [y_b[0] - pad_expand, y_b[1] - pad_expand, y_b[2] + pad_expand, y_b[3] + pad_expand]
                    if compute_iocv(cv_b, yolo_expanded) > 0.20:
                        is_unknown = False
                        break

                if is_unknown:
                    crop = frame_for_ai[cv_b[1]:cv_b[3], cv_b[0]:cv_b[2]]
                    if crop.size == 0: continue
                    features = extract_features(crop)
                    if features is None: continue

                    matched_id = -1
                    best_score = 0
                    for template in DYNAMIC_TEMPLATES:
                        score = cv2.compareHist(features, template['features'], cv2.HISTCMP_CORREL)
                        if score > CONFIG['TEMPLATE_MATCH_THRESH'] and score > best_score:
                            best_score = score
                            matched_id = template['id']

                    pseudo_id = -2 if matched_id == -1 else matched_id
                    dets.append((cv_b[0], cv_b[1], cv_b[2], cv_b[3], pseudo_id, 1.0, None))

            objs = tracker.update(dets, frame_w, current_frame_time)

            # --- 4. 状态机与物理数据库交互 ---
            for oid, od in objs.items():
                act = od['pending_db_action']

                if od['is_locked'] and od['confirmed_cls'] >= 9000:
                    if od['burst_count'] < 20:
                        x1, y1, x2, y2 = [int(v) for v in od['bbox']]
                        pad = 15
                        h_img, w_img, _ = frame_for_ai.shape
                        crop_x1 = max(0, x1 - pad)
                        crop_y1 = max(0, y1 - pad)
                        crop_x2 = min(w_img, x2 + pad)
                        crop_y2 = min(h_img, y2 + pad)
                        cropped_part = frame_for_ai[crop_y1:crop_y2, crop_x1:crop_x2]
                        if cropped_part.size > 0:
                            folder_path = os.path.join(DATASET_DIR, f"New_Part_{od['confirmed_cls']}")
                            os.makedirs(folder_path, exist_ok=True)
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
                            filepath = os.path.join(folder_path, f"capture_{timestamp}.jpg")
                            cv2.imwrite(filepath, cropped_part)
                        od['burst_count'] += 1

                if act:
                    if act[0] == 'decrement':
                        update_real_database(act[1], -1)
                        if act[1] in DB_CACHE: DB_CACHE[act[1]]['stock'] -= 1
                    elif act[0] == 'register_and_reject':
                        x1, y1, x2, y2 = [int(v) for v in act[1]]
                        crop = frame_for_ai[
                            max(0, y1 - 10):min(frame_h, y2 + 10), max(0, x1 - 10):min(frame_w, x2 + 10)]
                        if crop.size > 0:
                            features = extract_features(crop)
                            if features is not None:
                                part_name = f"New_Part_{od['confirmed_cls']}"
                                DYNAMIC_TEMPLATES.append(
                                    {'id': od['confirmed_cls'], 'features': features, 'name': part_name})
                        try:
                            conn = sqlite3.connect(DB_PATH, timeout=10.0)
                            cursor = conn.cursor()
                            cursor.execute("SELECT count(*) FROM parts_info WHERE cls_id = ?", (od['confirmed_cls'],))
                            if cursor.fetchone()[0] == 0:
                                cursor.execute(
                                    "INSERT INTO parts_info (cls_id, part_name, material, stock) VALUES (?, ?, ?, ?)",
                                    (od['confirmed_cls'], part_name, "特征建档剔除", 0))
                            conn.commit()
                            conn.close()
                        except:
                            pass
                        if od['confirmed_cls'] not in DB_CACHE:
                            DB_CACHE[od['confirmed_cls']] = {'name': part_name, 'mat': "特征建档剔除", 'stock': 0}
                        update_real_database(od['confirmed_cls'], -1)
                        DB_CACHE[od['confirmed_cls']]['stock'] -= 1
                    elif act[0] == 'recognize_dynamic':
                        update_real_database(act[1], -1)
                        if act[1] in DB_CACHE: DB_CACHE[act[1]]['stock'] -= 1
                    elif act[0] == 'switch':
                        old_cls, new_cls = act[1], act[2]
                        update_real_database(old_cls, +1)
                        if old_cls in DB_CACHE: DB_CACHE[old_cls]['stock'] += 1
                        update_real_database(new_cls, -1)
                        if new_cls in DB_CACHE: DB_CACHE[new_cls]['stock'] -= 1

            data_bus.tracked_objects = list(objs.items())
            data_bus.ai_error = ""

        except Exception as e:
            err_msg = str(e)
            data_bus.ai_error = err_msg
            print(f"推理引擎异常: {err_msg}")
            traceback.print_exc()
            time.sleep(1)


class MV_IMAGE_INFO(ctypes.Structure):
    _fields_ = [("nTimeStamp", ctypes.c_uint64), ("nBlockId", ctypes.c_uint16),
                ("pImageBuffer", ctypes.POINTER(ctypes.c_uint8)),
                ("nImageSizeAcq", ctypes.c_uint32), ("nMissingPackets", ctypes.c_uint8),
                ("nPixelType", ctypes.c_uint64),
                ("nSizeX", ctypes.c_uint32), ("nSizeY", ctypes.c_uint32), ("nOffsetX", ctypes.c_uint32),
                ("nOffsetY", ctypes.c_uint32)]


MVStreamCB = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.POINTER(MV_IMAGE_INFO), ctypes.c_void_p)


def stream_callback_func(pInfo, nUserVal):
    global current_bayer_idx
    try:
        info = pInfo.contents
        if not info.pImageBuffer: return 0
        w, h = info.nSizeX, info.nSizeY
        buf = ctypes.cast(info.pImageBuffer, ctypes.POINTER(ctypes.c_uint8 * (w * h)))
        raw_img = np.ndarray((h, w), dtype=np.uint8, buffer=buf.contents)
        data_bus.frame = cv2.cvtColor(raw_img, bayer_formats[current_bayer_idx][1])
        data_bus.frame_time = time.time()
        data_bus.frame_id += 1
    except Exception:
        pass
    return 0


global_stream_callback = MVStreamCB(stream_callback_func)
mv = None

try:
    _dll_path = os.path.join(BASE_DIR, "MVGigE.dll")
    mv = ctypes.windll.LoadLibrary(_dll_path if os.path.exists(_dll_path) else "MVGigE.dll")
    mv.MVInitLib.restype = ctypes.c_int
    mv.MVUpdateCameraList.restype = ctypes.c_int
    mv.MVOpenCamByIndex.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
    mv.MVGetWidth.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    mv.MVGetHeight.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    mv.MVStartGrab.argtypes = [ctypes.c_void_p, MVStreamCB, ctypes.c_void_p]
    mv.MVStartGrab.restype = ctypes.c_int
    mv.MVStopGrab.argtypes = [ctypes.c_void_p]
    mv.MVStopGrab.restype = ctypes.c_int
    mv.MVCloseCam.argtypes = [ctypes.c_void_p]
    mv.MVTerminateLib.restype = ctypes.c_int
    if hasattr(mv, 'MVSetExposureTime'): mv.MVSetExposureTime.argtypes = [ctypes.c_void_p,
                                                                          ctypes.c_double]; mv.MVSetExposureTime.restype = ctypes.c_int
    if hasattr(mv, 'MVSetGain'):
        mv.MVSetGain.argtypes = [ctypes.c_void_p, ctypes.c_double]; mv.MVSetGain.restype = ctypes.c_int
    elif hasattr(mv, 'MVSetAnalogGain'):
        mv.MVSetAnalogGain.argtypes = [ctypes.c_void_p, ctypes.c_double]; mv.MVSetAnalogGain.restype = ctypes.c_int
except Exception:
    pass


# ==========================================
# 用户界面与控制面板
# ==========================================
class IndustrialUI:
    def __init__(self, root):
        self.root = root
        self.root.title("智能视觉识别与混合双流联调系统")
        self.root.geometry("1300x800")
        style = ttk.Style()
        style.theme_use('clam')

        def fixed_map(option):
            return [elm for elm in style.map('Treeview', query_opt=option) if elm[:2] != ('!disabled', '!selected')]

        style.map('Treeview', foreground=fixed_map('foreground'), background=fixed_map('background'))
        style.configure("Treeview", rowheight=30, font=("微软雅黑", 10))
        style.configure("Treeview.Heading", font=("微软雅黑", 11, "bold"))

        self.left_frame = tk.Frame(root, bg="black")
        self.left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.right_frame = tk.Frame(root, bg="white", width=480, padx=10)
        self.right_frame.pack_propagate(False)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.Y)
        self.video_label = tk.Label(self.left_frame, bg="black")
        self.video_label.pack(fill=tk.BOTH, expand=True)
        tk.Label(self.right_frame, text="数字孪生跟踪日志 (双击行修改)", font=("微软雅黑", 14, "bold"),
                 bg="white").pack(pady=(10, 5))

        self.paned_window = ttk.PanedWindow(self.right_frame, orient=tk.VERTICAL)
        self.paned_window.pack(fill=tk.BOTH, expand=True, pady=5)
        tree_frame = tk.Frame(self.paned_window, bg="white")
        columns = ("S", "N", "M", "K")
        self.tree = ttk.Treeview(tree_frame, columns=columns, show="headings", height=8)
        for c, h, w in zip(columns, ("状态", "零件名称", "材质", "库存"), (80, 160, 100, 70)):
            self.tree.heading(c, text=h);
            self.tree.column(c, width=w, anchor=tk.CENTER)
        scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.bind("<Double-1>", self.on_tree_double_click)
        self.paned_window.add(tree_frame, weight=1)

        self.notebook = ttk.Notebook(self.paned_window)
        self.paned_window.add(self.notebook, weight=2)

        self.tab_cam = tk.Frame(self.notebook, bg="white")
        self.notebook.add(self.tab_cam, text="📷 硬件控制")
        self.exp_label_var = tk.StringVar(value="曝光时间 (Exposure): 10000 μs")
        self.gain_label_var = tk.StringVar(value="模拟增益 (Gain): 1.50")
        self.exp_var = tk.DoubleVar()
        self.gain_var = tk.DoubleVar()
        tk.Label(self.tab_cam, textvariable=self.exp_label_var, bg="white", font=("微软雅黑", 9)).pack(anchor="w",
                                                                                                       padx=10,
                                                                                                       pady=(10, 0))
        self.exp_scale = ttk.Scale(self.tab_cam, from_=0.0, to=1.0, orient="horizontal", variable=self.exp_var,
                                   command=self.update_camera_params)
        self.exp_scale.set(0.588)
        self.exp_scale.pack(fill=tk.X, padx=10)
        tk.Label(self.tab_cam, textvariable=self.gain_label_var, bg="white", font=("微软雅黑", 9)).pack(anchor="w",
                                                                                                        padx=10,
                                                                                                        pady=(10, 0))
        self.gain_scale = ttk.Scale(self.tab_cam, from_=0.0, to=1.0, orient="horizontal", variable=self.gain_var,
                                    command=self.update_camera_params)
        self.gain_scale.set(0.176)
        self.gain_scale.pack(fill=tk.X, padx=10, pady=(0, 10))

        self.tab_algo = tk.Frame(self.notebook, bg="white")
        self.notebook.add(self.tab_algo, text="⚙️ 混合架构调优")
        algo_canvas = tk.Canvas(self.tab_algo, bg="white", highlightthickness=0)
        algo_scrollbar = ttk.Scrollbar(self.tab_algo, orient="vertical", command=algo_canvas.yview)
        self.scrollable_frame = tk.Frame(algo_canvas, bg="white")
        self.scrollable_frame.bind("<Configure>", lambda e: algo_canvas.configure(scrollregion=algo_canvas.bbox("all")))
        algo_canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        algo_canvas.configure(yscrollcommand=algo_scrollbar.set)
        algo_canvas.pack(side="left", fill="both", expand=True)
        algo_scrollbar.pack(side="right", fill="y")
        self.param_vars = {}
        row_idx = 0

        def add_param(key, label_text):
            nonlocal row_idx
            tk.Label(self.scrollable_frame, text=f"{label_text}", bg="white", font=("微软雅黑", 9)).grid(row=row_idx,
                                                                                                         column=0,
                                                                                                         sticky="w",
                                                                                                         padx=10,
                                                                                                         pady=2)
            var = tk.StringVar(value=str(CONFIG[key]))
            self.param_vars[key] = var
            tk.Entry(self.scrollable_frame, textvariable=var, width=8, font=("Consolas", 10)).grid(row=row_idx,
                                                                                                   column=1, sticky="e",
                                                                                                   padx=10, pady=2)
            row_idx += 1

        add_param('YOLO_CONF_THRESH', "已知件分类置信度 (0.40)")
        add_param('YOLO_IOU_THRESH', "YOLO NMS IoU阈值 (0.55)")
        add_param('MOG2_HISTORY', "物理异常探测帧数 (500)")
        add_param('MOG2_VAR_THRESH', "异常探测灵敏度 (36.0)")
        add_param('TRACKER_REG_LINE_X', "免检注册线 X (150)")
        add_param('TRACKER_KILL_LINE_X', "秒杀销毁线 X (30)")
        add_param('TRACKER_MAX_DISAPPEAR', "目标瞬间销毁容忍 (2)")
        add_param('TRACKER_IOU_THRESH', "帧间追踪 IoU 阈值 (0.25)")
        add_param('TRACKER_VOTE_FRAMES', "确认目标所需帧数 (3)")
        add_param('WASHER_CLS_ID', "垫圈类别对齐 ID (9)")
        add_param('WASHER_MIN_CONF', "垫圈防呆极高置信度 (0.50)")
        add_param('WASHER_AR_MIN', "垫圈最小长宽比 (0.82)")
        add_param('WASHER_AR_MAX', "垫圈最大长宽比 (1.22)")
        add_param('CV_AREA_MIN', "全局最小面积限制 (1000)")
        add_param('CV_AREA_MAX', "全局最大面积限制 (40w)")
        add_param('TEMPLATE_MATCH_THRESH', "特征匹配相似度阈值 (0.65)")

        self.show_lines_var = tk.BooleanVar(value=True)
        tk.Checkbutton(self.scrollable_frame, text="在监控画面中显示物理结界线", variable=self.show_lines_var,
                       bg="white", font=("微软雅黑", 9, "bold"), fg="#D2691E").grid(row=row_idx, column=0, columnspan=2,
                                                                                    sticky="w", padx=10, pady=10)
        row_idx += 1

        def apply_params():
            success_count = 0
            for k, v_str in self.param_vars.items():
                try:
                    CONFIG[k] = float(v_str.get())
                    success_count += 1
                except ValueError:
                    pass
            messagebox.showinfo("更新成功", f"成功应用了 {success_count} 项融合参数。")

        tk.Button(self.scrollable_frame, text="💾 保存并更新参数", command=apply_params, bg="#4CAF50", fg="white",
                  font=("微软雅黑", 10, "bold")).grid(row=row_idx, column=0, columnspan=2, pady=10, ipadx=40)

        font_paths = ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc",
                      "msyh.ttc"]
        self.pil_font = self.pil_font_small = self.pil_font_fps = None
        for fp in font_paths:
            try:
                self.pil_font = ImageFont.truetype(fp, 20)
                self.pil_font_small = ImageFont.truetype(fp, 14)
                self.pil_font_fps = ImageFont.truetype(fp, 36)
                break
            except:
                pass
        if not self.pil_font: self.pil_font = self.pil_font_small = self.pil_font_fps = ImageFont.load_default()

        self.load_ui_data()
        self.last_drawn_id = -1
        self.last_time = time.time()
        self.update_loop()
        self.root.bind("<Key-c>", lambda e: self.change_color_mode())
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def update_camera_params(self, event=None):
        global hCam
        real_exp = 1000.0 * (50000.0 / 1000.0) ** self.exp_var.get()
        real_gain = 1.0 * (10.0 / 1.0) ** self.gain_var.get()
        self.exp_label_var.set(f"曝光时间 (Exposure): {int(real_exp)} μs")
        self.gain_label_var.set(f"模拟增益 (Gain): {real_gain:.2f}")
        if hCam is not None:
            try:
                if hasattr(mv, 'MVSetExposureTime'): mv.MVSetExposureTime(hCam, ctypes.c_double(real_exp))
                if hasattr(mv, 'MVSetGain'):
                    mv.MVSetGain(hCam, ctypes.c_double(real_gain))
                elif hasattr(mv, 'MVSetAnalogGain'):
                    mv.MVSetAnalogGain(hCam, ctypes.c_double(real_gain))
            except:
                pass

    def on_tree_double_click(self, event):
        selected_item = self.tree.selection()
        if not selected_item: return
        iid = selected_item[0]
        if iid == "unknown_alert": return
        cid = int(iid)
        if cid not in DB_CACHE: return
        edit_win = tk.Toplevel(self.root)
        edit_win.title(f"编辑零件信息 (ID: {cid})")
        edit_win.geometry("300x260")
        edit_win.grab_set()
        tk.Label(edit_win, text="零件名称:", font=("微软雅黑", 10)).pack(pady=(15, 5))
        name_var = tk.StringVar(value=DB_CACHE[cid]['name'])
        tk.Entry(edit_win, textvariable=name_var, font=("微软雅黑", 10), width=25).pack()
        tk.Label(edit_win, text="材质:", font=("微软雅黑", 10)).pack(pady=5)
        mat_var = tk.StringVar(value=DB_CACHE[cid]['mat'])
        tk.Entry(edit_win, textvariable=mat_var, font=("微软雅黑", 10), width=25).pack()
        tk.Label(edit_win, text="实时库存修正:", font=("微软雅黑", 10)).pack(pady=5)
        stock_var = tk.IntVar(value=DB_CACHE[cid]['stock'])
        tk.Entry(edit_win, textvariable=stock_var, font=("微软雅黑", 10), width=25).pack()

        def save_changes():
            try:
                conn = sqlite3.connect(DB_PATH, timeout=10.0)
                cursor = conn.cursor()
                cursor.execute("UPDATE parts_info SET part_name=?, material=?, stock=? WHERE cls_id=?",
                               (name_var.get(), mat_var.get(), int(stock_var.get()), cid))
                conn.commit();
                conn.close()
                DB_CACHE[cid]['name'] = name_var.get()
                DB_CACHE[cid]['mat'] = mat_var.get()
                DB_CACHE[cid]['stock'] = int(stock_var.get())
                for template in DYNAMIC_TEMPLATES:
                    if template['id'] == cid:
                        template['name'] = name_var.get()
                        break
            except:
                pass
            edit_win.destroy()

        tk.Button(edit_win, text="💾 保存并应用", command=save_changes, bg="#4CAF50", fg="white",
                  font=("微软雅黑", 11)).pack(pady=20)

    def change_color_mode(self):
        global current_bayer_idx
        current_bayer_idx = (current_bayer_idx + 1) % len(bayer_formats)

    def load_ui_data(self):
        for iid in self.tree.get_children(): self.tree.delete(iid)
        for cid, data in sorted(DB_CACHE.items()):
            if cid in CONFIG['IGNORE_CLASSES']: continue
            b, g, r = COLORS[cid % len(COLORS)]
            self.tree.tag_configure(f"c{cid}", foreground=f"#{r:02x}{g:02x}{b:02x}", font=("微软雅黑", 10, "bold"))
            self.tree.insert("", tk.END, iid=str(cid), values=("-", data['name'], data['mat'], data['stock']))
        self.tree.tag_configure("alert", foreground="#FF0000", font=("微软雅黑", 11, "bold"))
        self.tree.tag_configure("dynamic", foreground="#FF8C00", font=("微软雅黑", 10, "bold"))
        self.tree.tag_configure("default", foreground="#888888", font=("微软雅黑", 10))

    def update_loop(self):
        try:
            if data_bus.frame is not None and getattr(self, 'last_drawn_id', -1) != data_bus.frame_id:
                self.last_drawn_id = data_bus.frame_id
                curr_time = time.time()
                fps = 1.0 / (curr_time - self.last_time) if curr_time != self.last_time else 30.0
                self.last_time = curr_time
                w_win, h_win = self.left_frame.winfo_width(), self.left_frame.winfo_height()

                if w_win > 10 and h_win > 10:
                    frame_h, frame_w = data_bus.frame.shape[:2]
                    img_ratio = frame_w / frame_h
                    win_ratio = w_win / h_win
                    if win_ratio > img_ratio:
                        new_h = max(10, h_win)
                        new_w = max(10, int(new_h * img_ratio))
                    else:
                        new_w = max(10, w_win)
                        new_h = max(10, int(new_w / img_ratio))

                    resized_frame = cv2.resize(data_bus.frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                    scale_x = new_w / frame_w
                    scale_y = new_h / frame_h

                    pil_img = Image.fromarray(cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB))
                    draw = ImageDraw.Draw(pil_img)
                    draw.text((20, 20), f"FPS: {fps:.1f}", font=self.pil_font_fps, fill=(0, 255, 0))

                    if getattr(self, 'show_lines_var', None) and self.show_lines_var.get():
                        reg_x = int(CONFIG['TRACKER_REG_LINE_X'] * scale_x)
                        kill_x = int(CONFIG['TRACKER_KILL_LINE_X'] * scale_x)
                        draw.line([(reg_x, 0), (reg_x, new_h)], fill=(0, 255, 0), width=3)
                        draw.line([(kill_x, 0), (kill_x, new_h)], fill=(255, 0, 0), width=3)

                    if data_bus.ai_error:
                        draw.text((20, 80), f"引擎状态: {data_bus.ai_error[:80]}", font=self.pil_font, fill=(255, 0, 0))

                    active_cids = set()
                    unknown_locked = False

                    for oid, od in data_bus.tracked_objects:
                        if od.get('disappeared', 0) > 3:
                            if od['is_locked'] and od['confirmed_cls'] < 9000 and od['confirmed_cls'] != -2:
                                active_cids.add(od['confirmed_cls'])
                            continue

                        dt = curr_time - od.get('last_capture_time', curr_time)
                        if dt < 0 or dt > 0.8: dt = 0
                        vx = od.get('vx', 0.0)
                        vy = od.get('vy', 0.0)
                        ext_x1 = od['bbox'][0] + vx * dt
                        ext_y1 = od['bbox'][1] + vy * dt
                        ext_x2 = od['bbox'][2] + vx * dt
                        ext_y2 = od['bbox'][3] + vy * dt
                        x1 = int(ext_x1 * scale_x)
                        y1 = int(ext_y1 * scale_y)
                        x2 = int(ext_x2 * scale_x)
                        y2 = int(ext_y2 * scale_y)

                        if not od['is_locked']:
                            draw.rectangle([x1, y1, x2, y2], outline=(150, 150, 150), width=2)
                            txt = f"Detecting {od['age']}/{int(CONFIG['TRACKER_VOTE_FRAMES'])}..."
                            bbox = draw.textbbox((0, 0), txt, font=self.pil_font_small)
                            draw.rectangle([x1, y1, x1 + (bbox[2] - bbox[0]) + 6, y1 + (bbox[3] - bbox[1]) + 6],
                                           fill=(150, 150, 150))
                            draw.text((x1 + 3, y1 + 3), txt, font=self.pil_font_small, fill=(255, 255, 255))
                        else:
                            cid = od['confirmed_cls']
                            if cid in CONFIG['IGNORE_CLASSES']:
                                draw.rectangle([x1, y1, x2, y2], outline=(100, 100, 100), width=2)
                            elif cid >= 9000 or cid == -2:
                                unknown_locked = True
                                draw.rectangle([x1, y1, x2, y2], outline=(255, 140, 0), width=3)
                                burst_pct = min(100, int(od.get('burst_count', 0) / 20 * 100))
                                name = f"New_Part_{cid}" if cid != -2 else "特征识别中..."
                                for t in DYNAMIC_TEMPLATES:
                                    if t['id'] == cid:
                                        name = t['name']
                                        break
                                txt = f"[#{oid}] {name} (采集中 {burst_pct}%)" if cid != -2 else f"[#{oid}] {name}"
                                bbox = draw.textbbox((0, 0), txt, font=self.pil_font)
                                text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                                draw.rectangle([x1, y1, x1 + text_w + 10, y1 + text_h + 10], fill=(255, 140, 0))
                                draw.text((x1 + 5, y1 + 5), txt, font=self.pil_font, fill=(255, 255, 255))
                            else:
                                active_cids.add(cid)
                                b, g, r = COLORS[cid % len(COLORS)]
                                draw.rectangle([x1, y1, x2, y2], outline=(r, g, b), width=3)
                                label_name_eng = CUSTOM_NAMES.get(cid, f"Class_{cid}")
                                txt = f"[#{oid}] {label_name_eng}"
                                bbox = draw.textbbox((0, 0), txt, font=self.pil_font)
                                text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                                draw.rectangle([x1, y1, x1 + text_w + 10, y1 + text_h + 10], fill=(r, g, b))
                                draw.text((x1 + 5, y1 + 5), txt, font=self.pil_font, fill=(255, 255, 255))

                    current_iids = set(self.tree.get_children())
                    for cid, data in DB_CACHE.items():
                        if cid in CONFIG['IGNORE_CLASSES']: continue
                        str_cid = str(cid)
                        if str_cid not in current_iids:
                            b, g, r = COLORS[cid % len(COLORS)]
                            self.tree.tag_configure(f"c{cid}", foreground=f"#{r:02x}{g:02x}{b:02x}",
                                                    font=("微软雅黑", 10, "bold"))
                            self.tree.insert("", tk.END, iid=str_cid,
                                             values=("-", data['name'], data['mat'], data['stock']))

                    has_unknown_row = False
                    for iid in list(self.tree.get_children()):
                        if iid == "unknown_alert":
                            has_unknown_row = True
                            if not unknown_locked: self.tree.delete(iid)
                            continue

                        cid = int(iid)
                        stock = DB_CACHE.get(cid, {}).get('stock', 0)
                        current_values = self.tree.item(iid, 'values')
                        str_stock = str(stock)

                        if cid in active_cids:
                            status = "● 剔除归档.." if cid >= 9000 else "● 已锁定"
                            if current_values[0] not in ["● 剔除归档..", "● 已锁定"] or current_values[1] != \
                                    DB_CACHE[cid]['name'] or current_values[2] != DB_CACHE[cid]['mat'] or str(
                                    current_values[3]) != str_stock:
                                self.tree.item(iid,
                                               values=(status, DB_CACHE[cid]['name'], DB_CACHE[cid]['mat'], str_stock),
                                               tags=(f"c{cid}",))
                        else:
                            if current_values[0] != "-" or current_values[1] != DB_CACHE[cid]['name'] or current_values[
                                2] != DB_CACHE[cid]['mat'] or str(current_values[3]) != str_stock:
                                self.tree.item(iid,
                                               values=("-", DB_CACHE[cid]['name'], DB_CACHE[cid]['mat'], str_stock),
                                               tags=("default",))

                    if unknown_locked and not has_unknown_row:
                        self.tree.insert("", 0, iid="unknown_alert",
                                         values=("● 特征建档", "发现异形件入侵", "双击修改", "自动建立数据集.."),
                                         tags=("dynamic",))

                    self.tk_img = ImageTk.PhotoImage(pil_img)
                    self.video_label.config(image=self.tk_img)
        except Exception as e:
            pass
        finally:
            self.root.after(30, self.update_loop)

    def on_closing(self, event=None):
        data_bus.running = False
        time.sleep(0.5)
        self.root.destroy()


if __name__ == '__main__':
    if model is None:
        print("无法启动: 请先将 world_industrial_cbam_baked.pt 放入 models/ 目录。")
        sys.exit(1)
    if mv is None:
        print("无法启动: 未找到 MVGigE.dll 工业相机驱动。")
        sys.exit(1)
    init_database_cache()
    if mv.MVInitLib() == 0:
        mv.MVUpdateCameraList()
        temp_cam = ctypes.c_void_p()
        if mv.MVOpenCamByIndex(0, ctypes.byref(temp_cam)) == 0:
            hCam = temp_cam
            w, h = ctypes.c_int(), ctypes.c_int()
            mv.MVGetWidth(hCam, ctypes.byref(w))
            mv.MVGetHeight(hCam, ctypes.byref(h))
            mv.MVStartGrab(hCam, global_stream_callback, 0)
            threading.Thread(target=ai_thread, args=(w.value, h.value), daemon=True).start()
            root = tk.Tk()
            app = IndustrialUI(root)
            root.mainloop()
            mv.MVStopGrab(hCam)
            mv.MVCloseCam(hCam)
        mv.MVTerminateLib()
