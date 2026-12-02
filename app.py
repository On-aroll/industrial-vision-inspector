import cv2
import ctypes
import numpy as np
import time
import torch
import threading
import sqlite3
import sys
import os
import re
from db_init import ensure_database

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
import traceback
import queue
from datetime import datetime
from collections import Counter
import ultralytics.utils.downloads
# ==========================================
# 强制设置为离线模式（防止网络请求）
# ==========================================
# 保存原始下载函数
original_attempt_download = ultralytics.utils.downloads.attempt_download_asset
# 定义补丁函数：直接返回本地文件路径（不进行任何网络请求）
def patched_attempt_download_asset(file, *args, **kwargs):
    return file
# 应用补丁
ultralytics.utils.downloads.attempt_download_asset = patched_attempt_download_asset
# 可选：同时禁用 get_github_assets 以避免其他意外网络调用
ultralytics.utils.downloads.get_github_assets = lambda *args, **kwargs: (None, [])
# 暴力禁用 urllib3 和 requests，防止任何网络请求
import urllib3
urllib3.disable_warnings()
import requests
original_get = requests.get
def fake_get(*args, **kwargs):
    raise Exception("Network disabled")
requests.get = fake_get
# 禁用 torch hub 下载
torch.hub._validate_not_a_forked_repo = lambda a, b, c: None
torch.hub.download_url_to_file = lambda *args, **kwargs: None
# 现在导入 ultralytics
from ultralytics import YOLO

import warnings
# 针对Windows 7的兼容性修复 - 保留OpenVINO但调整配置
import sys
if sys.platform == 'win32':
    import platform
    if platform.win32_ver()[0] == '7':

        # 在Windows 7上使用更保守的OpenVINO配置
        def patched_attempt_download_asset(file, *args, **kwargs):
            return file
        ultralytics.utils.downloads.attempt_download_asset = patched_attempt_download_asset
        # 禁用某些可能导致问题的OpenVINO优化
        import onnxruntime
        onnxruntime.set_default_logger_severity(3)  # 只显示错误信息
        # 恢复使用基于黑客补丁的禁用优化逻辑以防旧CPU崩坏（兼容并抑制错误）
        try:
            old_init = onnxruntime.SessionOptions.__init__
            def patched_opt_init(self, *a, **k):
                old_init(self, *a, **k)
                self.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
            onnxruntime.SessionOptions.__init__ = patched_opt_init
        except Exception:
            pass

# ==========================================
# 🌟 系统核心参数调优配置区 (动态字典)
# ==========================================
CONFIG = {
    'YOLO_CONF_THRESH': 0.45,  # 适当降低模型置信度，提升小零件检测率
    'YOLO_IOU_THRESH': 0.75,   # 适度放宽 NMS IoU，减少大/小零件间误合并
    'YOLO_AREA_MIN': 200,      # 降低最小检测面积，兼容更小零件
    'YOLO_IMGSZ': 640,         # 提升输入分辨率，更好识别小零件
    'POLYGON_MAX_VERTICES': 10,
    'TRACKER_REG_LINE_X': 150,
    'TRACKER_LOG_LINE_X': 150,  # 🌟 最终判定落盘线 X：改成150，截取最完整居中的缩略图
    'TRACKER_KILL_LINE_X': 30,
    'TRACKER_VOTE_FRAMES': 6,
    'TRACKER_MAX_DISAPPEAR': 45,
    'TRACKER_IOU_THRESH': 0.15,
    'RECLASSIFY_FRAMES': 8,
    'RECLASSIFY_RATIO': 2.0,
    'NUT_CLS_ID': 5, # 🌟 螺母类别ID
    'NUT_AR_MAX': 1.5, # 🌟 螺母允许的最大长宽比 (如果重叠物长宽比大于此值则取消判定为螺母)
    'NEW_PART_LABEL': 'NEW_part',
    'USE_MOBILE_SAM': 1,
    'MOBILE_SAM_MODEL_PATH': 'mobile_sam.pt',
    'MAX_PART_BRIGHTNESS': 190,  # 🌟 新增：最大平均亮度（超过此值如粉笔则被判定为未知零件）
    'UNKNOWN_CV_AREA_MIN': 1500,
    'CV_EDGE_THRESH': 30,
    'CV_CONTRAST_THRESH': 14,
    'CV_AREA_MIN': 1000,
    'CV_AREA_MAX': 50000,
    'MOG2_HISTORY': 500,
    'MOG2_VAR_THRESH': 36.0,
    'TEMPLATE_MATCH_THRESH': 0.65,
    # 新增CPU优化参数
    'CPU_THREADS': 4,  # CPU推理线程数
    'ENABLE_HALF_PRECISION': False,  # CPU上禁用半精度以避免NaN问题
    'MAX_DETECTIONS_PER_FRAME': 50,  # 每帧最大检测数量
    'MIN_CONFIDENCE_FOR_DISPLAY': 0.25,  # 显示检测框的最低置信度
    'BACKGROUND_THRESHOLD': 30,  # 背景过滤阈值
    'MAX_FPS': 30  # 限制最大帧率以降低CPU负载
}
DEFAULT_CONFIG = CONFIG.copy()
def coerce_config_value(key, raw_value):
    current_value = CONFIG.get(key)
    if isinstance(current_value, bool):
        return str(raw_value).strip().lower() in ("1", "true", "yes", "on")
    if isinstance(current_value, int) and not isinstance(current_value, bool):
        normalized = str(raw_value).strip().lower()
        if normalized in ("true", "yes", "on"):
            return 1
        if normalized in ("false", "no", "off"):
            return 0
        return int(float(raw_value))
    if isinstance(current_value, float):
        return float(raw_value)
    return raw_value
# --- 1. YOLO 深度学习推理参数 ---
YOLO_MODEL_PATH = ""
USE_GPU = True
# ==========================================
# 1. 环境初始化与目录配置
# ==========================================
torch.set_num_threads(4)
torch.set_grad_enabled(False)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'factory_data.db')
DATASET_DIR = os.path.join(BASE_DIR, '未识别零件抓取')
os.makedirs(DATASET_DIR, exist_ok=True)
# 🌟 全局异步落盘日志队列与历史图片目录
LOG_QUEUE = queue.Queue()
HISTORY_DIR = os.path.join(BASE_DIR, '检测日志')
os.makedirs(HISTORY_DIR, exist_ok=True)
# ==========================================
# 模型加载
# ==========================================
model = None
IGNORE_YOLO_CLASSES = [99, 100]
MOBILE_SAM_PREDICTOR = None
MOBILE_SAM_INITIALIZED = False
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
LAST_PSEUDO_TIME = 0.0
LAST_PSEUDO_ID = 11
BURST_COUNTS = {}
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
# ==========================================
# 2. 工具函数模块
# ==========================================
def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0: return 0.0
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-7)
    cxA, cyA = (boxA[0] + boxA[2]) / 2.0, (boxA[1] + boxA[3]) / 2.0
    cxB, cyB = (boxB[0] + boxB[2]) / 2.0, (boxB[1] + boxB[3]) / 2.0
    dist = ((cxA - cxB)**2 + (cyA - cyB)**2)**0.5
    # 结合几何中心距离惩罚：防止密集贴合相邻零件间的 IoU 被互相掠夺
    diag = ((boxA[2] - boxA[0])**2 + (boxA[3] - boxA[1])**2)**0.5 + 1e-7
    penalty = (dist / diag) ** 2
    return max(0.0, iou - penalty)
def get_new_part_label():
    label = str(CONFIG.get('NEW_PART_LABEL', 'NEW_part')).strip()
    return label or 'NEW_part'
def sanitize_path_component(text):
    safe_text = str(text).strip()
    for ch in '<>:"/\\|?*':
        safe_text = safe_text.replace(ch, '_')
    return safe_text or 'NEW_part'
def resolve_part_display_name(confirmed_cls, track_id=None):
    prefix = get_new_part_label()
    try:
        cls_id = int(confirmed_cls)
    except Exception:
        cls_id = None
    if cls_id is not None:
        cached = DB_CACHE.get(cls_id, {}).get('name', '')
        if cached:
            return str(cached).strip()
        for template in DYNAMIC_TEMPLATES:
            try:
                if int(template.get('id', -999999)) == cls_id:
                    template_name = str(template.get('name', '')).strip()
                    if template_name:
                        return template_name
            except Exception:
                continue
    if cls_id == -2:
        return "可疑物"
    if cls_id is not None and cls_id >= 11:
        return f"{prefix}_{cls_id}"
    return "可疑物" if cls_id == -2 else (f"Class_{cls_id}" if cls_id is not None else prefix)
def save_new_part_sample(frame_bgr, bbox, polygon, pseudo_id, track_id=None, display_name=None):
    label_name = display_name or resolve_part_display_name(pseudo_id, track_id)
    folder_name = sanitize_path_component(label_name)
    folder_path = os.path.join(DATASET_DIR, folder_name)
    os.makedirs(folder_path, exist_ok=True)
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame_bgr.shape[1], x2)
    y2 = min(frame_bgr.shape[0], y2)
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    if polygon is not None:
        try:
            poly = np.asarray(polygon, dtype=np.int32).copy()
            poly[:, 0] -= x1
            poly[:, 1] -= y1
            cv2.fillPoly(mask, [poly.reshape(-1, 1, 2)], 255)
        except Exception:
            mask[:, :] = 255
    else:
        mask[:, :] = 255
    masked_crop = cv2.bitwise_and(crop, crop, mask=mask)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:19]
    cv2.imwrite(os.path.join(folder_path, f'{timestamp}_orig.jpg'), crop)
    cv2.imwrite(os.path.join(folder_path, f'{timestamp}_mask.png'), mask)
    cv2.imwrite(os.path.join(folder_path, f'{timestamp}_cut.jpg'), masked_crop)
# ==========================================
# 3. 追踪器架构
# ==========================================
class IoUTracker:
    def __init__(self, vote_frames=None, max_disappeared=None,
                 iou_threshold=None, reclassify_frames=None,
                 reclassify_threshold=None):
        self.next_id = 1
        self.objects = {}
        self.vote_frames = int(CONFIG.get('TRACKER_VOTE_FRAMES', 6) if vote_frames is None else vote_frames)
        self.max_disappeared = int(CONFIG.get('TRACKER_MAX_DISAPPEAR', 5) if max_disappeared is None else max_disappeared)
        self.iou_threshold = float(CONFIG.get('TRACKER_IOU_THRESH', 0.25) if iou_threshold is None else iou_threshold)
        self.reclassify_frames = int(CONFIG.get('RECLASSIFY_FRAMES', 8) if reclassify_frames is None else reclassify_frames)
        self.reclassify_threshold = float(CONFIG.get('RECLASSIFY_RATIO', 2.0) if reclassify_threshold is None else reclassify_threshold)
        self.registration_line_x = int(CONFIG.get('TRACKER_REG_LINE_X', 150))
        self.kill_line_x = int(CONFIG.get('TRACKER_KILL_LINE_X', 30))
        # 新增检测参数
        self.conf_thresh = float(CONFIG.get('YOLO_CONF_THRESH', 0.45))
        self.iou_thresh = float(CONFIG.get('YOLO_IOU_THRESH', 0.70))
        self.area_min = int(CONFIG.get('YOLO_AREA_MIN', 1000))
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
            'mask': det[6] if len(det) > 6 else None,
            'burst_count': 0,
            'cls_history': [],
            'last_action_cls': None,
            'vx': 0.0,
            'vy': 0.0,
            'last_capture_time': frame_time,
            'has_been_logged': False  # 🌟 新增：落盘标记
        }
        if cls_id == -2:
            obj['is_locked'] = False
            obj['confirmed_cls'] = -2
        self.objects[self.next_id] = obj
        self.next_id += 1
    def update(self, detections, frame_w, frame_time):
        input_bboxes = [det[:4] for det in detections]
        if len(input_bboxes) == 0:
            for oid in list(self.objects.keys()):
                self.objects[oid]['disappeared'] += 1
                if self.objects[oid]['disappeared'] >= self.max_disappeared * 3:
                    del self.objects[oid]
            return self.objects
        if not self.objects:
            for det in detections:
                x1 = det[0]
                if x1 > self.registration_line_x:
                    self.register(det, frame_time)
            return self.objects
        obj_ids = list(self.objects.keys())
        obj_bboxes = [self.objects[oid]['bbox'] for oid in obj_ids]
        iou_matrix = np.zeros((len(obj_ids), len(input_bboxes)))
        for i, obox in enumerate(obj_bboxes):
            for j, ibox in enumerate(input_bboxes):
                iou_matrix[i, j] = compute_iou(obox, ibox)
        used_rows = set()
        used_cols = set()
        for _ in range(min(iou_matrix.shape[0], iou_matrix.shape[1])):
            max_val = np.max(iou_matrix)
            if max_val < self.iou_threshold: break
            max_idx = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
            r, c = max_idx[0], max_idx[1]
            oid = obj_ids[r]
            obj = self.objects[oid]
            det = detections[c]
            cls_id, conf = det[4], det[5]
            dt = frame_time - obj.get('last_capture_time', frame_time)
            if 0 < dt < 1.0:
                new_cx = (det[0] + det[2]) / 2.0
                old_cx = (obj['bbox'][0] + obj['bbox'][2]) / 2.0
                new_cy = (det[1] + det[3]) / 2.0
                old_cy = (obj['bbox'][1] + obj['bbox'][3]) / 2.0
                inst_vx = (new_cx - old_cx) / dt
                inst_vy = (new_cy - old_cy) / dt
                if obj.get('vx', 0.0) == 0.0 and obj.get('vy', 0.0) == 0.0:
                    obj['vx'], obj['vy'] = inst_vx, inst_vy
                else:
                    obj['vx'] = 0.6 * obj['vx'] + 0.4 * inst_vx
                    obj['vy'] = 0.6 * obj['vy'] + 0.4 * inst_vy
            obj['bbox'] = list(det[:4])
            obj['mask'] = det[6] if len(det) > 6 else None
            obj['disappeared'] = 0
            obj['age'] += 1
            obj['last_capture_time'] = frame_time
            # 🌟 修复：如果它已经被判定为新零件(>=11)，那么后续YOLO再报-2(未知)，就等同于它本身
# 🌟 改良修复：无论是新零件(>=11)还是已知零件(0-10)，
            # 只要在画面从左到右的 2/5 位置左侧（已落盘: has_been_logged变为True），就不允许YOLO偶然因为低置信度将其退回为-2(可疑物)！
            conf_cls = obj.get('confirmed_cls')
            if conf_cls is not None and conf_cls != -2 and cls_id == -2:
                if obj.get('has_been_logged', False) or conf_cls >= 11:
                    cls_id = conf_cls
            obj['cls_history'].append((cls_id, conf))
            if len(obj['cls_history']) > self.reclassify_frames:
                obj['cls_history'].pop(0)
            if not obj['is_locked']:
                obj['votes'].append((cls_id, conf))
            used_rows.add(r)
            used_cols.add(c)
            iou_matrix[r, :] = -1
            iou_matrix[:, c] = -1
        for i, oid in enumerate(obj_ids):
            if i not in used_rows:
                obj = self.objects[oid]
                obj['disappeared'] += 1
                tail_x = obj['bbox'][2]
                if tail_x < self.kill_line_x:
                    del self.objects[oid]
                elif obj['disappeared'] >= self.max_disappeared * 3:
                    del self.objects[oid]
        for j in range(len(input_bboxes)):
            if j not in used_cols:
                det = detections[j]
                x1 = det[0]
                if x1 > self.registration_line_x:
                    self.register(det, frame_time)
        for obj in self.objects.values():
            obj['pending_db_action'] = None
            if not obj['is_locked'] and obj['age'] >= self.vote_frames:
                obj['is_locked'] = True
                score_dict = {}
                for cls_id, conf in obj['votes']:
                    score_dict[cls_id] = score_dict.get(cls_id, 0.0) + conf
                best_cls = max(score_dict, key=score_dict.get)
                obj['confirmed_cls'] = best_cls
                obj['last_action_cls'] = best_cls
                if best_cls == -1:
                    if obj.get('has_been_logged', False): obj['pending_db_action'] = ('register_and_reject', list(obj['bbox']))
                elif best_cls >= 11:
                    pass
                elif best_cls in IGNORE_YOLO_CLASSES:
                    pass
                elif best_cls == -2:
                    obj['pending_db_action'] = None
                else:
                    pass
        for obj in self.objects.values():
            if obj['is_locked'] and len(obj['cls_history']) >= self.reclassify_frames:
                cls_sum = {}
                for cid, conf in obj['cls_history']:
                    cls_sum[cid] = cls_sum.get(cid, 0.0) + conf
                current_cls = obj['confirmed_cls']
                current_sum = cls_sum.get(current_cls, 0.0)
                candidates = [(c, s) for c, s in cls_sum.items() if c != current_cls]
                if candidates:
                    best_candidate, best_sum = max(candidates, key=lambda x: x[1])
                    if best_sum > current_sum * self.reclassify_threshold:
                        old_cls = current_cls
                        new_cls = best_candidate
                        obj['confirmed_cls'] = new_cls
                        obj['last_action_cls'] = new_cls
                        obj['cls_history'] = []
                        if obj.get('has_been_logged', False): obj['pending_db_action'] = ('switch', old_cls, new_cls)
        return self.objects
# ==========================================
# 4. 物理数据库操作
# ==========================================
def init_database_cache():
    global DB_CACHE, HISTORY_DIR
    try:
        os.makedirs(HISTORY_DIR, exist_ok=True)
        ensure_database(DB_PATH, seed_defaults=True)
        conn = sqlite3.connect(DB_PATH, timeout=10.0)
        cursor = conn.cursor()
        cursor.execute("SELECT cls_id, part_name, material, stock FROM parts_info")
        for row in cursor.fetchall():
            DB_CACHE[row[0]] = {'name': row[1], 'mat': row[2], 'stock': row[3]}
        conn.close()
    except Exception as e:
        print(f"初始化数据库失败: {e}")
def update_real_database(cls_id, delta):
    try:
        conn = sqlite3.connect(DB_PATH, timeout=10.0)
        cursor = conn.cursor()
        cursor.execute("UPDATE parts_info SET stock = stock + ? WHERE cls_id = ?", (delta, cls_id))
        conn.commit()
        conn.close()
    except Exception:
        pass
def log_untrained_part(image_path, capture_time):
    try:
        conn = sqlite3.connect(DB_PATH, timeout=10.0)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO untrained_parts_log (image_path, capture_time) VALUES (?, ?)",
                       (image_path, capture_time))
        conn.commit()
        conn.close()
    except Exception:
        pass
# ==========================================
# 🌟 异步日志落盘函数 (零 I/O 阻塞)
# ==========================================
def async_save_recognition_log(frame, bbox, cls_id, conf, timestamp_str):
    try:
        date_folder = datetime.now().strftime("%Y%m%d")
        save_dir = os.path.join(HISTORY_DIR, date_folder)
        os.makedirs(save_dir, exist_ok=True)
        base_filename = f"{timestamp_str}_cls{cls_id}_conf{int(conf * 100)}"
        orig_path = os.path.join(save_dir, f"{base_filename}_orig.jpg")
        feat_path = os.path.join(save_dir, f"{base_filename}_feat.jpg")
        cv2.imwrite(orig_path, frame)
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop_img = frame[y1:y2, x1:x2]
        if crop_img.size > 0:
            cv2.imwrite(feat_path, crop_img)
        else:
            feat_path = "N/A"
        conn = sqlite3.connect(DB_PATH, timeout=10.0)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO recognition_history 
            (cls_id, confidence, capture_time, orig_img_path, feat_img_path) 
            VALUES (?, ?, ?, ?, ?)
        """, (cls_id, conf, timestamp_str, orig_path, feat_path))
        conn.commit()
        conn.close()
        log_data = {
            'time': timestamp_str,
            'cls_id': cls_id,
            'conf': conf,
            'feat_path': feat_path
        }
        LOG_QUEUE.put(log_data)
    except Exception as e:
        print(f"后台写入识别日志失败: {e}")
# ==========================================
# 5. 驱动加载与异步回调架构
# ==========================================
class MV_IMAGE_INFO(ctypes.Structure):
    _fields_ = [
        ("nTimeStamp", ctypes.c_uint64),
        ("nBlockId", ctypes.c_uint16),
        ("pImageBuffer", ctypes.POINTER(ctypes.c_uint8)),
        ("nImageSizeAcq", ctypes.c_uint32),
        ("nMissingPackets", ctypes.c_uint8),
        ("nPixelType", ctypes.c_uint64),
        ("nSizeX", ctypes.c_uint32),
        ("nSizeY", ctypes.c_uint32),
        ("nOffsetX", ctypes.c_uint32),
        ("nOffsetY", ctypes.c_uint32),
    ]
MVStreamCB = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.POINTER(MV_IMAGE_INFO), ctypes.c_void_p)
def stream_callback_func(pInfo, nUserVal):
    global current_bayer_idx
    try:
        info = pInfo.contents
        if not info.pImageBuffer: return 0
        w, h = info.nSizeX, info.nSizeY
        # 优化点1：丢包检查，GigE 千兆网卡在 500 万像素时极易产生丢包，直接丢弃避免坏帧和后续颜色解码堵死
        if getattr(info, 'nMissingPackets', 0) > 0:
            return 0
        # 优化点2：无锁安全方式直接创建内存视图，绝不在原生回调线程中执行 cv2.cvtColor(巨慢)
        buf = ctypes.cast(info.pImageBuffer, ctypes.POINTER(ctypes.c_uint8 * (w * h)))
        raw_img = np.ndarray((h, w), dtype=np.uint8, buffer=buf.contents)
        data_bus.raw_frame = raw_img.copy()
        data_bus.raw_time = time.time()
        data_bus.raw_id = getattr(data_bus, 'raw_id', 0) + 1
    except Exception:
        pass
    return 0
# 新建一个异步解码线程，彻底释放千兆网卡抓流回调 C++ 线程
def bayer_decode_thread():
    last_id = -1
    while data_bus.running:
        raw_f = getattr(data_bus, 'raw_frame', None)
        curr_id = getattr(data_bus, 'raw_id', 0)
        if raw_f is not None and curr_id > last_id:
            last_id = curr_id
            # 使用专门针对 GigE 速度优化的 C 转码算法并在纯 Python 线程池异步执行
            decoded = cv2.cvtColor(raw_f, bayer_formats[current_bayer_idx][1])
            data_bus.frame = decoded
            data_bus.frame_time = getattr(data_bus, 'raw_time', time.time())
            data_bus.frame_id += 1
        else:
            time.sleep(0.001)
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
    if hasattr(mv, 'MVSetFrameRate'):
        mv.MVSetFrameRate.argtypes = [ctypes.c_void_p, ctypes.c_double]
        mv.MVSetFrameRate.restype = ctypes.c_int
    if hasattr(mv, 'MVSetTriggerMode'):
        mv.MVSetTriggerMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        mv.MVSetTriggerMode.restype = ctypes.c_int
    mv.MVStopGrab.argtypes = [ctypes.c_void_p]
    mv.MVStopGrab.restype = ctypes.c_int
    mv.MVCloseCam.argtypes = [ctypes.c_void_p]
    mv.MVTerminateLib.restype = ctypes.c_int
    if hasattr(mv, 'MVSetExposureTime'):
        mv.MVSetExposureTime.argtypes = [ctypes.c_void_p, ctypes.c_double]
        mv.MVSetExposureTime.restype = ctypes.c_int
    if hasattr(mv, 'MVSetGain'):
        mv.MVSetGain.argtypes = [ctypes.c_void_p, ctypes.c_double]
        mv.MVSetGain.restype = ctypes.c_int
    elif hasattr(mv, 'MVSetAnalogGain'):
        mv.MVSetAnalogGain.argtypes = [ctypes.c_void_p, ctypes.c_double]
        mv.MVSetAnalogGain.restype = ctypes.c_int
except Exception:
    pass
# ==========================================
# 5.5 普通摄像头推流线程
# ==========================================
def webcam_thread_func(cam_id):
    cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 60)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        print(f"无法打开普通摄像头 {cam_id}")
        data_bus.running = False
        return
    while data_bus.running:
        ret, frame = cap.read()
        if ret:
            data_bus.frame = frame
            data_bus.frame_time = time.time()
            data_bus.frame_id += 1
        else:
            time.sleep(0.01)
    cap.release()
# ==========================================
# 6. AI 推理线程 (双模型 Cascade + OpenVINO 极简版)
# ==========================================
def ai_thread(frame_w, frame_h):
    tracker = IoUTracker()
    last_id = -1
    device_A = 'cpu'
    if USE_GPU and torch.cuda.is_available() and globals().get('is_pt_A', False):
        device_A = 0
    device_B = 'cpu'
    if USE_GPU and torch.cuda.is_available() and globals().get('is_pt_B', False):
        device_B = 0
    while data_bus.running:
        try:
            if data_bus.frame is None or data_bus.frame_id <= last_id:
                time.sleep(0.005)
                continue
            tracker.registration_line_x = int(CONFIG['TRACKER_REG_LINE_X'])
            tracker.kill_line_x = int(CONFIG['TRACKER_KILL_LINE_X'])
            tracker.max_disappeared = int(CONFIG['TRACKER_MAX_DISAPPEAR'])
            tracker.iou_threshold = float(CONFIG['TRACKER_IOU_THRESH'])
            tracker.vote_frames = int(CONFIG['TRACKER_VOTE_FRAMES'])
            # 应用新的检测参数
            tracker.conf_thresh = float(CONFIG['YOLO_CONF_THRESH'])
            tracker.iou_thresh = float(CONFIG['YOLO_IOU_THRESH'])
            tracker.area_min = int(CONFIG['YOLO_AREA_MIN'])
            last_id = data_bus.frame_id
            frame_for_ai = data_bus.frame.copy()
            current_frame_time = data_bus.frame_time
            dets = []
            
            # --- 【紧急热修复模块】OpenCV DNN 接管引擎 ---
            # 如果是.onnx文件，Ultralytics的 predict 会在这个破cpu上算力崩坏返回负置信度。
            # 直接绕过它，手动载入 OpenCV。
            def safe_opencv_dnn_predict(model_path, cv_frame, thresh=0.25):
                """使用纯 OpenCV DNN 强推 ONNX，无视 onnxruntime"""
                try:
                    if not hasattr(safe_opencv_dnn_predict, 'cache'):
                        safe_opencv_dnn_predict.cache = {}
                    if model_path not in safe_opencv_dnn_predict.cache:
                        net = cv2.dnn.readNetFromONNX(model_path)
                        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                        safe_opencv_dnn_predict.cache[model_path] = net
                        
                    net = safe_opencv_dnn_predict.cache[model_path]
                    sz = int(CONFIG.get('YOLO_IMGSZ', 416))
                    
                    blob = cv2.dnn.blobFromImage(cv_frame, 1.0 / 255.0, (sz, sz), swapRB=True, crop=False)
                    net.setInput(blob)
                    outputs = net.forward()
                    
                    # 极其坚固的张量降维，防止各种 OpenCV 版本的奇怪维度嵌套
                    out = np.squeeze(outputs)
                    if isinstance(out, np.ndarray) and out.ndim > 2:
                        out = out[0]  # 如果还是3维，强取第一批次
                    if isinstance(out, np.ndarray) and out.ndim == 1:
                        if out.shape[0] >= 5:
                            out = out.reshape(1, -1)
                        else:
                            out = np.zeros((0, 0), dtype=out.dtype)
                    if isinstance(out, np.ndarray) and out.ndim == 2 and out.shape[0] < out.shape[1]:
                        out = out.transpose()  # 统一到 [num_boxes, num_cols] 格式
                    if not isinstance(out, np.ndarray) or out.ndim != 2 or out.shape[1] < 5:
                        out = np.zeros((0, 0), dtype=np.float32)
                    
                    x_scale = cv_frame.shape[1] / float(sz)
                    y_scale = cv_frame.shape[0] / float(sz)
                    boxes_list = []             
                    scores_list = []
                    cls_list = []
                    
                    # YOLOv8 标准输出可能是 [x,y,w,h,obj_conf, cls1..clsN, mask1..mask32]
                    num_cols = out.shape[1]
                    has_objectness = num_cols >= 6
                    has_masks = num_cols >= 84 and num_cols - 5 - 32 >= 1
                    if has_masks:
                        num_classes = num_cols - 5 - 32
                    elif has_objectness:
                        num_classes = num_cols - 5
                    else:
                        num_classes = num_cols - 4
                    class_offset = 5 if has_objectness else 4

                    for row in out:
                        bx, by, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                        obj_score = float(row[4]) if has_objectness else 1.0
                        cls_scores = row[class_offset:class_offset + num_classes]
                        cls_scores = np.squeeze(cls_scores)
                        if cls_scores.size == 0:
                            continue
                        if cls_scores.ndim == 0:
                            cls_scores = np.array([cls_scores])
                        if np.max(np.abs(cls_scores)) > 1.0 or np.min(cls_scores) < 0.0:
                            cls_probs = 1.0 / (1.0 + np.exp(-cls_scores))
                        else:
                            cls_probs = cls_scores
                        cls_id = int(np.argmax(cls_probs))
                        cls_conf = float(cls_probs[cls_id])
                        if has_objectness:
                            if obj_score > 1.0 or obj_score < 0.0:
                                obj_score = 1.0 / (1.0 + np.exp(-obj_score))
                            score = obj_score * cls_conf
                        else:
                            score = cls_conf
                        if score >= thresh:
                            x1 = int((bx - bw / 2.0) * x_scale)
                            y1 = int((by - bh / 2.0) * y_scale)
                            w_px = int(bw * x_scale)
                            h_px = int(bh * y_scale)
                            x1 = max(0, min(x1, cv_frame.shape[1] - 1))
                            y1 = max(0, min(y1, cv_frame.shape[0] - 1))
                            w_px = max(0, min(w_px, cv_frame.shape[1] - x1))
                            h_px = max(0, min(h_px, cv_frame.shape[0] - y1))
                            if w_px == 0 or h_px == 0:
                                continue
                            boxes_list.append([x1, y1, w_px, h_px])
                            scores_list.append(score)
                            cls_list.append(cls_id)

                    class FakeBoxes:
                        def __init__(self):
                            self.boxes = []
                            self.masks = None
                        def __len__(self):
                            return len(self.boxes)
                    class FakeBox:
                        pass
                    class TorchTensor:
                        def __init__(self, d):
                            self.d = np.array(d)
                        def cpu(self):
                            return self
                        def numpy(self):
                            return self.d
                        def __getitem__(self, idx):
                            return TorchTensor(self.d[idx])
                        def __float__(self):
                            return float(np.squeeze(self.d))
                        def __int__(self):
                            return int(np.squeeze(self.d))
                        def item(self):
                            return np.squeeze(self.d).item()
                        
                    res = FakeBoxes()
                    if len(boxes_list) == 0:
                        return [res]
                    try:
                        indices = cv2.dnn.NMSBoxes(boxes_list, scores_list, thresh, 0.45)
                    except Exception:
                        indices = []
                    
                    if type(indices) is not list and type(indices) is not tuple and hasattr(indices, 'flatten'):
                        idx_lst = indices.flatten()
                    elif type(indices) is tuple or type(indices) is list:
                        idx_lst = [i[0] if type(i) is list or type(i) is tuple else i for i in indices]
                    else:
                        idx_lst = []

                    if len(idx_lst) > 0:
                        for idx in idx_lst:
                            x1, y1, w_px, h_px = boxes_list[idx]
                            b = FakeBox()
                            # 包装成与 pytorch 库完全一致的伪1维向量结构！
                            b.xyxy = [TorchTensor([x1, y1, x1+w_px, y1+h_px])]
                            b.conf = [TorchTensor([scores_list[idx]])] # 置信度也封装成了数组形式
                            b.cls = [TorchTensor([cls_list[idx]])]  # 注意这里：包装成仅有1个元素的数组，避免后续 `int(a_b.cls[0])` 出错！
                            res.boxes.append(b)
                            
                    return [res]
                except Exception as e:
                    print(f"OpenCV DNN 推理引擎报错: {e}")
                    return None
            
            # 安全提取 model_A 和 model_B 的绝对路径
            path_A, path_B = None, None
            if model_A and hasattr(model_A, 'ckpt_path'): path_A = str(model_A.ckpt_path)
            elif model_A and hasattr(model_A, 'model_name'): path_A = str(model_A.model_name)
            elif model_A and hasattr(model_A, 'pt_path'): path_A = str(model_A.pt_path) # 为了容错
            
            if model_B and hasattr(model_B, 'ckpt_path'): path_B = str(model_B.ckpt_path)
            elif model_B and hasattr(model_B, 'model_name'): path_B = str(model_B.model_name)
            elif model_B and hasattr(model_B, 'pt_path'): path_B = str(model_B.pt_path)

            # 第1阶段：全图跑 Seg 通用分割
            if model_A:
                p_device_A = device_A if globals().get('is_pt_A', False) else None
                try:
                    if path_A and '.onnx' in path_A:
                        try:
                            res_A = model_A.predict(
                                source=frame_for_ai,
                                imgsz=int(CONFIG.get('YOLO_IMGSZ', 416)),
                                conf=CONFIG['YOLO_CONF_THRESH'],
                                device=p_device_A,
                                half=False,
                                verbose=False
                            )
                            a_box_count = len(res_A[0].boxes) if (res_A and len(res_A) > 0 and hasattr(res_A[0], 'boxes')) else 0
                            if a_box_count == 0:
                                raise RuntimeError('ONNX predict returned zero boxes, fallback to OpenCV DNN')
                        except Exception:
                            res_A = safe_opencv_dnn_predict(path_A, frame_for_ai, CONFIG['YOLO_CONF_THRESH'])
                    else:
                        res_A = model_A.predict(
                            source=frame_for_ai,
                            imgsz=int(CONFIG.get('YOLO_IMGSZ', 416)),
                            conf=CONFIG['YOLO_CONF_THRESH'],
                            device=p_device_A,
                            half=False,  
                            verbose=False
                        )
                    a_box_count = len(res_A[0].boxes) if (res_A and len(res_A) > 0 and hasattr(res_A[0], 'boxes')) else 0
                except Exception as e:
                    print(f"[ERROR A] Predict A crashed! {e}")
                    res_A = None

                if res_A and len(res_A) > 0 and hasattr(res_A[0], 'boxes') and len(res_A[0].boxes) > 0:
                    # 有通用零件出现，第2阶段跑分类模型
                    res_B = None
                    if model_B:
                        p_device_B = device_B if globals().get('is_pt_B', False) else None
                        try:
                            if path_B and '.onnx' in path_B:
                                try:
                                    res_B = model_B.predict(
                                        source=frame_for_ai,
                                        imgsz=int(CONFIG.get('YOLO_IMGSZ', 416)),
                                        conf=CONFIG['YOLO_CONF_THRESH'],
                                        device=p_device_B,
                                        half=False,  # CPU推理强制关闭半精度，防止产生大量噪点框
                                        verbose=False
                                    )
                                    b_box_count = len(res_B[0].boxes) if (res_B and len(res_B) > 0 and hasattr(res_B[0], 'boxes')) else 0
                                    if b_box_count == 0:
                                        raise RuntimeError('ONNX predict returned zero boxes, fallback to OpenCV DNN')
                                except Exception as e:
                                    res_B = safe_opencv_dnn_predict(path_B, frame_for_ai, CONFIG['YOLO_CONF_THRESH'])
                            else:
                                res_B = model_B.predict(
                                    source=frame_for_ai,
                                    imgsz=int(CONFIG.get('YOLO_IMGSZ', 416)),
                                    conf=CONFIG['YOLO_CONF_THRESH'],
                                    device=p_device_B,
                                    half=False,  # CPU推理强制关闭半精度，防止产生大量噪点框
                                    verbose=False
                                )
                            b_box_count = len(res_B[0].boxes) if (res_B and len(res_B) > 0 and hasattr(res_B[0], 'boxes')) else 0
                        except Exception as e:
                            print(f"[ERROR B] Predict B crashed! {e}")
                            res_B = None
                        
                    # 提取第二阶段的物体狂
                    b_boxes = []
                    if res_B and len(res_B) > 0 and hasattr(res_B[0], 'boxes') and len(res_B[0].boxes) > 0:
                        for box_b in res_B[0].boxes:
                            xy_b = box_b.xyxy[0].cpu().numpy().astype(int)
                            cls_id_b = int(box_b.cls[0])
                            conf_b = float(box_b.conf[0])
                            b_boxes.append({'xy': xy_b, 'cls': cls_id_b, 'conf': conf_b})
                    has_mask = hasattr(res_A[0], 'masks') and res_A[0].masks is not None
                    masks_list = res_A[0].masks.xy if has_mask else [None] * len(res_A[0].boxes)
                    
                    if len(res_A[0].boxes) == 0:
                        masks_list = []
                        
                    for b_a, m_a in zip(res_A[0].boxes, masks_list):
                        conf_a = float(b_a.conf[0])
                        xy_a = b_a.xyxy[0].cpu().numpy().astype(int)
                        xa1, ya1, xa2, ya2 = xy_a
                        box_area = max(0, xa2 - xa1) * max(0, ya2 - ya1)
                        frame_area = frame_for_ai.shape[0] * frame_for_ai.shape[1]
                        max_area = int(frame_area * float(CONFIG.get('YOLO_AREA_MAX_RATIO', 0.70)))
                        if box_area < int(CONFIG.get('YOLO_AREA_MIN', 200)) or box_area > max_area:
                            continue
                        # 保存用于界面绘制和分割截图用的轮廓
                        display_poly = None
                        if m_a is not None:
                            poly = np.asarray(m_a, dtype=np.float32)
                            display_poly = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
                        # === 空间对账 (Cascade IoU Matching) ===
                        w_a = max(1, xa2 - xa1)
                        h_a = max(1, ya2 - ya1)
                        ar_a = max(w_a / h_a, h_a / w_a)
                        if ar_a > float(CONFIG.get('UNKNOWN_AR_MIN', 3.0)):
                            # 强制拒绝超大长宽比零件的匹配，直接归为未知 (-2)
                            final_cls = -2
                            final_conf = 0.99
                        elif model_B:
                            final_cls = -2  # 没匹配上就是新零件 (-2)
                            final_conf = conf_a
                            best_iou = 0
                            for bb in b_boxes:
                                xb1, yb1, xb2, yb2 = bb['xy']
                                ix1 = max(xa1, xb1)
                                iy1 = max(ya1, yb1)
                                ix2 = min(xa2, xb2)
                                iy2 = min(ya2, yb2)
                                i_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                                a_area = max(0, xa2 - xa1) * max(0, ya2 - ya1)
                                b_area = max(0, xb2 - xb1) * max(0, yb2 - yb1)
                                cx_a, cy_a = (xa1 + xa2) / 2.0, (ya1 + ya2) / 2.0
                                cx_b, cy_b = (xb1 + xb2) / 2.0, (yb1 + yb2) / 2.0
                                center_dist = ((cx_a - cx_b)**2 + (cy_a - cy_b)**2)**0.5
                                diag_avg = (((xa2 - xa1)**2 + (ya2 - ya1)**2)**0.5 + ((xb2 - xb1)**2 + (yb2 - yb1)**2)**0.5) / 2.0
                                ioa = i_area / float(min(a_area, b_area) + 1e-7)
                                area_ratio = float(min(a_area, b_area)) / float(max(a_area, b_area) + 1e-7)
                                if (ioa > float(CONFIG.get('YOLO_IOU_THRESH', 0.70)) or (ioa > 0.3 and center_dist < diag_avg * 0.15)) and (center_dist < diag_avg * 0.30) and ioa > best_iou:
                                    # 严苛的匹配：不仅需要置信度过关，检测框和分割框的比例不能差的太远（比如大螺栓内部套个小螺母）
                                    thresh = 0.75 if bb['cls'] == 7 else 0.60
                                    if bb['conf'] >= thresh and area_ratio > 0.20:
                                        best_iou = ioa
                                        final_cls = bb['cls']
                                        final_conf = bb['conf']
                        else:
                            # 🌟 只有模型 A 的情况：A本身就是支持分类的训练模型，直接信任它的类别！
                            thresh_a = 0.75 if int(b_a.cls[0]) == 7 else 0.60
                            if conf_a >= thresh_a:
                                final_cls = int(b_a.cls[0])
                            else:
                                final_cls = -2
                            final_conf = conf_a
                        if final_cls != -2:
                            crop = frame_for_ai[max(0, ya1):min(frame_for_ai.shape[0], ya2), max(0, xa1):min(frame_for_ai.shape[1], xa2)]
                            if crop.size > 0:
                                crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                                mean_brightness = cv2.mean(crop_gray)[0]
                                if mean_brightness > int(CONFIG.get('MAX_PART_BRIGHTNESS', 190)):
                                    final_cls = -2
                                    final_conf = 0.99
                        # 只添加高置信度的检测框
                        min_conf = CONFIG.get('MIN_CONFIDENCE_FOR_DISPLAY', 0.25)
                        if final_conf >= min_conf:
                            dets.append((xa1, ya1, xa2, ya2, final_cls, final_conf, display_poly))
            elif model_B:
                # 如果没有分割模型(A)，直接纯目标检测作为兜底模式
                p_device_B = device_B if globals().get('is_pt_B', False) else None
                try:
                    if path_B and '.onnx' in path_B:
                        try:
                            res_B = model_B.predict(
                                source=frame_for_ai,
                                imgsz=int(CONFIG.get('YOLO_IMGSZ', 416)),
                                conf=CONFIG['YOLO_CONF_THRESH'],
                                device=p_device_B,
                                half=False,  # CPU推理强制关闭半精度，防止产生大量噪点框
                                verbose=False
                            )
                            bb = res_B[0].boxes if res_B and len(res_B) > 0 and hasattr(res_B[0], 'boxes') else []
                            if len(bb) == 0:
                                raise RuntimeError('ONNX predict returned zero boxes, fallback to OpenCV DNN')
                        except Exception:
                            res_B = safe_opencv_dnn_predict(path_B, frame_for_ai, CONFIG['YOLO_CONF_THRESH'])
                    else:
                        res_B = model_B.predict(
                            source=frame_for_ai,
                            imgsz=int(CONFIG.get('YOLO_IMGSZ', 416)),
                            conf=CONFIG['YOLO_CONF_THRESH'],
                            device=p_device_B,
                            half=False,  # CPU推理强制关闭半精度，防止产生大量噪点框
                            verbose=False
                        )
                    bb = res_B[0].boxes if res_B and len(res_B) > 0 and hasattr(res_B[0], 'boxes') else []
                except Exception as e:
                    res_B = None
                    print(f"[ERROR B] {e}")

                if res_B and len(res_B[0].boxes) > 0:
                    for box_b in res_B[0].boxes:
                        xy_b = box_b.xyxy[0].cpu().numpy().astype(int)
                        
                        xa1, ya1, xa2, ya2 = xy_b
                        box_area = max(0, xa2 - xa1) * max(0, ya2 - ya1)
                        frame_area = frame_for_ai.shape[0] * frame_for_ai.shape[1]
                        max_area = int(frame_area * float(CONFIG.get('YOLO_AREA_MAX_RATIO', 0.70)))
                        if box_area < int(CONFIG.get('YOLO_AREA_MIN', 200)) or box_area > max_area:
                            continue
                        cls_id_b = int(box_b.cls[0])
                        conf_b = float(box_b.conf[0])
                        display_poly = None # 检测模型没有多边形
                        w_b = max(1, xa2 - xa1)
                        h_b = max(1, ya2 - ya1)
                        ar_b = max(w_b / h_b, h_b / w_b)
                        # 在此时加入针对 Washer (class 7) 的严格过滤 0.75
                        thresh_b = 0.75 if cls_id_b == 7 else 0.60
                        if ar_b > float(CONFIG.get('UNKNOWN_AR_MIN', 3.0)) or conf_b < thresh_b:
                            cls_id_b = -2
                            conf_b = 0.99
                        dets.append((xa1, ya1, xa2, ya2, cls_id_b, conf_b, display_poly))
            # === 背景过滤：避免在纯色背景上产生误检 ===
            if len(dets) > 0:
                # 计算图像平均亮度和对比度，判断是否为背景
                gray = cv2.cvtColor(frame_for_ai, cv2.COLOR_BGR2GRAY)
                mean_brightness = cv2.mean(gray)[0]
                std_dev = cv2.meanStdDev(gray)[1][0][0]

                # 如果图像太暗、太亮或对比度太低，认为是背景，清空检测框
                if mean_brightness < CONFIG.get('BACKGROUND_THRESHOLD', 30) or mean_brightness > 200 or std_dev < 15:
                    dets = []

            # === NMS (非极大值抑制) 对抗多模型或单模型自身产生的重叠框 ===
            filtered_dets = []
            # 按置信度降序排序，优先级高的保留
            dets.sort(key=lambda x: x[5], reverse=True)
            max_detections = CONFIG.get('MAX_DETECTIONS_PER_FRAME', 50)
            for i, d in enumerate(dets):
                if i >= max_detections:
                    break
                x1, y1, x2, y2, cls_id, conf, poly = d
                area = (x2 - x1) * (y2 - y1)
                keep = True
                for fd in filtered_dets:
                    fx1, fy1, fx2, fy2, fcls, fconf, fpoly = fd
                    farea = (fx2 - fx1) * (fy2 - fy1)
                    ix1 = max(x1, fx1)
                    iy1 = max(y1, fy1)
                    ix2 = min(x2, fx2)
                    iy2 = min(y2, fy2)
                    inter_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    iou = inter_area / float(area + farea - inter_area + 1e-7)
                    ioa = inter_area / float(min(area, farea) + 1e-7)
                    # 规则1：如果两个框非常接近(IoU > 0.65)，直接干掉低置信度的框（即便类别不同）
                    # 规则2：完全包容的情况：大的包裹小的，IoA极大，如果是同一类则去重
                    if iou > 0.65 or (ioa > 0.85 and cls_id == fcls):
                        keep = False
                        break
                if keep:
                    filtered_dets.append(d)
            dets = filtered_dets
            # ============================================================
            # 只传前6项给tracker，防止格式不兼容
            dets_for_tracker = [d[:6] for d in dets]
            try:
                objs = tracker.update(dets_for_tracker, frame_w, current_frame_time)
            except Exception as e:
                print("[ERROR] tracker.update异常：", e)
                objs = {}
            for oid, od in objs.items():
                if od['is_locked'] and not od.get('has_been_logged', False):
                    if (od['bbox'][0] + od['bbox'][2]) / 2 < frame_w * 2.0 / 5.0:
                        od['has_been_logged'] = True
                        confirmed_cls = od['confirmed_cls']
                        # ========= 触发数据库扣减与归档落盘 =========
                        if confirmed_cls == -2:
                            existing_ids = [int(k) for k in DB_CACHE.keys() if str(k).isdigit() and int(k) >= 11]
                            dyn_ids = [int(t['id']) for t in DYNAMIC_TEMPLATES]
                            all_ids = existing_ids + dyn_ids + [globals().get('LAST_PSEUDO_ID', 10)]
                            new_pseudo_id = max(all_ids) + 1
                            globals()['LAST_PSEUDO_ID'] = new_pseudo_id
                            od['confirmed_cls'] = new_pseudo_id
                            od['last_action_cls'] = new_pseudo_id
                            # 清空历史投票，防止 tracker 下一帧因为历史上的 -2 投票重新把身份改回去 (-2)
                            od['cls_history'] = []
                            confirmed_cls = new_pseudo_id
                        if confirmed_cls >= 11:
                            od['pending_db_action'] = ('register_and_reject', list(od['bbox']))
                        else:
                            # 针对已知零件可加一个类似的防抖策略，这里先处理新零件
                            od['pending_db_action'] = ('decrement', confirmed_cls)
                        if confirmed_cls >= 0 or confirmed_cls == -2:
                            target_votes = [v[1] for v in od['cls_history'] if v[0] == confirmed_cls]
                            final_conf = sum(target_votes) / len(target_votes) if target_votes else 1.0
                            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
                            threading.Thread(
                                target=async_save_recognition_log,
                                args=(frame_for_ai.copy(), od['bbox'], confirmed_cls, final_conf, timestamp_str),
                                daemon=True
                            ).start()
                act = od['pending_db_action']
                # 用完记得清空 pending_db_action 防止重复执行
                od['pending_db_action'] = None
                if od['is_locked'] and od['confirmed_cls'] >= 11:
                    cls_id_for_burst = od['confirmed_cls']
                    burst_dict = globals().setdefault('BURST_COUNTS', {})
                    current_count = burst_dict.get(cls_id_for_burst, 0)
                    if current_count < 20:
                        save_new_part_sample(
                            frame_for_ai,
                            od['bbox'],
                            od.get('mask'),
                            od['confirmed_cls'],
                            track_id=oid,
                            display_name=resolve_part_display_name(od['confirmed_cls'], oid)
                        )
                        burst_dict[cls_id_for_burst] = current_count + 1
                if act:
                    if act[0] == 'decrement':
                        update_real_database(act[1], -1)
                        if act[1] in DB_CACHE: DB_CACHE[act[1]]['stock'] -= 1
                    elif act[0] == 'ignore':
                        pass
                    elif act[0] == 'register_and_reject':
                        try:
                            # 仅仅纯存表注册
                            part_name = resolve_part_display_name(od['confirmed_cls'], oid)
                            conn = sqlite3.connect(DB_PATH, timeout=10.0)
                            cursor = conn.cursor()
                            cursor.execute("SELECT count(*) FROM parts_info WHERE cls_id = ?", (od['confirmed_cls'],))
                            if cursor.fetchone()[0] == 0:
                                cursor.execute(
                                    "INSERT INTO parts_info (cls_id, part_name, material, stock) VALUES (?, ?, ?, ?)",
                                    (od['confirmed_cls'], part_name, "自动采样归档", 0))
                            conn.commit()
                            conn.close()
                        except:
                            pass
                        if od['confirmed_cls'] not in DB_CACHE:
                            DB_CACHE[od['confirmed_cls']] = {'name': part_name, 'mat': "自动采样归档", 'stock': 0}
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
            # 手动释放GIL锁，防止AI线程吃满双核
            # 限制帧率以降低CPU负载
            max_fps = CONFIG.get('MAX_FPS', 30)
            time.sleep(max(0.02, 1.0 / max_fps))
        except Exception as e:
            err_msg = str(e)
            with open(os.path.join(BASE_DIR, "error_log.txt"), "a", encoding="utf-8") as f:
                f.write(f"AI ERROR: {err_msg}\n")
                f.write(traceback.format_exc() + "\n")
            print(f"AI 推理线程崩溃: {err_msg}")
            traceback.print_exc()
            data_bus.ai_error = err_msg
            time.sleep(1)
import sys
import os
import json
import time
import threading
import sqlite3
import ctypes
import numpy as np
import queue
from datetime import datetime
import cv2
from PIL import Image, ImageDraw, ImageFont
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
                             QLabel, QPushButton, QComboBox, QCheckBox, QTabWidget, QScrollArea,
                             QFormLayout, QFrame, QSplitter, QTreeWidget, QTreeWidgetItem, QHeaderView,
                             QLineEdit, QDialog, QMessageBox, QFileDialog, QDesktopWidget, QSlider, QSizePolicy)
from PyQt5.QtGui import QFont, QPixmap, QImage, QPainter, QColor, QFontMetrics, QPen
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QEvent, QThread
# 各种所需常量 (需与您的框架对接)
LAUNCHER_CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "launcher_config.json")
CONFIG_CN_LABELS = {
    'YOLO_CONF_THRESH': 'YOLO 基础置信度',
    'YOLO_IOU_THRESH': 'YOLO NMS IoU阈值',
    'YOLO_AREA_MIN': 'YOLO 最小检测面积',
    'YOLO_AREA_MAX_RATIO': 'YOLO 最大检测面积比例',
    'YOLO_IMGSZ': 'YOLO 输入尺寸',
    'POLYGON_MAX_VERTICES': '轮廓多边形最大边数',
    'TRACKER_REG_LINE_X': '🟢 免检注册线 X坐标',
    'TRACKER_LOG_LINE_X': '🔵 最终判定落盘线 X坐标',
    'TRACKER_KILL_LINE_X': '🔴 秒杀销毁线 X坐标',
    'TRACKER_VOTE_FRAMES': '确认目标所需帧数',
    'TRACKER_MAX_DISAPPEAR': '目标丢失容忍基数',
    'TRACKER_IOU_THRESH': '帧间追踪 IoU 阈值',
    'RECLASSIFY_FRAMES': '重分类窗口帧数',
    'RECLASSIFY_RATIO': '重分类切换倍率',
    'NUT_CLS_ID': '螺母对应的类别 ID',
    'NUT_AR_MAX': '螺母最大长宽比',
    'NEW_PART_LABEL': '未知零件显示标签',
    'USE_MOBILE_SAM': '启用全图搜索 (找零件)',
    'MOBILE_SAM_MODEL_PATH': 'Seg 模型 (.pt)A',
    'MAX_PART_BRIGHTNESS': '防止白粉笔：零件最大亮度均值',
    'UNKNOWN_CV_AREA_MIN': '未知零件最小轮廓面积',
    'CV_EDGE_THRESH': '边缘检测阈值',
    'CV_CONTRAST_THRESH': '局部对比度阈值',
    'CV_AREA_MIN': '传统视觉最小面积',
    'CV_AREA_MAX': '传统视觉最大面积',
    'MOG2_HISTORY': '背景建模历史帧数',
    'MOG2_VAR_THRESH': '背景建模方差阈值',
    'TEMPLATE_MATCH_THRESH': '模板匹配相似度阈值'
}
class LauncherUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("智能视觉识别系统 - 深度配置中心")
        self.resize(980, 860)
        self.setMinimumSize(900, 800)
        self.setStyleSheet("""
            QWidget { background-color: #FFFFFF; font-family: '微软雅黑'; }
            QLineEdit, QComboBox { min-height: 35px; padding: 5px; font-size: 11pt; border: 1px solid #CCC; border-radius: 4px; }
            QPushButton { min-height: 40px; font-size: 11pt; font-weight: bold; border-radius: 4px; background-color: #F0F0F0; }
            QPushButton:hover { background-color: #E0E0E0; }
        """)
        # 居中显示
        screen = QDesktopWidget().screenGeometry()
        x = int((screen.width() - self.width()) / 2)
        y = int((screen.height() - self.height()) / 2)
        self.move(x, y)
        self.started = False
        self.param_vars = {}
        self.dialog_start_dir = os.getcwd() if os.path.isdir(os.getcwd()) else os.path.dirname(os.path.abspath(__file__))
        # 读取旧配置
        last_model_path = ""
        last_seg_model_path = str(CONFIG.get('MOBILE_SAM_MODEL_PATH', ''))
        self.last_cam_idx = 0
        self.last_use_gpu = True
        self.use_model_a = True
        self.use_model_det = True
        def _resolve_rel(p):
            if p and not os.path.isabs(p):
                cand = os.path.join(BASE_DIR, p)
                if os.path.exists(cand):
                    return cand
            return p

        if os.path.exists(LAUNCHER_CONFIG_FILE):
            try:
                with open(LAUNCHER_CONFIG_FILE, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                    last_model_path = _resolve_rel(cfg.get("last_model_path", ""))
                    last_seg_model_path = _resolve_rel(cfg.get("last_seg_model_path", last_seg_model_path))
                    self.last_cam_idx = cfg.get("last_cam_idx", 1)
                    self.last_use_gpu = cfg.get("last_use_gpu", False)
                    self.use_model_a = cfg.get("use_model_a", True)
                    self.use_model_det = cfg.get("use_model_det", True)
            except Exception:
                pass
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        # 头部标题
        header_frame = QFrame()
        header_frame.setStyleSheet("background-color: #005A9E;")
        header_layout = QVBoxLayout(header_frame)
        header_layout.setContentsMargins(20, 15, 20, 15)
        lbl_title = QLabel("⚙️ 系统运行环境初始化")
        lbl_title.setStyleSheet("font-family: '微软雅黑'; font-size: 18pt; font-weight: bold; color: white;")
        lbl_title.setAlignment(Qt.AlignCenter)
        header_layout.addWidget(lbl_title)
        lbl_subtitle = QLabel("工业级高精度检测平台 v2.0")
        lbl_subtitle.setStyleSheet("font-family: 'Consolas'; font-size: 10pt; color: #A0CFFF;")
        lbl_subtitle.setAlignment(Qt.AlignCenter)
        header_layout.addWidget(lbl_subtitle)
        main_layout.addWidget(header_frame)
        content_margin = QVBoxLayout()
        content_margin.setContentsMargins(25, 15, 25, 15)
        main_layout.addLayout(content_margin)
        # 基本设置组
        group_basic = QFrame()
        group_basic.setStyleSheet("QFrame { background: #FFFFFF; border: 1px solid #DDDDDD; border-radius: 5px; }")
        group_layout = QVBoxLayout(group_basic)
        group_layout.setContentsMargins(15, 15, 15, 15)
        lbl_group_title = QLabel(" 基础硬件与模型配置 ")
        lbl_group_title.setStyleSheet("font-family: '微软雅黑'; font-size: 10pt; font-weight: bold; color: #005A9E; border: none;")
        group_layout.addWidget(lbl_group_title)
        # 硬件源
        row_cam = QHBoxLayout()
        lbl_cam = QLabel("📷 视频硬件输入源 :")
        lbl_cam.setStyleSheet("border: none; font-family: '微软雅黑'; font-size: 10pt;")
        self.cam_combobox = QComboBox()
        self.cam_combobox.addItems(["工业相机 (MVGigE)", "自带摄像头 (Webcam 0)", "外接摄像头 (Webcam 1)", "外接摄像头 (Webcam 2)"])
        self.cam_combobox.setCurrentIndex(self.last_cam_idx if 0 <= self.last_cam_idx <= 3 else 0)
        self.cam_combobox.setStyleSheet("font-family: '微软雅黑'; font-size: 10pt;")
        row_cam.addWidget(lbl_cam)
        row_cam.addWidget(self.cam_combobox, 1)
        group_layout.addLayout(row_cam)
        # 模型源 Seg
        row_seg = QHBoxLayout()
        self.chk_model_a = QCheckBox("🟢 模型A - 分类区域选定 (.pt)")
        self.chk_model_a.setChecked(self.use_model_a)
        self.chk_model_a.setStyleSheet("border: none; font-family: '微软雅黑'; font-size: 10pt; font-weight: bold;")
        self.entry_seg_model = QLineEdit(last_seg_model_path)
        self.entry_seg_model.setStyleSheet("font-family: 'Consolas'; font-size: 9pt;")
        self.entry_seg_model.setEnabled(self.use_model_a)
        btn_seg = QPushButton("浏览...")
        btn_seg.setStyleSheet("font-family: '微软雅黑'; font-size: 10pt;")    
        self.chk_model_a.toggled.connect(self.entry_seg_model.setEnabled)
        self.chk_model_a.toggled.connect(btn_seg.setEnabled)
        self.chk_model_a.toggled.connect(self.try_lock_imgsz_from_selected_model)
        btn_seg.clicked.connect(lambda: self.choose_mobile_sam_model(self.entry_seg_model))
        self.entry_seg_model.editingFinished.connect(self.try_lock_imgsz_from_selected_model)
        row_seg.addWidget(self.chk_model_a)
        row_seg.addWidget(self.entry_seg_model, 1)
        row_seg.addWidget(btn_seg)
        group_layout.addLayout(row_seg)
        # 模型源 Det
        row_model = QHBoxLayout()
        self.chk_model_det = QCheckBox("🧠 模型B - 零件识别检测 (.pt)")
        self.chk_model_det.setChecked(self.use_model_det)
        self.chk_model_det.setStyleSheet("border: none; font-family: '微软雅黑'; font-size: 10pt; font-weight: bold;")
        self.entry_model = QLineEdit(last_model_path)
        self.entry_model.setStyleSheet("font-family: 'Consolas'; font-size: 9pt;")
        self.entry_model.setEnabled(self.use_model_det)
        btn_model = QPushButton("浏览...")
        btn_model.setStyleSheet("font-family: '微软雅黑'; font-size: 10pt;")    
        self.chk_model_det.toggled.connect(self.entry_model.setEnabled)
        self.chk_model_det.toggled.connect(btn_model.setEnabled)
        self.chk_model_det.toggled.connect(self.try_lock_imgsz_from_selected_model)
        btn_model.clicked.connect(self.choose_model)
        self.entry_model.editingFinished.connect(self.try_lock_imgsz_from_selected_model)
        row_model.addWidget(self.chk_model_det)
        row_model.addWidget(self.entry_model, 1)
        row_model.addWidget(btn_model)
        group_layout.addLayout(row_model)
        # YOLO 输入尺寸选择（必须与模型训练图片尺寸一致）
        row_imgsz = QHBoxLayout()
        lbl_imgsz = QLabel("📐 模型输入尺寸 :")
        lbl_imgsz.setStyleSheet("border: none; font-family: '微软雅黑'; font-size: 10pt;")
        self.imgsz_combobox = QComboBox()
        self.imgsz_combobox.addItems(["320", "416", "640"])
        self.imgsz_combobox.setCurrentText(str(CONFIG.get('YOLO_IMGSZ', 416)))
        self.imgsz_combobox.setStyleSheet("font-family: '微软雅黑'; font-size: 10pt;")
        row_imgsz.addWidget(lbl_imgsz)
        row_imgsz.addWidget(self.imgsz_combobox, 1)
        group_layout.addLayout(row_imgsz)
        self.note_imgsz = QLabel("⚠️ 请务必将输入尺寸设置为与模型训练时使用的图片尺寸一致，否则可能导致检测结果偏移或性能下降。")
        self.note_imgsz.setWordWrap(True)
        self.note_imgsz.setStyleSheet("font-family: '微软雅黑'; font-size: 9pt; color: #A65000; margin-top: 4px;")
        group_layout.addWidget(self.note_imgsz)
        self.imgsz_locked = False
        # 把这行也存进 param_vars，以便 start_system 自行读写到 CONFIG 中
        self.param_vars['MOBILE_SAM_MODEL_PATH'] = self.entry_seg_model
        self.param_vars['YOLO_IMGSZ'] = self.imgsz_combobox
        # GPU加速
        self.chk_gpu = QCheckBox("🚀 启用 GPU (CUDA) 加速推理 (仅限N卡)")       
        self.chk_gpu.setChecked(self.last_use_gpu)
        self.chk_gpu.setStyleSheet("border: none; font-family: '微软雅黑'; font-size: 9pt; font-weight: bold; color: #D83B01;")
        self.chk_gpu.setCursor(Qt.PointingHandCursor)
        group_layout.addWidget(self.chk_gpu)
        content_margin.addWidget(group_basic)
        # 参数设置区
        group_params = QFrame()
        group_params.setStyleSheet("QFrame { background: #FFFFFF; border: 1px solid #DDDDDD; border-radius: 5px; }")
        params_layout = QVBoxLayout(group_params)
        lbl_params_title = QLabel(" 核心算法调优参数 ")
        lbl_params_title.setStyleSheet("font-family: '微软雅黑'; font-size: 10pt; font-weight: bold; color: #005A9E; border: none;")
        params_layout.addWidget(lbl_params_title)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setExpanding(True)
        self.tabs.setStyleSheet("""
            QTabWidget::pane { border-top: 2px solid #0078D7; }
            QTabBar::tab {
                background: #E1DFDD;
                color: #333333;
                padding: 8px 5px;
                margin-right: 2px;
                font-family: '微软雅黑';
                font-size: 11pt;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
            }
            QTabBar::tab:selected {
                background: #0078D7;
                color: white;
            }
        """)
        params_layout.addWidget(self.tabs)
        self.create_param_tab("🎯 AI 模型与追踪帧率", ['YOLO_CONF_THRESH', 'YOLO_IOU_THRESH', 'YOLO_AREA_MIN', 'RECLASSIFY_FRAMES', 'RECLASSIFY_RATIO', 'TRACKER_VOTE_FRAMES', 'TRACKER_MAX_DISAPPEAR', 'TRACKER_IOU_THRESH'])
        self.create_param_tab("🚧 画面物理结界线", ['TRACKER_REG_LINE_X', 'TRACKER_LOG_LINE_X', 'TRACKER_KILL_LINE_X'])
        self.create_param_tab("🔎 轮廓识别与数据采集", ['USE_MOBILE_SAM', 'NEW_PART_LABEL', 'UNKNOWN_CV_AREA_MIN', 'POLYGON_MAX_VERTICES'])
        self.create_param_tab("👁️ CV辅助与防丢", ['NUT_CLS_ID', 'NUT_AR_MAX', 'MAX_PART_BRIGHTNESS', 'CV_AREA_MIN', 'CV_AREA_MAX'])
        content_margin.addWidget(group_params, 1) # Expand Tab height
        # 底部面板
        bottom_frame = QWidget()
        bottom_layout = QVBoxLayout(bottom_frame)
        lbl_bottom = QLabel("✨ 系统资源分配就绪 - 请确认配置无误后点击启动")   
        lbl_bottom.setStyleSheet("font-family: '微软雅黑'; font-size: 9pt; color: #888888;")
        lbl_bottom.setAlignment(Qt.AlignCenter)
        bottom_layout.addWidget(lbl_bottom)
        self.btn_start = QPushButton("✅ 部署环境并启动视觉中枢")
        self.btn_start.setStyleSheet("""
            QPushButton { background-color: #0078D7; color: white; font-family: '微软雅黑'; font-size: 13pt; font-weight: bold; border: none; padding: 10px; }  
            QPushButton:hover { background-color: #005A9E; }
        """)
        self.btn_start.setCursor(Qt.PointingHandCursor)
        self.btn_start.clicked.connect(self.start_system)
        bottom_layout.addWidget(self.btn_start)
        content_margin.addWidget(bottom_frame)
        self.try_lock_imgsz_from_selected_model()
    def create_param_tab(self, tab_name, keys_subset):
        tab = QWidget()
        tab.setStyleSheet("background-color: #F9F9F9;")
        outer = QVBoxLayout(tab)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("border: none; background: #F9F9F9;")
        content = QWidget()
        grid = QGridLayout(content)
        grid.setContentsMargins(18, 18, 18, 18)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(14)
        for index, k in enumerate(keys_subset):
            if k not in CONFIG:
                continue
            label_text = CONFIG_CN_LABELS.get(k, k)
            default_val = DEFAULT_CONFIG.get(k, CONFIG.get(k, ""))
            card = QFrame()
            card.setStyleSheet("QFrame { background-color: #FFFFFF; border: 1px solid #D8D8D8; border-radius: 8px; }")
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(12, 10, 12, 10)
            card_layout.setSpacing(6)
            lbl = QLabel(label_text)
            lbl.setWordWrap(True)
            lbl.setStyleSheet("font-family: '微软雅黑'; font-size: 9pt; font-weight: bold; color: #333333;")
            lbl_default = QLabel(f"默认值: {default_val}")
            lbl_default.setStyleSheet("font-family: '微软雅黑'; font-size: 8pt; color: #666666;")
            entry = QLineEdit(str(CONFIG[k]))
            if isinstance(default_val, str):
                entry.setMinimumWidth(220)
                entry.setAlignment(Qt.AlignLeft)
                if k == 'MOBILE_SAM_MODEL_PATH':
                    entry.setPlaceholderText("留空则自动回退传统CV")
                elif k == 'NEW_PART_LABEL':
                    entry.setPlaceholderText("默认 NEW_part")
            else:
                entry.setFixedWidth(120)
                entry.setAlignment(Qt.AlignCenter)
                if k == 'USE_MOBILE_SAM':
                    entry.setPlaceholderText("0=关闭, 1=启用")
            entry.setStyleSheet("font-family: 'Consolas'; font-size: 10pt; background: #FFFFFF; border: 1px solid #CCC; border-radius: 4px;")
            self.param_vars[k] = entry
            card_layout.addWidget(lbl)
            card_layout.addWidget(lbl_default)
            if k == 'MOBILE_SAM_MODEL_PATH':
                row_path = QHBoxLayout()
                row_path.setContentsMargins(0, 0, 0, 0)
                row_path.setSpacing(8)
                row_path.addWidget(entry, 1)
                browse_btn = QPushButton("浏览")
                browse_btn.setFixedWidth(70)
                browse_btn.setStyleSheet("font-family: '微软雅黑'; font-size: 9pt; padding: 4px 6px;")
                browse_btn.clicked.connect(lambda checked=False, e=entry: self.choose_mobile_sam_model(e))
                row_path.addWidget(browse_btn)
                card_layout.addLayout(row_path)
            else:
                card_layout.addWidget(entry)
            row = index // 2
            col = index % 2
            grid.addWidget(card, row, col)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        scroll.setWidget(content)
        outer.addWidget(scroll)
        self.tabs.addTab(tab, tab_name)
    def choose_model(self):
        current_value = self.entry_model.text().strip()
        if current_value and os.path.exists(current_value):
            initial_dir = current_value if os.path.isdir(current_value) else os.path.dirname(current_value)
        else:
            initial_dir = self.dialog_start_dir
        path, _ = QFileDialog.getOpenFileName(self, "选择 模型B - 零件识别检测 权重", initial_dir, "Models (*.onnx *.xml *.pt);;All Files (*.*)")
        if path:
            if path.endswith('.xml'):
                path = os.path.dirname(path)
            self.entry_model.setText(path)
            self.try_lock_imgsz_from_selected_model()
    def choose_mobile_sam_model(self, target_entry=None):
        entry = target_entry if target_entry is not None else self.param_vars.get('MOBILE_SAM_MODEL_PATH')
        if entry is None:
            return
        current_value = entry.text().strip()
        if current_value and os.path.exists(current_value):
            initial_dir = current_value if os.path.isdir(current_value) else os.path.dirname(current_value)
        else:
            initial_dir = self.dialog_start_dir
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 模型A - 分类区域选定 权重",
            initial_dir,
            "Models (*.pt *.onnx *.xml);;All Files (*.*)"
        )
        if path:
            entry.setText(path)
            self.try_lock_imgsz_from_selected_model()
    def try_lock_imgsz_from_selected_model(self):
        candidates = []
        if self.chk_model_det.isChecked():
            det_path = self.entry_model.text().strip()
            if det_path:
                candidates.append(det_path)
        if self.chk_model_a.isChecked():
            seg_path = self.entry_seg_model.text().strip()
            if seg_path:
                candidates.append(seg_path)
        for model_path in candidates:
            inferred = self.infer_imgsz_from_model_path(model_path)
            if inferred in (320, 416, 640):
                self.imgsz_combobox.setCurrentText(str(inferred))
                self.imgsz_combobox.setEnabled(False)
                self.imgsz_locked = True
                self.note_imgsz.setText(f"🔒 已自动识别并锁定模型训练尺寸: {inferred}。请确保该尺寸与模型训练图片一致。")
                return
        self.imgsz_combobox.setEnabled(True)
        self.imgsz_locked = False
        self.note_imgsz.setText("⚠️ 请务必将输入尺寸设置为与模型训练时使用的图片尺寸一致，否则可能导致检测结果偏移或性能下降。")
    def infer_imgsz_from_model_path(self, model_path):
        if not model_path or not os.path.exists(model_path):
            return None
        candidates = []
        try:
            from ultralytics import YOLO
            m = YOLO(model_path)
            candidates.extend(self._extract_imgsz_candidates_from_yolo(m))
        except Exception:
            pass
        if model_path.lower().endswith(('.pt', '.pth')):
            candidates.extend(self._infer_imgsz_from_pt_checkpoint(model_path))
        if model_path.lower().endswith('.onnx'):
            candidates.extend(self._infer_imgsz_from_onnx_file(model_path))
        for c in candidates:
            if isinstance(c, (list, tuple)) and len(c) > 0:
                c = c[0]
            if isinstance(c, (int, float)):
                return int(c)
            if isinstance(c, str):
                normalized = c.strip()
                if normalized.isdigit():
                    return int(normalized)
                import re
                m = re.search(r'\b(320|416|640)\b', normalized)
                if m:
                    return int(m.group(1))
        basename = os.path.basename(model_path)
        import re
        m = re.search(r'\b(320|416|640)\b', basename)
        if m:
            return int(m.group(1))
        return None
    def _extract_imgsz_candidates_from_yolo(self, model_obj):
        candidates = []
        if hasattr(model_obj, 'args'):
            candidates.extend(self._extract_imgsz_from_object(model_obj.args))
        if hasattr(model_obj, 'model') and hasattr(model_obj.model, 'args'):
            candidates.extend(self._extract_imgsz_from_object(model_obj.model.args))
        if hasattr(model_obj, 'yaml'):
            if isinstance(model_obj.yaml, dict):
                candidates.extend(self._extract_imgsz_from_object(model_obj.yaml))
            elif isinstance(model_obj.yaml, str):
                candidates.extend(self._extract_imgsz_from_object(model_obj.yaml))
        return candidates
    def _infer_imgsz_from_pt_checkpoint(self, model_path):
        candidates = []
        try:
            import torch
            checkpoint = torch.load(model_path, map_location='cpu')
            if isinstance(checkpoint, dict):
                for key in ('args', 'model', 'yaml', 'hyper', 'cfg'):
                    if key in checkpoint:
                        candidates.extend(self._extract_imgsz_from_object(checkpoint[key]))
                if 'yaml' in checkpoint and isinstance(checkpoint['yaml'], str):
                    candidates.extend(self._extract_imgsz_from_object(checkpoint['yaml']))
                if 'model' in checkpoint and isinstance(checkpoint['model'], dict):
                    candidates.extend(self._extract_imgsz_from_object(checkpoint['model']))
        except Exception:
            pass
        return candidates
    def _infer_imgsz_from_onnx_file(self, model_path):
        candidates = []
        try:
            import onnx
            model = onnx.load(model_path)
            if hasattr(model, 'metadata_props') and model.metadata_props is not None:
                for prop in model.metadata_props:
                    if prop.key in ('imgsz', 'image_size', 'imagesize', 'imgszs'):
                        candidates.append(prop.value)
            if model.graph is not None and model.graph.input is not None:
                for inp in model.graph.input:
                    if inp.type.tensor_type.shape is not None:
                        dims = [dim.dim_value for dim in inp.type.tensor_type.shape.dim if dim.dim_value > 0]
                        if len(dims) >= 2:
                            candidates.append(dims[-1])
                            candidates.append(dims[-2])
        except Exception:
            pass
        return candidates
    def _extract_imgsz_from_object(self, obj):
        if obj is None:
            return []
        if isinstance(obj, dict):
            return [obj.get(k) for k in ('imgsz', 'image_size', 'imagesize', 'imgszs') if k in obj]
        if isinstance(obj, str):
            if os.path.exists(obj):
                return self._extract_imgsz_from_text_file(obj)
            return [obj]
        attrs = []
        for k in ('imgsz', 'image_size', 'imagesize', 'imgszs'):
            if hasattr(obj, k):
                attrs.append(getattr(obj, k))
        return attrs
    def _extract_imgsz_from_text_file(self, file_path):
        candidates = []
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()
            for key in ('imgsz', 'image_size', 'imagesize', 'imgszs'):
                pattern = rf'{key}\s*[:=]\s*\[?\s*(\d+)'
                m = re.search(pattern, text, re.IGNORECASE)
                if m:
                    candidates.append(int(m.group(1)))
            if not candidates:
                m = re.search(r'\b(320|416|640)\b', text)
                if m:
                    candidates.append(int(m.group(1)))
        except Exception:
            pass
        return candidates
    def start_system(self):
        use_a = self.chk_model_a.isChecked()
        use_det = self.chk_model_det.isChecked()
        def _resolve_input(p):
            p = p.strip()
            if p and not os.path.isabs(p):
                cand = os.path.join(BASE_DIR, p)
                if os.path.exists(cand):
                    return cand
            return p

        path_a = _resolve_input(self.entry_seg_model.text()) if use_a else ""
        path_det = _resolve_input(self.entry_model.text()) if use_det else ""
        if not use_a and not use_det:
            QMessageBox.critical(self, "设置错误", "必须至少启用一个推理模型！")
            return
        if use_det and (not path_det or not os.path.exists(path_det)):
            QMessageBox.critical(self, "文件检查错误", f"找不到 Det 模型文件，请检查:\n{path_det}")
            return
        if use_a and (not path_a or not os.path.exists(path_a)):
            QMessageBox.critical(self, "文件检查错误", f"找不到 Seg 模型文件，请检查:\n{path_a}")
            return
        global YOLO_MODEL_PATH, USE_GPU
        YOLO_MODEL_PATH = path_det
        USE_GPU = self.chk_gpu.isChecked()
        for k, entry in self.param_vars.items():
            if k == 'MOBILE_SAM_MODEL_PATH':
                if use_a:
                    CONFIG['MOBILE_SAM_MODEL_PATH'] = path_a
                else:
                    CONFIG['MOBILE_SAM_MODEL_PATH'] = ""
            else:
                try:
                    if isinstance(entry, QComboBox):
                        raw_value = entry.currentText()
                    else:
                        raw_value = entry.text()
                    CONFIG[k] = coerce_config_value(k, raw_value)
                except ValueError:
                    pass
        try:
            with open(LAUNCHER_CONFIG_FILE, "w", encoding="utf-8") as f:        
                json.dump({
                    "last_model_path": self.entry_model.text(),
                    "last_seg_model_path": self.entry_seg_model.text(),
                    "last_cam_idx": self.cam_combobox.currentIndex(),
                    "last_use_gpu": USE_GPU,
                    "use_model_a": use_a,
                    "use_model_det": use_det
                }, f, ensure_ascii=False, indent=4)
        except Exception:
            pass
        self.selected_cam_index = self.cam_combobox.currentIndex()
        self.started = True
        self.close()
class EditPartDialog(QDialog):
    def __init__(self, cid, parent=None):
        super().__init__(parent)
        self.cid = cid
        self.setWindowTitle(f"编辑零件信息 (ID: {cid})")
        self.setFixedSize(300, 260)
        layout = QVBoxLayout(self)
        lbl_name = QLabel("零件名称:")
        lbl_name.setFont(QFont("微软雅黑", 10))
        self.name_edit = QLineEdit(DB_CACHE[cid]['name'])
        self.name_edit.setFont(QFont("微软雅黑", 10))
        layout.addWidget(lbl_name)
        layout.addWidget(self.name_edit)
        lbl_mat = QLabel("材质:")
        lbl_mat.setFont(QFont("微软雅黑", 10))
        self.mat_edit = QLineEdit(DB_CACHE[cid]['mat'])
        self.mat_edit.setFont(QFont("微软雅黑", 10))
        layout.addWidget(lbl_mat)
        layout.addWidget(self.mat_edit)
        lbl_stock = QLabel("实时库存修正:")
        lbl_stock.setFont(QFont("微软雅黑", 10))
        self.stock_edit = QLineEdit(str(DB_CACHE[cid]['stock']))
        self.stock_edit.setFont(QFont("微软雅黑", 10))
        layout.addWidget(lbl_stock)
        layout.addWidget(self.stock_edit)
        btn_save = QPushButton("💾 保存并应用")
        btn_save.setStyleSheet("background-color: #4CAF50; color: white; font-family: '微软雅黑'; font-size: 11pt; font-weight: bold; padding: 5px;")
        btn_save.clicked.connect(self.save_changes)
        layout.addSpacing(20)
        layout.addWidget(btn_save)
    def save_changes(self):
        try:
            new_stock = int(self.stock_edit.text())
            conn = sqlite3.connect(DB_PATH, timeout=10.0)
            cursor = conn.cursor()
            cursor.execute("UPDATE parts_info SET part_name=?, material=?, stock=? WHERE cls_id=?",
                           (self.name_edit.text(), self.mat_edit.text(), new_stock, self.cid))
            conn.commit()
            conn.close()
            DB_CACHE[self.cid]['name'] = self.name_edit.text()
            DB_CACHE[self.cid]['mat'] = self.mat_edit.text()
            DB_CACHE[self.cid]['stock'] = new_stock
            for template in DYNAMIC_TEMPLATES:
                if template['id'] == self.cid:
                    template['name'] = self.name_edit.text()
                    break
        except Exception:
            pass
        self.accept()
class IndustrialUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("智能视觉识别与柔性硬件联调系统")
        self.resize(1300, 800)
        self.setStyleSheet("""
            QMainWindow { background-color: #F0F0F0; }
            QLineEdit, QComboBox { min-height: 35px; padding: 5px; font-size: 11pt; border: 1px solid #CCC; border-radius: 4px; }
            QPushButton { min-height: 40px; font-size: 11pt; font-weight: bold; border-radius: 4px; }
            QTreeWidget::item { min-height: 35px; font-size: 11pt; }
            QSlider { min-height: 30px; }
            QLabel { font-size: 11pt; }
        """)
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.setHandleWidth(8)
        self.main_splitter.setStyleSheet("QSplitter::handle { background-color: #CCCCCC; }")
        main_layout.addWidget(self.main_splitter)
        # 左侧黑色视频区
        self.left_frame = QWidget()
        self.left_frame.setStyleSheet("background-color: black;")
        left_layout = QVBoxLayout(self.left_frame)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: black;")
        self.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        left_layout.addWidget(self.video_label)
        # 右侧面板 (适配宽度)
        self.right_frame = QWidget()
        self.right_frame.setMinimumWidth(250)
        self.right_frame.setStyleSheet("background-color: white;")
        right_layout = QVBoxLayout(self.right_frame)
        title_label = QLabel("数字孪生跟踪日志 (双击行修改)")
        title_label.setFont(QFont("微软雅黑", 14, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(title_label)
        right_layout.addSpacing(10)
        splitter = QSplitter(Qt.Vertical)
        # 上分支 - TreeView
        self.tree = QTreeWidget()
        self.tree.setColumnCount(4)
        self.tree.setHeaderLabels(("状态", "零件名称", "材质", "库存"))
        self.tree.header().setFont(QFont("微软雅黑", 11, QFont.Bold))
        self.tree.header().setSectionResizeMode(0, QHeaderView.Interactive)
        self.tree.header().setSectionResizeMode(1, QHeaderView.Stretch)
        self.tree.header().setSectionResizeMode(2, QHeaderView.Interactive)
        self.tree.header().setSectionResizeMode(3, QHeaderView.Interactive)
        self.tree.setColumnWidth(0, 80)
        self.tree.setColumnWidth(1, 280)
        self.tree.setColumnWidth(2, 120)
        self.tree.setColumnWidth(3, 60)
        self.tree.setStyleSheet("QTreeWidget { font-family: '微软雅黑'; font-size: 10pt; } QTreeWidget::item { height: 30px; }")
        self.tree.itemDoubleClicked.connect(self.on_tree_double_click)
        splitter.addWidget(self.tree)
        # 下分支 - Notebook
        self.notebook = QTabWidget()
        self.notebook.setDocumentMode(True)
        self.notebook.tabBar().setExpanding(True)
        self.notebook.setStyleSheet("""
            QTabWidget::pane {
                border-top: 2px solid #005A9E; 
            }
            QTabBar::tab {
                font-family: '微软雅黑';
                font-size: 11pt;
                font-weight: bold;
                min-height: 35px;
                padding: 5px 5px;
                margin-right: 2px;
                background-color: #E1DFDD;
                color: #333333;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
            }
            QTabBar::tab:selected {
                background-color: #005A9E;
                color: white;
            }
        """)
        # Tab 1: 相机控制
        self.tab_cam = QWidget()
        cam_layout = QVBoxLayout(self.tab_cam)
        cam_layout.setAlignment(Qt.AlignTop)
        self.lbl_exp = QLabel("曝光时间 (Exposure): 25000 μs")
        self.lbl_exp.setFont(QFont("微软雅黑", 9))
        self.slider_exp = QSlider(Qt.Horizontal)
        self.slider_exp.setRange(0, 100) # 0.0 ~ 1.0 mapped
        self.slider_exp.setValue(82)  # exp_val = log(25000/1000)/log(50000/1000) = log(25)/log(50) = 1.3979 / 1.6989 = 0.8228
        self.slider_exp.valueChanged.connect(self.update_camera_params)
        self.lbl_gain = QLabel("模拟增益 (Gain): 3.75")
        self.lbl_gain.setFont(QFont("微软雅黑", 9))
        self.slider_gain = QSlider(Qt.Horizontal)
        self.slider_gain.setRange(0, 100)
        self.slider_gain.setValue(57) # gain_val = log(3.75/1)/log(10/1) = log(3.75) = 0.5740 -> 57 
        self.slider_gain.valueChanged.connect(self.update_camera_params)        
        cam_layout.addWidget(self.lbl_exp)
        cam_layout.addWidget(self.slider_exp)
        cam_layout.addSpacing(10)
        cam_layout.addWidget(self.lbl_gain)
        cam_layout.addWidget(self.slider_gain)
        self.notebook.addTab(self.tab_cam, "📷 硬件控制")
        # Tab 2: 算法调优
        self.tab_algo = QWidget()
        algo_layout = QVBoxLayout(self.tab_algo)
        algo_scroll = QScrollArea()
        algo_scroll.setWidgetResizable(True)
        algo_scroll.setStyleSheet("border: none;")
        algo_content = QWidget()
        self.algo_form = QFormLayout(algo_content)
        self.algo_form.setHorizontalSpacing(20)
        self.algo_form.setVerticalSpacing(8)
        self.param_vars = {}
        self.add_param('YOLO_CONF_THRESH', "YOLO 基础置信度", 0.45)
        self.add_param('YOLO_IOU_THRESH', "YOLO NMS IoU阈值", 0.70)
        self.add_param('YOLO_AREA_MIN', "YOLO 最小检测面积", 200)
        self.add_param('YOLO_AREA_MAX_RATIO', "YOLO 最大检测面积比例", 0.4)
        self.add_param('TRACKER_REG_LINE_X', "🟢 免检注册线 X", 150)
        self.add_param('TRACKER_LOG_LINE_X', "🔵 最终判定落盘线 X", 150)        
        self.add_param('TRACKER_KILL_LINE_X', "🔴 秒杀销毁线 X", 30)
        self.add_param('TRACKER_MAX_DISAPPEAR', "目标丢失容忍基数", 5)
        self.add_param('TRACKER_IOU_THRESH', "帧间追踪 IoU 阈值", 0.25)
        self.add_param('TRACKER_VOTE_FRAMES', "确认目标所需帧数", 6)     
        self.chk_show_lines = QCheckBox("在监控画面中显示物理结界线 (绿/蓝/红线)")
        self.chk_show_lines.setChecked(True)
        self.chk_show_lines.setStyleSheet("font-family: '微软雅黑'; font-size: 9pt; font-weight: bold; color: #D2691E;")
        self.algo_form.addRow(self.chk_show_lines)
        self.chk_show_confidence = QCheckBox("在检测标签中显示置信度")
        self.chk_show_confidence.setChecked(True)
        self.chk_show_confidence.setStyleSheet("font-family: '微软雅黑'; font-size: 9pt; font-weight: bold; color: #107C10;")
        self.algo_form.addRow(self.chk_show_confidence)
        btn_apply = QPushButton("💾 保存并应用当前算法参数")
        btn_apply.setStyleSheet("background-color: #4CAF50; color: white; font-family: '微软雅黑'; font-size: 10pt; font-weight: bold; padding: 8px;")
        btn_apply.clicked.connect(self.apply_params)
        self.algo_form.addRow(btn_apply)
        algo_scroll.setWidget(algo_content)
        algo_layout.addWidget(algo_scroll)
        self.notebook.addTab(self.tab_algo, "⚙️ 算法调优")
        # Tab 3: 日志
        self.tab_log = QWidget()
        log_main_layout = QVBoxLayout(self.tab_log)
        self.log_scroll = QScrollArea()
        self.log_scroll.setWidgetResizable(True)
        self.log_content = QWidget()
        self.log_layout = QVBoxLayout(self.log_content)
        self.log_layout.setAlignment(Qt.AlignTop)
        self.log_scroll.setWidget(self.log_content)
        log_main_layout.addWidget(self.log_scroll)
        self.notebook.addTab(self.tab_log, "📜 识别日志")
        splitter.addWidget(self.notebook)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        right_layout.addWidget(splitter)
        self.main_splitter.addWidget(self.left_frame)
        self.main_splitter.addWidget(self.right_frame)
        self.main_splitter.setStretchFactor(0, 1)
        self.main_splitter.setStretchFactor(1, 0)
        self.main_splitter.setSizes([850, 450])
        self.last_drawn_id = -1
        self.last_time = time.time()
        self.smooth_fps = 30.0
        self.load_ui_data()
        # Qt 调度刷新 (5毫秒极速)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_loop)
        self.timer.start(5)
    def add_param(self, key, label_text, default_val):
        lbl = QLabel(f"{label_text} (默认: {default_val})")
        lbl.setFont(QFont("微软雅黑", 9))
        entry = QLineEdit(str(CONFIG.get(key, default_val)))
        entry.setFont(QFont("Consolas", 10))
        entry.setFixedWidth(80)
        self.param_vars[key] = entry
        self.algo_form.addRow(lbl, entry)
    def apply_params(self):
        success_count = 0
        for k, entry in self.param_vars.items():
            try:
                CONFIG[k] = coerce_config_value(k, entry.text())
                success_count += 1
            except ValueError:
                pass
        QMessageBox.information(self, "更新成功", f"成功应用了 {success_count}  项算法参数！\n参数已实时注入推理线程。")
    def update_camera_params(self):
        global hCam
        exp_val = self.slider_exp.value() / 100.0
        gain_val = self.slider_gain.value() / 100.0
        real_exp = 1000.0 * (50000.0 / 1000.0) ** exp_val
        real_gain = 1.0 * (10.0 / 1.0) ** gain_val
        self.lbl_exp.setText(f"曝光时间 (Exposure): {int(real_exp)} μs")        
        self.lbl_gain.setText(f"模拟增益 (Gain): {real_gain:.2f}")
        if hCam is not None:
            try:
                if hasattr(mv, 'CameraSetAeState'):
                    mv.CameraSetAeState(hCam, 0)
                if hasattr(mv, 'CameraSetExposureTime'):
                    mv.CameraSetExposureTime(hCam, ctypes.c_double(real_exp))
                if hasattr(mv, 'CameraSetAnalogGain'):
                    mv.CameraSetAnalogGain(hCam, ctypes.c_double(real_gain))
                if hasattr(mv, 'MVSetExposureTime'):
                    mv.MVSetExposureTime(hCam, ctypes.c_double(real_exp))
                if hasattr(mv, 'MVSetGain'):
                    mv.MVSetGain(hCam, ctypes.c_double(real_gain))
                elif hasattr(mv, 'MVSetAnalogGain'):
                    mv.MVSetAnalogGain(hCam, ctypes.c_double(real_gain))
            except Exception:
                pass
    def on_tree_double_click(self, item, column):
        iid = item.data(0, Qt.UserRole)
        if iid == "unknown_alert": return
        try:
            cid = int(iid)
            if cid not in DB_CACHE: return
            dialog = EditPartDialog(cid, self)
            dialog.exec_()
        except Exception:
            pass
    def keyPressEvent(self, event):
        if event.key() == Qt.Key_C:
            global current_bayer_idx
            # current_bayer_idx = (current_bayer_idx + 1) % len(bayer_formats)  
        super().keyPressEvent(event)
    def closeEvent(self, event):
        data_bus.running = False
        time.sleep(0.5)
        event.accept()
    def load_ui_data(self):
        self.tree.clear()
        for cid, data in sorted(DB_CACHE.items()):
            if cid in IGNORE_YOLO_CLASSES: continue
            item = QTreeWidgetItem(["-", data['name'], data['mat'], str(data['stock'])])
            item.setData(0, Qt.UserRole, str(cid))
            color = QColor(136, 136, 136) # Default Grey #888888
            for i in range(4):
                item.setForeground(i, color)
                font = QFont("微软雅黑", 10)
                item.setFont(i, font)
            self.tree.addTopLevelItem(item)
    def update_loop(self):
        # 1. 异步日志更新
        while not LOG_QUEUE.empty():
            try:
                log_item = LOG_QUEUE.get_nowait()
                entry_frame = QFrame()
                entry_frame.setStyleSheet("QFrame { background-color: white; border: 1px solid #CCCCCC; border-radius: 6px; margin-bottom: 3px; padding: 5px; }")
                e_layout = QHBoxLayout(entry_frame)
                e_layout.setContentsMargins(10, 8, 10, 8)
                lbl_img = QLabel()
                if log_item['feat_path'] != "N/A" and os.path.exists(log_item['feat_path']):
                    pixmap = QPixmap(log_item['feat_path']).scaled(60, 60, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                else:
                    pixmap = QPixmap(60, 60)
                    pixmap.fill(QColor(200, 200, 200))
                lbl_img.setPixmap(pixmap)
                e_layout.addWidget(lbl_img)
                cls_name = DB_CACHE.get(log_item['cls_id'], {}).get('name', f"类别 {log_item['cls_id']}")
                info_text = f"⏰ 时间: {log_item['time']}\n🏷️ 类型: {cls_name}\n🎯 置信度: {log_item['conf']:.2%}"
                lbl_text = QLabel(info_text)
                lbl_text.setFont(QFont("微软雅黑", 10))
                lbl_text.setStyleSheet("border: none; line-height: 140%;")
                e_layout.addWidget(lbl_text, 1)
                self.log_layout.insertWidget(0, entry_frame) # 在顶端插入       
                # 限制50条
                while self.log_layout.count() > 50:
                    widget = self.log_layout.itemAt(self.log_layout.count()-1).widget()
                    if widget: widget.deleteLater()
            except queue.Empty:
                break
        # 2. 渲染计算
        if data_bus.frame is not None and getattr(self, 'last_drawn_id', -1) != data_bus.frame_id:
            self.last_drawn_id = data_bus.frame_id
            curr_time = time.time()
            instant_fps = 1.0 / (curr_time - self.last_time) if curr_time != self.last_time else 30.0
            if instant_fps > 120.0: instant_fps = 120.0
            self.smooth_fps = 0.8 * self.smooth_fps + 0.2 * instant_fps
            fps = self.smooth_fps
            self.last_time = curr_time
            w_win = self.left_frame.width()
            h_win = self.left_frame.height()
            if w_win > 10 and h_win > 10:
                frame_h, frame_w = data_bus.frame.shape[:2]
                img_ratio = frame_w / frame_h
                win_ratio = w_win / h_win
                if win_ratio > img_ratio:
                    new_h = h_win
                    new_w = int(new_h * img_ratio)
                else:
                    new_w = w_win
                    new_h = int(new_w / img_ratio)
                # Qt高速缩放和融合
                resized_frame = cv2.resize(data_bus.frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                scale_x = new_w / frame_w
                scale_y = new_h / frame_h
                def get_area(od):
                    return (od['bbox'][2] - od['bbox'][0]) * (od['bbox'][3] - od['bbox'][1])
                # 将列表转为 tuple 形成安全快照，并限制最多只画屏幕最大的前 50 个框防止 UI 渲染崩溃
                safe_snapshot = tuple(data_bus.tracked_objects) 
                sorted_objs = sorted(safe_snapshot, key=lambda x: get_area(x[1]), reverse=True)[:50]
                if len(sorted_objs) > 0:
                    overlay = resized_frame.copy()
                    for oid, od in sorted_objs:
                        if od.get('disappeared', 0) > 12: continue
                        if 'mask' in od and od['mask'] is not None:
                            try:
                                cid = od['confirmed_cls'] if od['is_locked'] else 0 
                                if not od['is_locked']: color = (150, 150, 150)     
                                elif cid in IGNORE_YOLO_CLASSES: color = (100, 100, 100)
                                elif cid >= 11: color = (0, 140, 255)
                                else: color = COLORS[cid % len(COLORS)]
                                dt = data_bus.frame_time - od.get('last_capture_time', data_bus.frame_time)
                                if dt < 0 or dt > 0.8: dt = 0
                                vx, vy = od.get('vx', 0.0), od.get('vy', 0.0)       
                                mask_pts = np.asarray(od['mask'], dtype=np.float32).copy()
                                mask_pts[:, 0] += vx * dt; mask_pts[:, 1] += vy * dt
                                mask_scaled = np.round(mask_pts * [scale_x, scale_y]).astype(np.int32).reshape((-1, 1, 2))
                                is_known_part = od['is_locked'] and cid >= 0 and cid < 11 and cid not in IGNORE_YOLO_CLASSES
                                if is_known_part:
                                    cv2.polylines(overlay, [mask_scaled], True, color=color, thickness=3)
                                else:
                                    cv2.fillPoly(overlay, [mask_scaled], color=color)
                                    cv2.polylines(overlay, [mask_scaled], True, color=color, thickness=2)
                            except Exception:
                                continue
                    resized_frame = cv2.addWeighted(overlay, 0.4, resized_frame, 0.6, 0)
                # 转QImage使用QPainter进行最终渲染
                rgb_image = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)      
                h, w, ch = rgb_image.shape
                bytes_per_line = ch * w
                qt_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
                # 开始绘制覆盖物
                painter = QPainter(qt_img)
                painter.setRenderHint(QPainter.Antialiasing)
                # 绘制 FPS
                painter.setFont(QFont("微软雅黑", 20, QFont.Bold))
                painter.setPen(QColor(0, 255, 0))
                painter.drawText(20, 40, f"FPS: {fps:.1f}")
                # 绘制检测线
                if self.chk_show_lines.isChecked():
                    reg_x = int(CONFIG['TRACKER_REG_LINE_X'] * scale_x)
                    log_x = int(frame_w * 2.0 / 5.0 * scale_x)
                    kill_x = int(CONFIG['TRACKER_KILL_LINE_X'] * scale_x)       
                    painter.setFont(QFont("微软雅黑", 10))
                    painter.setPen(QPen(QColor(0, 255, 0), 3))
                    painter.drawLine(reg_x, 0, reg_x, new_h)
                    painter.drawText(reg_x + 5, 20, "Registration Line")        
                    painter.setPen(QPen(QColor(0, 191, 255), 3))
                    painter.drawLine(log_x, 0, log_x, new_h)
                    painter.drawText(log_x + 5, 40, "Log & DB Line")
                    painter.setPen(QPen(QColor(255, 0, 0), 3))
                    painter.drawLine(kill_x, 0, kill_x, new_h)
                    painter.drawText(kill_x + 5, 60, "Kill Line")
                active_cids = set()
                unknown_locked = False
                bbox_pen_width = 5
                # 绘制 BBox
                for oid, od in sorted_objs:
                    if od.get('disappeared', 0) > 3:
                        if od['is_locked']:
                            active_cids.add(od['confirmed_cls'])
                        continue
                    dt = data_bus.frame_time - od.get('last_capture_time', data_bus.frame_time)
                    if dt < 0 or dt > 0.8: dt = 0
                    vx, vy = od.get('vx', 0.0), od.get('vy', 0.0)
                    ext_x1 = od['bbox'][0] + vx * dt
                    ext_y1 = od['bbox'][1] + vy * dt
                    ext_x2 = od['bbox'][2] + vx * dt
                    ext_y2 = od['bbox'][3] + vy * dt
                    x1, y1 = int(ext_x1 * scale_x), int(ext_y1 * scale_y)       
                    x2, y2 = int(ext_x2 * scale_x), int(ext_y2 * scale_y)       
                    painter.setFont(QFont("微软雅黑", 10))
                    fm = QFontMetrics(painter.font())
                    # 已训练零件：画框和标签；未训练零件（cid == -2或cid>=11）仅仅提取显示其边缘轮廓，不画框
                    # 既然需要原始标注效果，已识别与未识别全部恢复统一样式：带边框，且沿用标准标签
                    is_untrained_id = od['is_locked'] and (od['confirmed_cls'] == -2 or od['confirmed_cls'] >= 11)
                    # 如果在 DB_CACHE 中被修改过名字，我们就不再视它为“纯未知橙色”，而是给他彩色
                    is_untrained = is_untrained_id and (od['confirmed_cls'] not in DB_CACHE or str(DB_CACHE[od['confirmed_cls']].get('name', '')).lower().startswith('new_part'))
                    # 只显示高置信度的检测框
                    conf = 0.0
                    if 'cls_history' in od and len(od['cls_history']) > 0:
                        conf = od['cls_history'][-1][1]  # 获取最新一帧的置信度
                    elif 'votes' in od and len(od['votes']) > 0:
                        conf = od['votes'][-1][1]
                    
                    min_conf = CONFIG.get('MIN_CONFIDENCE_FOR_DISPLAY', 0.25)
                    if not od['is_locked'] and conf < min_conf:
                        continue

                    if not od['is_locked']:
                        painter.setPen(QPen(QColor(150, 150, 150), bbox_pen_width))
                        painter.drawRect(x1, y1, x2 - x1, y2 - y1)
                        txt = f"Detecting {od['age']}/{int(CONFIG.get('TRACKER_VOTE_FRAMES', 6))}..."
                        bw = fm.width(txt) + 12
                        bh = fm.height() + 12
                        painter.fillRect(x1, y1, bw, bh, QColor(150, 150, 150))
                        painter.setPen(QColor(255, 255, 255))
                        painter.drawText(x1 + 6, y1 + fm.ascent() + 6, txt)
                    else:
                        cid = od['confirmed_cls']
                        if cid in IGNORE_YOLO_CLASSES:
                            painter.setPen(QPen(QColor(100, 100, 100), bbox_pen_width))
                            painter.drawRect(x1, y1, x2 - x1, y2 - y1)
                        else:
                            active_cids.add(cid)
                            if cid == -2:
                                color = QColor(255, 50, 50) # 红色给“可疑物”
                                name = "可疑物"
                                txt = f"[#{oid}] {name}"
                            elif is_untrained:
                                color = QColor(255, 140, 0) # 橙色未命名的New_Part
                                name = resolve_part_display_name(cid, oid)
                                txt = f"[#{oid}] {name}"
                            else:
                                b, g, r = COLORS[cid % len(COLORS)]
                                color = QColor(r, g, b)
                                cname = DB_CACHE.get(cid, {}).get('name', f"Class {cid}")
                                txt = f"[#{oid}] {cname}"
                            # 统一绘制边框及头部标签
                            painter.setPen(QPen(color, bbox_pen_width))
                            painter.drawRect(x1, y1, x2 - x1, y2 - y1)
                            painter.setFont(QFont("微软雅黑", 12))
                            fm2 = QFontMetrics(painter.font())
                            conf_text = f"{conf * 100:.1f}%"
                            if self.chk_show_confidence.isChecked():
                                painter.setFont(QFont("微软雅黑", 10, QFont.Bold))
                                fm_conf = QFontMetrics(painter.font())
                                label_w = max(fm2.width(txt), fm_conf.width(conf_text)) + 16
                                label_h = fm2.height() + fm_conf.height() + 18
                                painter.fillRect(x1, y1, label_w, label_h, color)
                                painter.setPen(QColor(255, 255, 255))
                                painter.setFont(QFont("微软雅黑", 12))
                                painter.drawText(x1 + 8, y1 + fm2.ascent() + 8, txt)
                                if conf >= 0.80:
                                    conf_color = QColor(180, 255, 180)
                                elif conf >= 0.60:
                                    conf_color = QColor(255, 255, 180)
                                else:
                                    conf_color = QColor(255, 180, 180)
                                painter.setFont(QFont("微软雅黑", 10, QFont.Bold))
                                painter.setPen(conf_color)
                                painter.drawText(x1 + 8, y1 + fm2.height() + fm_conf.ascent() + 12, conf_text)
                            else:
                                painter.fillRect(x1, y1, fm2.width(txt) + 16, fm2.height() + 12, color)
                                painter.setPen(QColor(255, 255, 255))
                                painter.drawText(x1 + 8, y1 + fm2.ascent() + 8, txt)
                painter.end()
                self.video_label.setPixmap(QPixmap.fromImage(qt_img))
                # 先扫描一遍，发现新零件立马加进去
                existing_cids = {int(self.tree.topLevelItem(i).data(0, Qt.UserRole)) for i in range(self.tree.topLevelItemCount()) if self.tree.topLevelItem(i).data(0, Qt.UserRole) != "unknown_alert"}
                for cid in sorted(DB_CACHE.keys()):
                    if cid in IGNORE_YOLO_CLASSES: continue
                    if cid not in existing_cids:
                        d = DB_CACHE[cid]
                        i_lbls = ["-", str(d.get('name', '未命名')), str(d.get('mat', '')), str(d.get('stock', 0))]
                        new_item = QTreeWidgetItem(i_lbls)
                        new_item.setData(0, Qt.UserRole, str(cid))
                        for col in range(4):
                            new_item.setForeground(col, QColor(136, 136, 136))
                            new_item.setFont(col, QFont("微软雅黑", 10))
                        self.tree.addTopLevelItem(new_item)
                # 同步树数据状态
                for i in range(self.tree.topLevelItemCount()):
                    item = self.tree.topLevelItem(i)
                    iid = item.data(0, Qt.UserRole)
                    if iid == "unknown_alert": continue
                    cid = int(iid)
                    stock = DB_CACHE.get(cid, {}).get('stock', 0)
                    c_name = str(DB_CACHE.get(cid, {}).get('name', '未命名'))
                    c_mat = str(DB_CACHE.get(cid, {}).get('mat', ''))
                    if cid in active_cids:
                        status = "● 归档中.." if cid >= 11 else "● 已锁定"
                        is_edited = (cid in DB_CACHE) and not str(DB_CACHE[cid].get('name', '')).lower().startswith('new_part')
                        if cid >= 11 and not is_edited:
                            active_color = QColor(255, 140, 0) # 未自定义名字之前为橙色
                        else:
                            b, g, r = COLORS[cid % len(COLORS)]
                            active_color = QColor(r, g, b)
                        active_font = QFont("微软雅黑", 10, QFont.Bold)
                        if item.text(0) != status or item.text(1) != c_name or item.text(2) != c_mat or item.text(3) != str(stock) or item.foreground(0) != active_color:
                            item.setText(0, status)
                            item.setText(1, c_name)
                            item.setText(2, c_mat)
                            item.setText(3, str(stock))
                            for col in range(4):
                                item.setForeground(col, active_color)
                                item.setFont(col, active_font)
                    else:
                        default_color = QColor(136, 136, 136) # #888888
                        default_font = QFont("微软雅黑", 10)
                        if item.text(0) != "-" or item.text(1) != c_name or item.text(2) != c_mat or item.text(3) != str(stock) or item.foreground(0) != default_color:
                            item.setText(0, "-")
                            item.setText(1, c_name)
                            item.setText(2, c_mat)
                            item.setText(3, str(stock))
                            for col in range(4):
                                item.setForeground(col, default_color)
                                item.setFont(col, default_font)
if __name__ == "__main__":
    import cv2
    from PyQt5.QtWidgets import QApplication, QMessageBox
    from PyQt5.QtCore import Qt
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    app = QApplication(sys.argv)
    launcher = LauncherUI()
    launcher.show()
    app.exec_()
    if not launcher.started:
        sys.exit(0)
    from ultralytics import YOLO
    import torch
    def infer_yolo_task_from_path(model_path):
        lower = str(model_path).lower()
        if any(token in lower for token in ('seg', 'segment')):
            return 'segment'
        if any(token in lower for token in ('cls', 'classify', 'classification')):
            return 'classify'
        if 'pose' in lower:
            return 'pose'
        if 'obb' in lower:
            return 'obb'
        return 'detect'
    def load_optimized_model(model_path):
        if not model_path or not os.path.exists(model_path):
            print(f"⚠️ 找不到模型: {model_path}")
            return None, False
        try:
            # 通过文件名或模型 metadata 推断任务类型，避免在 Windows7 上重复弹出 task guess 警告
            task_hint = infer_yolo_task_from_path(model_path)
            m = YOLO(model_path, task=task_hint)
            real_task = getattr(m, 'task', None) or task_hint or 'detect'
            is_pt = str(model_path).endswith('.pt')
            if is_pt:
                import platform
                if sys.platform == 'win32' and platform.win32_ver()[0] == '7':
                    pass
                else:
                    try:
                        ov_dir = model_path.replace('.pt', '_openvino_model/')
                        if os.path.exists(ov_dir):
                            m = YOLO(ov_dir, task=real_task)
                            is_pt = False
                        else:
                            ov_path = m.export(format='openvino')
                            m = YOLO(ov_path, task=real_task)
                            is_pt = False
                    except Exception:
                        is_pt = True
            
            # CPU优化设置
            if not USE_GPU and is_pt:
                # 在CPU上禁用半精度以避免NaN问题
                m.model.half() if CONFIG.get('ENABLE_HALF_PRECISION', False) else m.model.float()
                # 设置CPU线程数
                m.model.cpu()
                torch.set_num_threads(CONFIG.get('CPU_THREADS', 4))
            elif USE_GPU and is_pt:
                if torch.cuda.is_available():
                    m.to('cuda')
                else:
                    m.to('cpu')
            elif is_pt:
                m.to('cpu')
            return m, is_pt
        except Exception as e:
            print(f" 模型加载失败 {model_path}: {e}")
            return None, False
    det_path = YOLO_MODEL_PATH
    seg_path = str(CONFIG.get('MOBILE_SAM_MODEL_PATH', ''))
    model_B, is_pt_B = load_optimized_model(det_path)
    model_A, is_pt_A = load_optimized_model(seg_path)
    if model_B:
        model_class_names = model_B.names
    elif model_A:
        model_class_names = model_A.names
    else:
        model_class_names = {}
    model_class_count = len(model_class_names)
    IGNORE_YOLO_CLASSES = []
    cam_choice = launcher.selected_cam_index
    if cam_choice == 0:
        if mv is None:
            QMessageBox.critical(None, "驱动缺失", "未加载 MVGigE.dll 工业相机驱动。请将 MVGigE.dll 放入项目根目录，或改用 Webcam 摄像头模式。")
        elif mv.MVInitLib() == 0:
            mv.MVUpdateCameraList()
            temp_cam = ctypes.c_void_p()
            if mv.MVOpenCamByIndex(0, ctypes.byref(temp_cam)) == 0:
                hCam = temp_cam
                if hasattr(mv, 'MVSetPacketSize'):
                    mv.MVSetPacketSize.argtypes = [ctypes.c_void_p, ctypes.c_int]
                    mv.MVSetPacketSize.restype = ctypes.c_int
                    mv.MVSetPacketSize(hCam, 8192)
                if hasattr(mv, 'MVSetPacketDelay'):
                    mv.MVSetPacketDelay.argtypes = [ctypes.c_void_p, ctypes.c_int]
                    mv.MVSetPacketDelay.restype = ctypes.c_int
                    mv.MVSetPacketDelay(hCam, 300)
                if hasattr(mv, 'MVSetExposureAuto'):
                    mv.MVSetExposureAuto.argtypes = [ctypes.c_void_p, ctypes.c_int]
                    mv.MVSetExposureAuto.restype = ctypes.c_int
                    mv.MVSetExposureAuto(hCam, 0)
                if hasattr(mv, 'MVSetFrameRate'):
                    mv.MVSetFrameRate.argtypes = [ctypes.c_void_p, ctypes.c_double]
                    mv.MVSetFrameRate.restype = ctypes.c_int
                    mv.MVSetFrameRate(hCam, ctypes.c_double(45.0))
                if hasattr(mv, 'MVSetTriggerMode'):
                    mv.MVSetTriggerMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
                    mv.MVSetTriggerMode.restype = ctypes.c_int
                    mv.MVSetTriggerMode(hCam, ctypes.c_int(0))
                w, h = ctypes.c_int(), ctypes.c_int()
                mv.MVGetWidth.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
                mv.MVGetHeight.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
                mv.MVGetWidth(hCam, ctypes.byref(w))
                mv.MVGetHeight(hCam, ctypes.byref(h))
                threading.Thread(target=bayer_decode_thread, daemon=True).start()
                mv.MVStartGrab.argtypes = [ctypes.c_void_p, type(global_stream_callback), ctypes.c_void_p]
                mv.MVStartGrab.restype = ctypes.c_int
                mv.MVStartGrab(hCam, global_stream_callback, 0)
                # ==== 启动前：初始化并缓存本地 SQLite 数据库 ====
                init_database_cache()
                threading.Thread(target=ai_thread, args=(w.value, h.value), daemon=True).start()
                gui = IndustrialUI()
                gui.showMaximized()
                app.exec_()
                mv.MVStopGrab(hCam)
                mv.MVCloseCam(hCam)
            else:
                QMessageBox.critical(None, "错误", "无法打开工业相机 (索引0)")
        else:
            QMessageBox.critical(None, "错误", "MVInitLib SDK初始化失败")
    else:
        cv2_cam_id = cam_choice - 1
        cap_val = cv2.VideoCapture(cv2_cam_id, cv2.CAP_DSHOW)
        if not cap_val.isOpened():
            cap_val = cv2.VideoCapture(cv2_cam_id)
        if cap_val.isOpened():
            w = int(cap_val.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap_val.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap_val.release()
            threading.Thread(target=webcam_thread_func, args=(cv2_cam_id,), daemon=True).start()
            # ==== 启动前：初始化并缓存本地 SQLite 数据库 ====
            init_database_cache()
            threading.Thread(target=ai_thread, args=(w, h), daemon=True).start()
            gui = IndustrialUI()
            gui.showMaximized()
            app.exec_()
        else:
            QMessageBox.critical(None, "错误", f"无法打开 Webcam {cv2_cam_id}")
