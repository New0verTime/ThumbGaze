import numpy as np
import cv2
import torch
import torch.nn as nn
import time
from src.model import L2CS_v2
from src.gaze_utils import prep_input_numpy, intersect_with_z0, gazeto3d, gazeto2d
from src.modified_oneEuroFilter import OneEuroFilter
class GazeCalibrator:
    def __init__(self, k=7, diversity_threshold=0.05):
        self.near = k
        self.diversity_threshold = diversity_threshold
        self.X_history = np.empty((0, 2), dtype=np.float32)
        self.Y_error_history = np.empty((0, 2), dtype=np.float32)
    def add_point(self, pred_gaze, true_gaze, alpha=0.5, z_threshold=3.0):
        pred_gaze = np.array(pred_gaze, dtype=np.float32)
        true_gaze = np.array(true_gaze, dtype=np.float32)
        current_error_vec = true_gaze - pred_gaze
        current_error_mag = np.linalg.norm(current_error_vec)
        n_points = len(self.X_history)
        if n_points >= self.near:
            dists = np.linalg.norm(self.X_history - pred_gaze, axis=1)
            nearest_idx = np.argsort(dists)[:self.near]
            nearby_errors = self.Y_error_history[nearest_idx]
            nearby_mags = np.linalg.norm(nearby_errors, axis=1)
            mean_mag = np.mean(nearby_mags)
            std_mag = np.std(nearby_mags) + 1e-6
            z_score = abs(current_error_mag - mean_mag) / std_mag
            if z_score > z_threshold:
                print(f"Outlier rejected (Mag Z-score: {z_score:.2f})")
                return False
        if n_points > 0:
            dists = np.linalg.norm(self.X_history - pred_gaze, axis=1)
            min_idx = np.argmin(dists)
            if dists[min_idx] < self.diversity_threshold:
                self.X_history[min_idx] = (1 - alpha) * self.X_history[min_idx] + alpha * pred_gaze
                self.Y_error_history[min_idx] = (1 - alpha) * self.Y_error_history[min_idx] + alpha * current_error_vec
                return True
        self.X_history = np.vstack([self.X_history, pred_gaze])
        self.Y_error_history = np.vstack([self.Y_error_history, current_error_vec])
        return True
    def get_correction(self, current_pred_gaze, k=100):
        n_points = len(self.X_history)
        if n_points == 0:
            return np.array([0.0, 0.0])

        dists = np.linalg.norm(self.X_history - current_pred_gaze, axis=1)

        # lấy k điểm gần nhất
        k = min(k, n_points)
        idx = np.argsort(dists)[:k]

        dists_k = dists[idx]
        errors_k = self.Y_error_history[idx]

        weights = 1.0 / (dists_k + 1e-6)

        weights /= np.sum(weights)
        return np.dot(weights, errors_k)
    def reset(self):
        self.X_history = np.empty((0, 2), dtype=np.float32)
        self.Y_error_history = np.empty((0, 2), dtype=np.float32)

class SimpleGazeProcessor:
    def __init__(self, weights_path, camera_matrix, dist_coeffs, screen_info, device='cuda'):
        self.device = device
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.screen_width = screen_info['width']
        self.screen_height = screen_info['height']
        self.screen_width_cm = screen_info['width_cm']
        self.screen_height_cm = screen_info['height_cm']
        self.object_points = np.array([
            [-70.801124, 25.670046, 44.142566],   # left ear
            [70.801124, 25.670046, 44.142566],    # right ear
            [-45.096768, -0.483773, 2.397029],    # left eye outer
            [-21.312858, 0.483773, -2.397029],    # left eye inner
            [21.312858, 0.483773, -2.397029],     # right eye inner
            [45.096768, -0.483773, 2.397029],     # right eye outer
            [0, 33.899140, -29.944448]            # nose tip
        ], dtype=np.float32)
        self.gaze_filter = OneEuroFilter(freq=30, mincutoff=0.18, beta=0.002, dcutoff=1.0)
        self.knn_calib = GazeCalibrator(k=7)
        self.calibration_frame_count = 5
        self.calibration_target = None
        self.calibration_samples = []
        self.prev_gaze = None
        self.prev_gaze_position = None
        self.model = L2CS_v2(num_bins=60)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        self.softmax = nn.Softmax(dim=1).to(self.device)
        self.idx_tensor = torch.FloatTensor([idx for idx in range(60)]).to(self.device)
        print("Khởi tạo thành công.")

    def start_calibration(self, cursor_pos):
        self.calibration_target = np.asarray(cursor_pos, dtype=np.float32)
        self.calibration_samples = []

    def estimate_gaze(self, frame, face_landmarks, is_calibrating=False, cursor_pos=None, return_angles=False):
        """
        Nhận frame, landmarks và trả về tọa độ (x, y) trên màn hình.
        Mỗi lần click hiệu chỉnh thu thập 5 frame gaze và thêm một mẫu trung bình vào KNN.
        """
        h, w, _ = frame.shape
        # 1. Trích xuất Landmark & Giải quyết PnP (Pose)
        landmark = np.array([
            (int(face_landmarks[234].x * w), int(face_landmarks[234].y * h)),
            (int(face_landmarks[454].x * w), int(face_landmarks[454].y * h)),
            (int(face_landmarks[33].x * w), int(face_landmarks[33].y * h)),
            (int(face_landmarks[133].x * w), int(face_landmarks[133].y * h)),
            (int(face_landmarks[362].x * w), int(face_landmarks[362].y * h)),
            (int(face_landmarks[263].x * w), int(face_landmarks[263].y * h)),
            (int(face_landmarks[4].x * w), int(face_landmarks[4].y * h)),
        ], dtype=np.float32)
        _, rvec, tvec = cv2.solvePnP(
            self.object_points, landmark, self.camera_matrix, self.dist_coeffs, flags=cv2.SOLVEPNP_EPNP
        )
        _, rvec, tvec = cv2.solvePnP(
            self.object_points, landmark, self.camera_matrix, self.dist_coeffs, 
            rvec, tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
        )
        R, _ = cv2.Rodrigues(rvec)
        object_point_cam = R @ self.object_points.T + tvec
        center = np.mean(object_point_cam, axis=1)
        distance = np.linalg.norm(center)
        xyz = np.array([
            (int(face_landmarks[33].x * w), int(face_landmarks[33].y * h), int(face_landmarks[33].z * w)),
            (int(face_landmarks[133].x * w), int(face_landmarks[133].y * h), int(face_landmarks[133].z * w)),
            (int(face_landmarks[362].x * w), int(face_landmarks[362].y * h), int(face_landmarks[362].z * w)),
            (int(face_landmarks[263].x * w), int(face_landmarks[263].y * h), int(face_landmarks[263].z * w)),
            (int(face_landmarks[61].x * w), int(face_landmarks[61].y * h), int(face_landmarks[61].z * w)),
            (int(face_landmarks[291].x * w), int(face_landmarks[291].y * h), int(face_landmarks[291].z * w)),
            (int(face_landmarks[159].x * w), int(face_landmarks[159].y * h), int(face_landmarks[159].z * w)),
            (int(face_landmarks[145].x * w), int(face_landmarks[145].y * h), int(face_landmarks[145].z * w)),
            (int(face_landmarks[386].x * w), int(face_landmarks[386].y * h), int(face_landmarks[386].z * w)),
            (int(face_landmarks[374].x * w), int(face_landmarks[374].y * h), int(face_landmarks[374].z * w)),
            (int(face_landmarks[468].x * w), int(face_landmarks[468].y * h), int(face_landmarks[468].z * w)),
            (int(face_landmarks[473].x * w), int(face_landmarks[473].y * h), int(face_landmarks[473].z * w)),
        ], dtype=np.float32)
        xyz = (R.T @ xyz.T).T
        L_width, L_height = np.linalg.norm(xyz[0] - xyz[1]), np.linalg.norm(xyz[6] - xyz[7])
        R_width, R_height = np.linalg.norm(xyz[2] - xyz[3]), np.linalg.norm(xyz[8] - xyz[9])
        EAR = ((L_height/L_width) + (R_height/R_width)) / 2
        PlMCA, PrMCA = (xyz[0] + xyz[1])/2, (xyz[2] + xyz[3])/2 
        Px = (((PlMCA[0] - xyz[10][0])/L_width) + ((PrMCA[0] - xyz[11][0])/R_width)) / 2
        Py = (((PlMCA[1] - xyz[10][1])/L_width) + ((PrMCA[1] - xyz[11][1])/R_width)) / 2
        S_mat = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 600/distance]])
        z_ax = center / distance
        y_ax = np.cross(z_ax, R[:, 0])
        y_ax = y_ax / np.linalg.norm(y_ax)
        x_ax = np.cross(y_ax, z_ax)
        x_ax = x_ax / np.linalg.norm(x_ax)
        R_mat = np.array([x_ax, y_ax, z_ax])
        C_mat = np.array([[960, 0, 112], [0, 960, 112], [0, 0, 1]])
        W_mat = np.dot(np.dot(C_mat, np.dot(S_mat, R_mat)), np.linalg.inv(self.camera_matrix))
        img = cv2.warpPerspective(frame, W_mat, (224, 224))
        img_tensor = prep_input_numpy(np.stack([img]), self.device)
        Px_t = torch.tensor([[Px]], dtype=torch.float32).to(self.device)
        Py_t = torch.tensor([[Py]], dtype=torch.float32).to(self.device)
        EAR_t = torch.tensor([[EAR]], dtype=torch.float32).to(self.device)
        with torch.no_grad():
            gaze_yaw, gaze_pitch = self.model(img_tensor, Px=Px_t, EAR=EAR_t, Py=Py_t)
            pitch_pred = torch.sum(self.softmax(gaze_pitch) * self.idx_tensor, dim=1) * 4 - 120
            yaw_pred = torch.sum(self.softmax(gaze_yaw) * self.idx_tensor, dim=1) * 4 - 120
            raw_pitch = pitch_pred.cpu().numpy()[0] * np.pi/180.0
            raw_yaw = yaw_pred.cpu().numpy()[0] * np.pi/180.0
            current_raw_gaze = np.array([raw_yaw, raw_pitch])
        if is_calibrating and cursor_pos is not None:
            target = np.asarray(cursor_pos, dtype=np.float32)
            if self.calibration_target is None or not np.array_equal(target, self.calibration_target):
                self.start_calibration(target)
        if self.calibration_target is not None:
            world_x = self.screen_width_cm/2 - (self.calibration_target[0] / self.screen_width) * self.screen_width_cm
            world_y = (self.calibration_target[1] / self.screen_height) * self.screen_height_cm + 0.5
            direction_world = (np.array([world_x, world_y, 0.0]) * 10) - center
            direction_world /= np.linalg.norm(direction_world)
            direction_cam = np.dot(R_mat, direction_world)
            true_yaw, true_pitch = gazeto2d(direction_cam)
            self.calibration_samples.append(
                np.array([raw_yaw, raw_pitch, true_yaw, true_pitch], dtype=np.float32)
            )
            if len(self.calibration_samples) == self.calibration_frame_count:
                mean_sample = np.mean(self.calibration_samples, axis=0)
                if self.knn_calib.add_point(mean_sample[:2], mean_sample[2:]):
                    print(f"Added Calibration Point. Buffer size: {len(self.knn_calib.X_history)}")
                self.calibration_target = None
                self.calibration_samples = []
            if return_angles:
                return raw_yaw, raw_pitch, true_yaw, true_pitch
        offset = self.knn_calib.get_correction(current_raw_gaze)
        calib_gaze = current_raw_gaze + offset
        x_val = gazeto3d(calib_gaze)
        tempp = np.dot(np.linalg.inv(R_mat), x_val)
        raw_intersection = intersect_with_z0(np.mean(object_point_cam, axis=1), tempp)
        gaze_x = int(min(max(self.screen_width*((self.screen_width_cm/2)-raw_intersection[0])/self.screen_width_cm, 0), self.screen_width))
        gaze_y = int(min(max(self.screen_height*(raw_intersection[1]-0.5)/self.screen_height_cm, 0), self.screen_height))
        raw_gaze_2d = np.array([gaze_x, gaze_y])
        if self.prev_gaze is not None:
            magnitude = np.linalg.norm(raw_gaze_2d - self.prev_gaze)
            _, alpha = self.gaze_filter(magnitude, time.time())
            if self.prev_gaze_position is not None:
                smoothed_gaze = raw_gaze_2d * alpha + self.prev_gaze_position * (1 - alpha)
            else:
                smoothed_gaze = raw_gaze_2d
            self.prev_gaze_position = smoothed_gaze
        else:
            smoothed_gaze = raw_gaze_2d
            self.prev_gaze_position = raw_gaze_2d
        self.prev_gaze = raw_gaze_2d
        return int(smoothed_gaze[0]), int(smoothed_gaze[1])