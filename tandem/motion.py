import cv2
import numpy as np
from scipy.spatial import cKDTree

LAGS = {10: (0, 4, 8, 12), 25: (0, 10, 20, 30)}  # 按帧率换算相同的回溯时长
SIZE = (360, 240)
GRID = np.mgrid[16:216:6, 8:352:6][::-1].reshape(2, -1).T.copy().astype(np.float32)
PATCH = np.mgrid[-8:24:2, -8:8:2][::-1].reshape(2, -1).T.copy().astype(np.float32)
LK = dict(winSize=(13, 13), maxLevel=2)
LIMIT = 640  # 每帧跟踪的点数上限
KEEP = 32  # 每帧保留的轨迹数
QUANTILE = 0.995


def read_gray(path):
    gray = cv2.imread(str(path), 0)
    if (gray.shape[1], gray.shape[0]) != SIZE:
        gray = cv2.resize(gray, SIZE, interpolation=cv2.INTER_AREA)
    return gray


def sample(image, centers):
    return cv2.remap(image, centers[:, None, :] + PATCH, None, cv2.INTER_LINEAR).astype(
        np.float32
    )


def proposals(images, lags):
    contrast = cv2.boxFilter(
        cv2.absdiff(images[0], images[1]), cv2.CV_32F, (16, 32), anchor=(8, 8)
    )
    grid = GRID.astype(int)
    values = contrast[grid[:, 1], grid[:, 0]]
    points = [GRID[np.argsort(values, kind="stable")[-LIMIT:]]]
    valid = np.ones(LIMIT, bool)
    for current, past in zip(images, images[1:]):
        prev, status, _ = cv2.calcOpticalFlowPyrLK(
            current, past, points[-1], None, **LK
        )
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(past, current, prev, None, **LK)
        valid &= (status & reverse).ravel().astype(bool)
        valid &= (
            np.linalg.norm(back - points[-1], axis=1) <= 1
        )  # 往返误差不超过一个像素
        valid &= ((prev >= [8, 8]) & (prev < [352, 216])).all(1)
        points.append(prev)
    trajectory = np.stack(points, 1)
    speed = np.linalg.norm(trajectory[:, 0] - trajectory[:, -1], axis=1) / max(lags)
    valid &= speed > 0
    rows = np.zeros((KEEP, 11), np.float32)
    if not valid.any():
        return rows
    trajectory, speed = trajectory[valid], speed[valid]
    target = sample(images[0], trajectory[:, 0])
    moving, stationary = np.zeros_like(target), np.zeros_like(target)
    for step, past in enumerate(images[1:], 1):
        moving += np.abs(target - sample(past, trajectory[:, step]))
        stationary += np.abs(target - sample(past, trajectory[:, 0]))

    def halves(error):  # 上下两半分别计算平均残差
        return error.reshape(len(error), 2, -1).mean(2) / (len(images) - 1)

    moving, stationary = halves(moving), halves(stationary)
    gain = (stationary - moving) / (stationary + moving + 1)
    coherent = speed * gain.min(1).clip(min=0)
    top = np.argsort(coherent)[-KEEP:]
    rows[: len(top)] = np.column_stack(
        (coherent[top], gain[top], trajectory[top].reshape(-1, 8))
    )
    return rows


def describe(grays, lags):
    rows = np.zeros((len(grays), KEEP, 11), np.float32)
    for index in range(max(lags), len(grays)):
        rows[index] = proposals([grays[index - lag] for lag in lags], lags)
    return rows


class MotionBank:
    def __init__(self, raw):
        self.scale = raw.std(0, dtype=np.float64, ddof=1)
        assert np.all(self.scale > 0)
        self.tree = cKDTree(raw / self.scale)

    def scores(self, rows):
        distance = self.tree.query(rows[..., :3] / self.scale)[0]
        distance[rows[..., 3] == 0] = 0
        return distance


def samples(records, lags):
    values = np.concatenate([rows[max(lags) :: 4].reshape(-1, 11) for rows in records])
    return values[values[:, 3] > 0, :3]


def calibrate(normal, lags):
    distances = []
    for name in normal:
        reference = samples([normal[other] for other in normal if other != name], lags)
        scores = MotionBank(reference).scores(normal[name])
        distances.extend(scores[max(lags) :].max(1))
    return float(np.quantile(distances, QUANTILE))


def alarms(scores, threshold):
    active = np.asarray(scores) > threshold
    return active & np.r_[False, active[:-1]]
