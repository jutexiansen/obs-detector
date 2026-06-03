"""
aim.py — 鼠标吸附瞄准模块（PD 控制器）

P（比例）：误差越大 → 移动越快，追上目标
D（微分）：Kalman 估计的目标速度 → 阻尼，防止冲过头

D 项直接使用 tracker Kalman 滤波器已算好的 vx/vy（kf.x[4]/x[5]），
无需自己做误差差分，避免差分放大 YOLO 检测噪声。
"""

import math
import ctypes
import time
import mouse  # pip install mouse — 纯 ctypes，延迟 ~1ms

from config import (
    AIM_ENABLED, AIM_KP, AIM_KD, AIM_DEADZONE,
    AIM_MAX_STEP, AIM_HOLD_KEY, AIM_HOLD_ACTIVE,
)

# ── 瞄准按键 VK 码映射 ──────────────────────────────────────────────────────

_MOUSE_VK: dict[str, int] = {
    "left":   0x01,
    "right":  0x02,
    "middle": 0x04,
    "x1":     0x05,
    "x2":     0x06,
}

_HOLD_VK: dict[str, int] = {
    "shift":  0xA0,
    "ctrl":   0xA2,
    "alt":    0xA4,
}


def get_hold_vk() -> int | None:
    """返回 AIM_HOLD_KEY 对应的 VK 码（鼠标/键盘），未识别返回 None。"""
    k = AIM_HOLD_KEY.lower()
    return _MOUSE_VK.get(k) or _HOLD_VK.get(k)


def _is_aim_held() -> bool:
    """检查瞄准按键是否激活（由 main.py 主循环每帧调用）。"""
    if not AIM_HOLD_ACTIVE:
        return True
    vk = get_hold_vk()
    if vk is None:
        return True
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


# ── Aimer ────────────────────────────────────────────────────────────────────

class Aimer:
    def __init__(
        self,
        screen_w: int,
        screen_h: int,
        cap_w: int,
        cap_h: int,
    ):
        self._screen_w = screen_w
        self._screen_h = screen_h
        self.cap_w = cap_w
        self.cap_h = cap_h

        self._enabled  = AIM_ENABLED
        self._last_ts  = 0.0   # 上一帧时间戳，用于 dt 计算

    # ── 公开属性 ──────────────────────────────────────────────────────────────

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, v: bool):
        self._enabled = v

    def toggle(self):
        self._enabled = not self._enabled

    # ── 主接口 ────────────────────────────────────────────────────────────────

    def aim(self, detections: list) -> bool:
        """PD 控制器：移动鼠标到最近目标的 snap_point。

        P 项：snap_point 与屏幕中心的偏差 → 驱动力
        D 项：Kalman 估计的目标速度（det._vx/_vy）→ 阻尼

        返回是否执行了移动。
        """
        if not self._enabled or not _is_aim_held() or not detections:
            return False

        # dt：与上一帧的间隔（秒），首帧用 1/60 估算
        now = time.perf_counter()
        dt  = (now - self._last_ts) if self._last_ts > 0 else (1.0 / 60.0)
        self._last_ts = now
        dt = max(dt, 0.001)  # 防除零

        # detections 已按 distance_to_center 排序，[0] = 最近目标
        det = detections[0]
        sx, sy = det.snap_point

        # 截帧坐标 → 屏幕坐标
        rx = self._screen_w / self.cap_w
        ry = self._screen_h / self.cap_h
        screen_x = sx * rx
        screen_y = sy * ry

        # ── P 项：位置误差（屏幕像素）─────────────────────────────────────────
        err_x = screen_x - self._screen_w * 0.5
        err_y = screen_y - self._screen_h * 0.5

        # ── D 项：Kalman 速度（截帧 px/frame → 屏幕 px/s）────────────────────
        # det._vx/_vy 是 Kalman 滤波器估计的目标在截帧坐标系中的速度
        # 符号：err 缩小（目标靠近）→ vel 与 err 异号 → D 项反向 → 阻尼减速
        vel_x = det._vx * rx / dt  # 截帧 px/frame → 屏幕 px/s
        vel_y = det._vy * ry / dt

        # ── PD 输出 ────────────────────────────────────────────────────────────
        out_x = AIM_KP * err_x - AIM_KD * vel_x
        out_y = AIM_KP * err_y - AIM_KD * vel_y

        # 死区
        dist = math.hypot(out_x, out_y)
        if dist < AIM_DEADZONE:
            return False

        # 速度上限
        mx = int(out_x)
        my = int(out_y)
        if AIM_MAX_STEP > 0 and dist > AIM_MAX_STEP:
            scale = AIM_MAX_STEP / dist
            mx = int(out_x * scale)
            my = int(out_y * scale)

        # 移动
        mouse.move(mx, my, relative=True)
        return True
