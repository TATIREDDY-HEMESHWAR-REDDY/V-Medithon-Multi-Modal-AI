import threading, time, random
from collections import defaultdict
from .config import FEATURES
from .simulators import (
    ecg_hrm, bp_monitor, pulse_oximeter, skin_patch, resp_belt,
    face_cam, mic_audio, imu_motion, emg_patch, sleep_tracker, mobile_app
)
random.seed(42)
DEVICE_FUNCS = [
    ecg_hrm.read, bp_monitor.read, pulse_oximeter.read, skin_patch.read, resp_belt.read,
    face_cam.read, mic_audio.read, imu_motion.read, emg_patch.read, sleep_tracker.read, mobile_app.read
]
class IoTManager:
    def __init__(self):
        self.values = defaultdict(float)
        self.lock = threading.Lock()
        self.threads = []
        self.stop_event = threading.Event()
    def start(self):
        for fn in DEVICE_FUNCS:
            t = threading.Thread(target=self._device_loop, args=(fn,), daemon=True)
            self.threads.append(t)
            t.start()
    def stop(self):
        self.stop_event.set()
        for t in self.threads:
            t.join(timeout=1)
    def _device_loop(self, read_fn):
        while not self.stop_event.is_set():
            data = read_fn()
            with self.lock:
                self.values.update(data)
            time.sleep(random.uniform(0.5, 1.5))
    def latest_values(self):
        with self.lock:
            return {f: float(self.values.get(f, 0.0)) for f in FEATURES}
