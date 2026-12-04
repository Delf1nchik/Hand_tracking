from __future__ import print_function

import json
import os
import socket
import struct
import sys
import time

import cv2
import numpy as np


def receive_exact(connection, size):
    chunks = []
    remaining = size
    while remaining:
        chunk = connection.recv(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_json(connection, data):
    payload = json.dumps(data, separators=(",", ":")).encode("utf-8")
    connection.sendall(struct.pack("!I", len(payload)) + payload)


def main():
    if len(sys.argv) != 3:
        raise RuntimeError("Usage: openpose_worker.py PORT OPENPOSE_ROOT")

    port = int(sys.argv[1])
    openpose_root = os.path.abspath(sys.argv[2])

    os.environ["PATH"] = (
        os.path.join(openpose_root, "bin")
        + os.pathsep
        + os.path.join(openpose_root, "bin", "x64", "Release")
        + os.pathsep
        + os.environ.get("PATH", "")
    )

    sys.path.append(
        os.path.join(
            openpose_root,
            "bin",
            "python",
            "openpose",
            "Release",
        )
    )
    import pyopenpose as op

    wrapper = op.WrapperPython()
    # Настраиваем OpenPose под GPU и более высокую скорость в реальном времени.
    # hand_detector=3 (body keypoints -> hand boxes) хорошо работает с телом,
    # но при плохой видимости плеч/локтей может терять кисть; при необходимости можно сравнить с 0.
    params = {
        "model_folder": os.path.join(openpose_root, "models"),
        "num_gpu": 1,
        "num_gpu_start": 0,
        "net_resolution": "-1x256",
        "hand": True,
        "hand_detector": 3,
        "hand_net_resolution": "256x256",
        "face": False,
        "render_pose": 0,
        "number_people_max": 1,
    }
    wrapper.configure(params)
    wrapper.start()

    connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    for attempt in range(100):
        try:
            connection.connect(("127.0.0.1", port))
            break
        except OSError:
            if attempt == 99:
                wrapper.stop()
                raise
            time.sleep(0.1)

    try:
        while True:
            header = receive_exact(connection, 4)
            if header is None:
                break

            frame_size = struct.unpack("!I", header)[0]
            if frame_size == 0:
                break

            encoded_frame = receive_exact(connection, frame_size)
            if encoded_frame is None:
                break

            frame = cv2.imdecode(
                np.frombuffer(encoded_frame, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if frame is None:
                send_json(connection, {"hands": []})
                continue

            datum = op.Datum()
            datum.cvInputData = frame
            wrapper.emplaceAndPop(op.VectorDatum([datum]))

            detected_hands = []
            keypoint_groups = datum.handKeypoints

            if keypoint_groups is not None:
                for hand_index, label in ((0, "Left"), (1, "Right")):
                    group = keypoint_groups[hand_index]
                    if group is None:
                        continue

                    group = np.asarray(group)
                    if group.ndim != 3 or group.shape[0] == 0:
                        continue

                    person_points = group[0]
                    if person_points.shape[0] != 21:
                        continue

                    points = [
                        [
                            float(point[0]),
                            float(point[1]),
                            float(point[2]),
                        ]
                        for point in person_points
                    ]

                    # Снижаем пороги видимости, чтобы кисть реже пропадала при поворотах и движении.
                    visible_points = sum(1 for point in points if point[2] >= 0.04)
                    any_strong_point = any(point[2] >= 0.12 for point in points)
                    if visible_points < 3 and not any_strong_point:
                        continue

                    detected_hands.append({
                        "label": label,
                        "points": points,
                    })

            send_json(connection, {"hands": detected_hands})

    finally:
        try:
            connection.close()
        except Exception:
            pass
        wrapper.stop()


if __name__ == "__main__":
    main()