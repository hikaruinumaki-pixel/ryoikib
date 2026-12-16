"""ex5-26.mp4 と ex9-26.mp4 のスナップしたフレームを求め、その差を出す。

処理は2段階に分かれている。
  1. 追跡（重い）: YOLO の track でヘルメットを追い、各フレームで
     「前のフレームからの移動量（px）」の一覧をキャッシュ（JSON）に保存する。
     conf / imgsz を変えない限り、2回目以降はキャッシュを読むだけ。
  2. 判定（軽い）: キャッシュから赤枠の数を数え直してスナップを判定する。
     MOVE_THRESHOLD などの判定パラメータは、追跡をやり直さずに何度でも試せる。

動画の表示や保存は行わない。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

YOLO_CONFIG_DIR = Path(__file__).resolve().parent / ".ultralytics"
YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG_DIR))

from ultralytics import YOLO


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "best260408.pt"

# ============================================================
# 動画ごとのパラメータ（ここを調整する）
# ============================================================
PARAMS = {
    "ex5-26.mp4": {
        # --- 追跡のパラメータ（変えると追跡をやり直す） ---
        "conf": 0.3,          # YOLO の信頼度しきい値
        "imgsz": 1280,        # YOLO の入力サイズ
        "min_area_ratio": 0.3,  # 面積が中央値のこの割合未満の枠は誤検出として除外
        # --- 判定のパラメータ（変えても追跡はやり直さない） ---
        "move_threshold": 4.0,   # 前のフレームからこのpx以上動いたら赤枠
        "team_moving_count": 3,  # 赤枠がこの数以上なら TEAM MOVING
        "stationary_frames": 30,  # スナップ前に STATIONARY が続くべきフレーム数
        "allowed_blips": 0,      # その30フレーム中に許す MOVING のフレーム数（ブレ対策）
        "confirm_frames": 1,     # スナップ後、MOVING がこのフレーム数続いたら確定
    },
    "ex9-26.mp4": {
        "conf": 0.3,
        "imgsz": 1280,
        "min_area_ratio": 0.3,
        "move_threshold": 2.0,   # カメラが遠いので小さめ
        "team_moving_count": 3,
        "stationary_frames": 30,
        "allowed_blips": 0,
        "confirm_frames": 1,
    },
}

# 目で見て確かめた「本当のスナップ」のフレーム番号（分かったら入れる。不明なら None）
TRUE_SNAP = {
    "ex5-26.mp4": None,
    "ex9-26.mp4": None,
}


def detection_is_helmet(class_name: str, use_class_filter: bool) -> bool:
    if not use_class_filter:
        return True
    normalized = class_name.lower().replace("_", " ").replace("-", " ")
    return any(word in normalized for word in ("helmet", "hardhat", "hard hat"))


# ------------------------------------------------------------
# 1. 追跡（重い処理）
# ------------------------------------------------------------
def cache_path(video_path: Path, p: dict) -> Path:
    name = (
        f"{video_path.stem}_conf{p['conf']}_imgsz{p['imgsz']}"
        f"_area{p['min_area_ratio']}_tracks.json"
    )
    return SCRIPT_DIR / ".snap_cache" / name


def track_video(video_path: Path, p: dict) -> dict:
    """各フレームの「前のフレームからの移動量」の一覧を返す（キャッシュがあれば読む）。"""
    cache = cache_path(video_path, p)
    if cache.exists():
        print(f"[{video_path.name}] キャッシュを使用: {cache.name}")
        return json.loads(cache.read_text(encoding="utf-8"))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"動画を開けません: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    model = YOLO(str(MODEL_PATH))  # 動画ごとに作り直して、追跡IDをリセットする
    names = model.names if isinstance(model.names, dict) else {}
    use_class_filter = any(detection_is_helmet(str(n), True) for n in names.values())

    prev_centers: dict[int, tuple[float, float]] = {}  # 前のフレームの id → 中心
    distances_per_frame: list[list[float]] = []  # フレームごとの移動量の一覧

    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1

            result = model.track(
                frame, persist=True, conf=p["conf"], imgsz=p["imgsz"],
                tracker="bytetrack.yaml", verbose=False,
            )[0]

            current_centers: dict[int, tuple[float, float]] = {}
            distances: list[float] = []
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0 and boxes.id is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy().astype(int)
                ids = boxes.id.cpu().numpy().astype(int)
                areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
                median_area = float(np.median(areas))

                for i, (x1, y1, x2, y2) in enumerate(xyxy):
                    name = str(names.get(int(cls_ids[i]), cls_ids[i]))
                    if not detection_is_helmet(name, use_class_filter):
                        continue
                    if areas[i] < median_area * p["min_area_ratio"]:
                        continue

                    track_id = int(ids[i])
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    current_centers[track_id] = (float(cx), float(cy))

                    # 前のフレームにも同じIDがあれば移動量を記録（なければ比べられない＝緑）
                    if track_id in prev_centers:
                        px, py = prev_centers[track_id]
                        distances.append(float(np.hypot(cx - px, cy - py)))

            prev_centers = current_centers
            distances_per_frame.append(distances)

            if frame_index % 50 == 0:
                print(f"[{video_path.name}] {frame_index}/{total} frames")
    finally:
        cap.release()

    data = {"fps": fps, "distances": distances_per_frame}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data), encoding="utf-8")
    print(f"[{video_path.name}] 追跡完了。キャッシュに保存: {cache.name}")
    return data


# ------------------------------------------------------------
# 2. スナップ判定（軽い処理）
# ------------------------------------------------------------
def red_counts(distances_per_frame: list[list[float]], move_threshold: float) -> list[int]:
    """各フレームの赤枠（move_threshold 以上動いたヘルメット）の数。"""
    return [sum(d >= move_threshold for d in ds) for ds in distances_per_frame]


def find_snaps(red: list[int], p: dict) -> list[int]:
    """スナップしたフレーム番号（1始まり）の一覧を返す。

    フレーム f がスナップ ⇔
      ・f が TEAM MOVING（赤枠が team_moving_count 個以上）
      ・f の直前 stationary_frames フレームのうち、MOVING は allowed_blips 個以下
      ・f から confirm_frames フレーム続けて MOVING
    allowed_blips=0, confirm_frames=1 なら ex7.py と同じ定義になる。
    """
    moving = [r >= p["team_moving_count"] for r in red]
    n = len(moving)
    need = p["stationary_frames"]
    snaps: list[int] = []
    f = need  # 0始まりの添字。直前に need フレーム必要
    while f < n:
        window = moving[f - need:f]
        confirmed = all(moving[f:f + p["confirm_frames"]]) and f + p["confirm_frames"] <= n
        if moving[f] and not window[-1] and sum(window) <= p["allowed_blips"] and confirmed:
            snaps.append(f + 1)  # フレーム番号は1始まり
            f += need  # 同じスナップを二重に数えない
        else:
            f += 1
    return snaps


def analyze(video_name: str, data: dict, p: dict) -> int | None:
    red = red_counts(data["distances"], p["move_threshold"])
    snaps = find_snaps(red, p)
    fps = data["fps"]
    if not snaps:
        print(f"[{video_name}] スナップなし（fps={fps:.2f}）")
        return None
    print(
        f"[{video_name}] スナップ候補: {snaps}  → 最初: frame {snaps[0]} "
        f"({snaps[0] / fps:.2f} s, fps={fps:.2f})"
    )
    return snaps[0]


def main() -> int:
    parser = argparse.ArgumentParser(description="2本の動画のスナップのフレーム差を求める。")
    parser.add_argument(
        "--sweep", action="store_true",
        help="move_threshold を変えたときのスナップと差を一覧で表示する（調整用）。",
    )
    parser.add_argument(
        "--log", choices=list(PARAMS), default=None,
        help="指定した動画の各フレームの赤枠の数を表示する（調整用）。",
    )
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        print(f"モデルが見つかりません: {MODEL_PATH}", file=sys.stderr)
        return 1

    data = {}
    for name, p in PARAMS.items():
        path = SCRIPT_DIR / name
        if not path.exists():
            print(f"動画が見つかりません: {path}", file=sys.stderr)
            return 1
        data[name] = track_video(path, p)

    fps_values = {name: d["fps"] for name, d in data.items()}
    if abs(fps_values["ex5-26.mp4"] - fps_values["ex9-26.mp4"]) > 0.1:
        print(f"注意: 2本の fps が違います {fps_values}。フレーム差は時間差と対応しません。")

    if args.log:
        p = PARAMS[args.log]
        red = red_counts(data[args.log]["distances"], p["move_threshold"])
        run = 0
        for i, r in enumerate(red, 1):
            moving = r >= p["team_moving_count"]
            print(f"frame {i:4d}  red={r}  {'MOVING' if moving else 'stationary'}  run={run}")
            run = 0 if moving else run + 1
        return 0

    if args.sweep:
        print("\n--- move_threshold を変えたときの結果（他のパラメータは PARAMS のまま） ---")
        thresholds = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]
        print("th    ex5  ex9")
        for th in thresholds:
            row = []
            for name in PARAMS:
                p = dict(PARAMS[name], move_threshold=th)
                s = find_snaps(red_counts(data[name]["distances"], th), p)
                row.append(s[0] if s else None)
            print(f"{th:<4}  {row[0]}  {row[1]}")
        print()

    snap5 = analyze("ex5-26.mp4", data["ex5-26.mp4"], PARAMS["ex5-26.mp4"])
    snap9 = analyze("ex9-26.mp4", data["ex9-26.mp4"], PARAMS["ex9-26.mp4"])

    if snap5 is None or snap9 is None:
        print("どちらかでスナップが見つからないため、差を求められません。")
        return 0

    diff = snap9 - snap5
    print(f"\nスナップのフレーム番号の差（ex9 - ex5）: {diff} フレーム")

    t5, t9 = TRUE_SNAP["ex5-26.mp4"], TRUE_SNAP["ex9-26.mp4"]
    if t5 is not None and t9 is not None:
        true_diff = t9 - t5
        print(f"真の差: {true_diff} フレーム  → 誤差: {diff - true_diff:+d} フレーム")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())