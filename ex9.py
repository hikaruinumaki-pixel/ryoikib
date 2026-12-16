from __future__ import annotations

import argparse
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
DEFAULT_MODEL = SCRIPT_DIR / "best260408.pt"
DEFAULT_VIDEO = SCRIPT_DIR / "ex9-26.mp4"
DEFAULT_OUTPUT = SCRIPT_DIR / "ex9-26_result.mp4"
SNAP_IMAGE = SCRIPT_DIR / "ex9-26_snap.png"  # スナップしたフレームの画像

MOVE_THRESHOLD = 4.0  # この距離（ピクセル）以上動いたら「移動している」
# 何フレーム前の位置と比べるか。課題文どおり「前のフレーム」と比べるので 1。
COMPARE_GAP = 1
DEBUG = False  # True にすると、枠の上にトラックIDと移動量を表示する（確認用）

RED = (0, 0, 255)    # OpenCV は BGR 順
GREEN = (0, 255, 0)

TEAM_MOVING_COUNT = 3  # 赤枠（移動中）のヘルメットがこの数以上なら TEAM MOVING
# 枠の面積が、そのフレームのヘルメットの面積の中央値のこの割合より小さければ誤検出として除外
MIN_AREA_RATIO = 0.3

# スナップ判定：TEAM STATIONARY がこのフレーム数（1秒 = 30フレーム）以上続いた直後に
# TEAM MOVING になったフレームをスナップとする
STATIONARY_FRAMES = 30


def draw_snap_label(frame: np.ndarray, snap_frame: int, is_snap_now: bool) -> None:
    """スナップしたフレーム番号を画面左上に表示する。スナップの瞬間は大きく SNAP! と出す。"""
    width = frame.shape[1]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.8, width / 1600)
    thickness = max(2, round(width / 800))

    text = f"SNAP! frame {snap_frame}" if is_snap_now else f"Snap frame: {snap_frame}"
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    margin, padding = 20, 10
    x = margin + padding
    y = margin + padding + text_h

    cv2.rectangle(
        frame,
        (x - padding, y - text_h - padding),
        (x + text_w + padding, y + baseline + padding),
        (0, 255, 255) if is_snap_now else (255, 255, 255),  # スナップの瞬間は黄色背景
        -1,
    )
    cv2.putText(frame, text, (x, y), font, scale, RED, thickness, cv2.LINE_AA)


def draw_team_status(frame: np.ndarray, moving_count: int) -> None:
    """赤枠の数に応じて TEAM MOVING / TEAM STATIONARY を画面右上に表示する。"""
    if moving_count >= TEAM_MOVING_COUNT:
        text, color = "TEAM MOVING", RED
    else:
        text, color = "TEAM STATIONARY", GREEN

    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.8, width / 1600)
    thickness = max(2, round(width / 800))
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)

    margin = 20
    padding = 10
    x = width - text_w - margin - padding  # 右端から文字幅ぶん左に寄せる
    y = margin + padding + text_h

    # 読みやすいように白い背景の箱を敷く
    cv2.rectangle(
        frame,
        (x - padding, y - text_h - padding),
        (x + text_w + padding, y + baseline + padding),
        (255, 255, 255),
        -1,
    )
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def detection_is_helmet(class_name: str, use_class_filter: bool) -> bool:
    """クラス名にヘルメットを表す単語が入っているか。"""
    if not use_class_filter:
        return True
    normalized = class_name.lower().replace("_", " ").replace("-", " ")
    helmet_words = ("helmet", "hardhat", "hard hat")
    return any(word in normalized for word in helmet_words)


def process_video(
    model_path: Path,
    video_path: Path,
    output_path: Path,
    conf: float,
    imgsz: int,
    show: bool,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {output_path}")

    model = YOLO(str(model_path))
    names = model.names if isinstance(model.names, dict) else {}
    print(f"Detectable classes in this model: {', '.join(map(str, names.values()))}")
    use_class_filter = any(detection_is_helmet(str(n), True) for n in names.values())

    # トラックIDごとの直近の中心座標の履歴: id → [(フレーム番号, cx, cy), ...]
    history: dict[int, list[tuple[int, float, float]]] = {}

    if show:
        cv2.namedWindow("Helmet tracking", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Helmet tracking", 1280, 720)

    stationary_run = 0  # TEAM STATIONARY が連続しているフレーム数
    snap_frames: list[int] = []  # スナップと判定したフレーム番号

    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1

            # persist=True で前のフレームの追跡結果を引き継ぎ、同じヘルメットに同じIDを付ける
            result = model.track(
                frame,
                persist=True,
                conf=conf,
                imgsz=imgsz,
                tracker="bytetrack.yaml",
                verbose=False,
            )[0]

            boxes = result.boxes
            moving_count = 0  # このフレームの赤枠の数

            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy().astype(int)
                ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

                # このフレームのヘルメット枠の面積の中央値（小さすぎる誤検出を除くための基準）
                areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
                median_area = float(np.median(areas))

                for i, (x1, y1, x2, y2) in enumerate(xyxy):
                    class_name = str(names.get(int(cls_ids[i]), cls_ids[i]))
                    if not detection_is_helmet(class_name, use_class_filter):
                        continue

                    # 他のヘルメットに比べて極端に小さい枠（手やボールなど）は除外
                    if areas[i] < median_area * MIN_AREA_RATIO:
                        continue

                    cx = (x1 + x2) / 2
                    cy = (y1 + y2) / 2
                    color = GREEN  # 前のフレームと比べられないものは緑
                    debug_text = "no id"

                    if ids is not None:
                        track_id = int(ids[i])
                        debug_text = f"id{track_id} new"

                        # COMPARE_GAP フレーム前までの履歴だけ残す
                        past = [
                            entry for entry in history.get(track_id, [])
                            if entry[0] >= frame_index - COMPARE_GAP
                        ]

                        if past:
                            # 残っている中で一番古い位置（基本は COMPARE_GAP フレーム前）と比べる
                            _, px, py = past[0]
                            distance = float(np.hypot(cx - px, cy - py))
                            debug_text = f"id{track_id} {distance:.2f}px"
                            if distance >= MOVE_THRESHOLD:
                                color = RED
                                moving_count += 1

                        past.append((frame_index, cx, cy))
                        history[track_id] = past

                    cv2.rectangle(
                        frame,
                        (int(round(x1)), int(round(y1))),
                        (int(round(x2)), int(round(y2))),
                        color,
                        2,
                    )

                    if DEBUG:
                        # 確認用：トラックIDと前のフレームからの移動量を表示
                        cv2.putText(
                            frame,
                            debug_text,
                            (int(round(x1)), max(15, int(round(y1)) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            color,
                            1,
                            cv2.LINE_AA,
                        )

                if ids is None:
                    print(f"frame {frame_index}: tracker gave no IDs")

            draw_team_status(frame, moving_count)

            # ---- スナップ判定 ----
            is_moving = moving_count >= TEAM_MOVING_COUNT
            is_snap_now = False
            if is_moving:
                # STATIONARY が 30 フレーム以上続いたあとに MOVING になった瞬間がスナップ
                if stationary_run >= STATIONARY_FRAMES:
                    is_snap_now = True
                    snap_frames.append(frame_index)
                    seconds = frame_index / fps
                    print(
                        f"SNAP: frame {frame_index} ({seconds:.2f} s) "
                        f"after {stationary_run} stationary frames"
                    )
                stationary_run = 0
            else:
                stationary_run += 1

            if snap_frames:
                draw_snap_label(frame, snap_frames[-1], is_snap_now)
                if is_snap_now and len(snap_frames) == 1:
                    cv2.imwrite(str(SNAP_IMAGE), frame)  # 最初のスナップを画像で保存

            if DEBUG:
                # 確認用：フレーム番号・赤枠の数・STATIONARY の連続数を左下に表示し、ターミナルにも出す
                info = (
                    f"frame {frame_index}  red={moving_count}  "
                    f"stationary_run={stationary_run}"
                )
                print(info)
                cv2.rectangle(frame, (0, height - 50), (720, height), (0, 0, 0), -1)
                cv2.putText(
                    frame, info, (10, height - 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (255, 255, 255), 2, cv2.LINE_AA,
                )

            writer.write(frame)

            if total > 0 and frame_index % 30 == 0:
                print(f"{frame_index}/{total} frames")

            if show:
                cv2.imshow("Helmet tracking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):  # q で途中終了
                    break
    finally:
        cap.release()
        writer.release()
        if show:
            cv2.destroyAllWindows()

    print(f"Saved: {output_path}")

    if snap_frames:
        print(f"Snap frame(s): {snap_frames}")
        print(f"First snap image: {SNAP_IMAGE}")
    else:
        print("No snap was detected.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track blue helmets and draw red boxes if moving, green if not."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="YOLO .pt model path.")
    parser.add_argument("--video", default=DEFAULT_VIDEO, help="Input video path.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output video path.")
    parser.add_argument("--conf", type=float, default=0.3, help="YOLO confidence.")
    parser.add_argument("--imgsz", type=int, default=1280, help="YOLO input size.")
    parser.add_argument(
        "--move-threshold",
        type=float,
        default=MOVE_THRESHOLD,
        help="Pixels a helmet must move from the previous frame to count as moving.",
    )
    parser.add_argument(
        "--no-show", action="store_true", help="Do not show the video while processing."
    )
    return parser.parse_args()


def main() -> int:
    global MOVE_THRESHOLD
    args = parse_args()
    MOVE_THRESHOLD = args.move_threshold  # コマンドで指定した値で判定する
    print(f"Move threshold: {MOVE_THRESHOLD} px")
    model_path = Path(args.model)
    video_path = Path(args.video)

    if not model_path.exists():
        print(f"Model file was not found: {model_path}", file=sys.stderr)
        return 1
    if not video_path.exists():
        print(f"Video file was not found: {video_path}", file=sys.stderr)
        return 1

    process_video(
        model_path=model_path,
        video_path=video_path,
        output_path=Path(args.output),
        conf=args.conf,
        imgsz=args.imgsz,
        show=not args.no_show,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())