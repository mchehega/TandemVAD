import argparse
import base64
import json
import math
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tandem"))
from evaluate import load, simulate, spans, vlm_alarm

CASES = (
    (
        "ped2",
        "Test012",
        1,
        "推迟调用",
        "校园步道只供行人通行。第 8.7 秒起有人踩着滑板进入画面，属于异常。",
        "开头的候选窗口里只有行人，系统暂不调用 VLM。滑板者出现后，省下的调用用在第 8 至 10 秒的窗口上，"
        "VLM 在第 10.2 秒报警，运动分支到第 13.8 秒才报警。",
    ),
    (
        "ped2",
        "Test010",
        1,
        "省去调用",
        "同一条步道，一名骑车人从视频开头一直骑到结尾，全程属于异常。",
        "VLM 在第 2.2 秒首先报警，运动分支从第 8.7 秒起报警。最后一个窗口结束时运动分支仍在报警，系统不再重复调用 VLM。",
    ),
    (
        "avenue",
        "Test006",
        5,
        "两者互补",
        "车站外的步行区域，行人往来属于正常。第 13.8 至 25.0 秒有人贴近镜头走过，第 34.2 至 40.3 秒有人抛出背包再捡起，两段都标为异常。",
        "第一段中 VLM 两次判为正常，运动分支在第 22.9 秒独立报警。第二段运动分支没有反应，VLM 在第 38.3 秒报警。",
    ),
)


def runs(mask):
    edges = [
        i
        for i in range(len(mask) + 1)
        if (i < len(mask) and mask[i]) != (i > 0 and mask[i - 1])
    ]
    return [[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2])]


def encode(path, width=480, quality=68):
    image = cv2.imread(str(path))
    if image.shape[1] > width:
        image = cv2.resize(
            image,
            (width, round(image.shape[0] * width / image.shape[1])),
            interpolation=cv2.INTER_AREA,
        )
    return base64.b64encode(
        cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    ).decode()


def case(dataset, clip, step, title, scene, watch, frames):
    directory = HERE.parent / "results" / dataset
    motion, votes = load(directory)
    groups, _, fps = simulate(directory)
    rows = [row for row in votes if row["clip"] == clip]
    length = len(groups[clip]["motion"])
    paths = sorted(
        (frames / "testing/frames" / clip[-2:]).glob("*.jpg"),
        key=lambda path: int(path.stem),
    )
    assert len(paths) == length, (clip, len(paths), length)
    windows, last = [], 0
    for row in rows:
        item = dict(a=row["start"], b=row["stop"], kind="none")
        if row["called"] and row["skip"]:
            item["kind"] = "skip"
        elif row["called"]:
            last = max(last, row["stop"]) + math.ceil(row["review_ms"] * fps / 1000)
            item.update(
                kind="yes" if row["p"] >= 0.5 else "no", p=round(row["p"], 3), back=last
            )
        elif row["reason"] == "defer":
            item["kind"] = "defer"
        windows.append(item)
    return dict(
        title=title,
        scene=scene,
        watch=watch,
        name=f"{'Ped2' if dataset == 'ped2' else 'Avenue'} {clip}",
        fps=fps,
        n=length,
        step=step,
        threshold=motion["threshold"],
        scores=[round(s, 3) for s in motion["videos"][clip]["scores"]],
        truth=[[a, b] for c, a, b in spans(dataset) if c == clip],
        motion=runs(groups[clip]["motion"]),
        vlm=runs(vlm_alarm(rows, length, fps, skip=True)),
        final=runs(groups[clip]["skip"]),
        windows=windows,
        images=[encode(path) for path in paths[::step]],
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "生成单文件离线演示 demo/index.html：逐帧回放论文图 2 的三段视频。\n"
            "\n"
            "报警、窗口选择与 VLM 回答均来自 results/ 中的实测记录，时间按回答的实际返回时刻推进。\n"
            "用法：python demo/build_demo.py --ped2 <Ped2 目录> --avenue <Avenue 目录>\n"
            "目录需包含 testing/frames/<编号>/*.jpg。\n"
        )
    )
    parser.add_argument("--ped2", type=Path, required=True)
    parser.add_argument("--avenue", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "index.html")
    args = parser.parse_args()
    cases = [case(*spec, getattr(args, spec[0])) for spec in CASES]
    page = (HERE / "template.html").read_text(encoding="utf-8")
    page = page.replace(
        "/*DATA*/null", json.dumps(cases, ensure_ascii=False, separators=(",", ":"))
    )
    args.out.write_text(page, encoding="utf-8", newline="\n")
    print(args.out, f"{args.out.stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
