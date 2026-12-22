"""Local, per-goal virtual camera. Coordinates are in a 640 x 360 analysis image."""

import json
import subprocess as sp
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

WIDTH, HEIGHT = 640, 360
FRAMES = 210
DETECTOR = Path(__file__).resolve().parents[1] / "MyCourt｜球场集锦剪辑.app/Contents/Helpers/PortraitDetector"


def samples(src):
    cap = cv2.VideoCapture(str(src))
    frames = []
    try:
        for n in range(FRAMES):
            if not cap.grab():
                raise ValueError(f"片段不足 210 帧，请重建高清缓存：{src.name}")
            if n % 2 == 0:
                ok, im = cap.retrieve()
                if not ok or im.shape[:2] != (1080, 1920):
                    raise ValueError(f"高清缓存格式异常：{src.name}")
                frames.append(cv2.resize(im, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    return frames


def balls(frames):
    """Moving, roughly round orange regions. Reject stationary signs and rim paint."""
    points = []
    for n, im in enumerate(frames):
        mask = cv2.inRange(cv2.cvtColor(im, cv2.COLOR_BGR2HSV), (0, 83, 71), (21, 255, 255))
        diff = cv2.absdiff(im, frames[n - 2 if n >= 2 else n + 2])
        mask[cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY) < 10] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        candidates = []
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if not (4 <= w <= 25 and 4 <= h <= 25 and .52 < w / h < 1.95):
                continue
            fill = cv2.contourArea(c) / (w * h)
            if fill > .33:
                candidates.append((x + w / 2, y + h / 2, fill))
        points.append(sorted(candidates, key=lambda a: a[2], reverse=True)[:20])
    return points


def flight(points, goal, rim):
    """Link the moving ball across missed detections, scoring arrivals near the rim."""
    rx, ry = rim
    paths = {}
    best, result = 0, []
    for n in range(max(0, goal - 32), min(len(points), goal + 5)):
        for x, y, fill in points[n]:
            if y > ry + 44:
                continue
            pos = np.array([x, y])
            score, track, velocity = 0, [], None
            for gap in (1, 2, 3):
                for value, prev, speed in paths.get(n - gap, ()):
                    step = (pos - prev[-1][1]) / gap
                    if abs(step[0]) > 33 or abs(step[1]) > 43:
                        continue
                    cost = (gap - 1) * .45
                    if speed is not None:
                        change = step - speed - [0, 1.6 * gap]
                        cost += np.linalg.norm(change) * .19
                    if value - cost > score:
                        score, track, velocity = value - cost, prev, step
            score += fill + .61
            track = track + [(n, pos)]
            paths.setdefault(n, []).append((score, track, velocity))
            if n < goal - 11 or abs(x - rx) > 67 or abs(y - ry) > 61:
                continue
            peak = min(p[1] for _, p in track)
            if y - peak < 10 or len(track) < 4:
                continue
            merit = score + min(5, (ry - peak) / 14) - np.linalg.norm(pos - rim) / 10
            merit -= abs(n - goal + 2) * .65
            if merit > best:
                best, result = merit, track
    if not result:
        return []
    # Stop at the apex of a previous pass or the gather before a jump shot.
    peak = min(range(len(result)), key=lambda j: result[j][1][1])
    start = peak
    while start > 0 and result[start][1][1] < ry + 27 and peak - start < 13:
        if result[start - 1][1][1] < result[start][1][1] - 3:
            break
        start -= 1
    return result[start:]


def bodies(frames):
    """Use the bundled Apple Vision helper. A missing model leaves ball-only tracking."""
    if not DETECTOR.is_file():
        return {}
    with tempfile.TemporaryDirectory() as temp:
        files = {}
        for n in range(0, len(frames), 3):
            path = str(Path(temp) / f"{n}.jpg")
            if cv2.imwrite(path, frames[n]):
                files[n] = path
        try:
            raw = sp.run(
                [str(DETECTOR)], input=json.dumps(list(files.values())), text=True,
                capture_output=True, check=True, timeout=35,
            )
            found = json.loads(raw.stdout)
        except (OSError, sp.SubprocessError, ValueError):
            return {}
    result = {}
    for n, detections in zip(files, found, strict=True):
        candidates = []
        for l, t, r, b, conf in detections:
            left, top, right, bottom = np.rint(np.array([l,t,r,b])*[640,360,640,360]).astype(int)
            h, w = bottom - top, right - left
            if h < 51 or w < 10 or bottom < 158 or w > h or conf < .32:
                continue
            x = (left + right) // 2
            # The middle strip is less affected by arms and nearby defenders.
            shirt = frames[n][top+h//4:top+h//2, max(0,x-w//4):x+w//4]
            if shirt.size:
                candidates.append((np.array([x, top, h]), np.median(shirt, axis=(0,1))))
        result[n] = candidates
    return result


def follow(people, release, origin):
    """Anchor on the shooter and track in both directions, using shirt colour and momentum."""
    if not people:
        return {}
    x, y = origin
    seeds = []
    for n, candidates in people.items():
        if abs(n - release) > 4:
            continue
        for box, shirt in candidates:
            u, top, h = box
            # Prefer a player extending upwards on the release, not a nearby defender.
            cost = abs(u-x) + .36 * abs(top-y) + abs(n-release)*3 - min(130,h)*.31
            if abs(u-x) < 53 and cost < 72:
                seeds.append((cost, n, box, shirt))
    if not seeds:
        return {}
    _, anchor, initial, colour = min(seeds, key=lambda a: a[0])
    track = {anchor: initial}
    for direction in (-1, 1):
        last, box, velocity = anchor, initial, 0
        for n in sorted(people, reverse=direction < 0):
            gap = abs(n-last)
            if (n-last)*direction <= 0 or gap > 12:
                continue
            best = None
            limit = 39 + gap*6
            for other, shirt in people[n]:
                delta = other - box
                distance = abs(delta[0] - velocity*gap)
                cost = distance + abs(delta[2])*.3 + abs(delta[1]+delta[2])*.28
                cost += min(82, np.linalg.norm(shirt-colour)*.39)
                if cost < limit and (best is None or cost < best[0]):
                    best = cost, other
            if best:
                other = best[1]
                velocity = .45*velocity + .55*(other[0]-box[0])/gap
                last, box = n, other
                track[n] = box
    return track


def camera(points, people, goal, rim):
    """Return 210 smooth (centre x, centre y, crop height) triples."""
    rim = np.asarray(rim, float)
    arc = flight(points, goal, rim)
    rx, ry = rim
    release = arc[0][0] if arc else max(0, goal-15)
    origin = arc[0][1].copy() if arc else rim.copy()
    if len(arc) >= 2:
        velocity = (arc[1][1]-origin)/(arc[1][0]-release)
        # The first clear detection may already be several frames into the arc.
        back = int(np.clip(round((ry+10-origin[1])/12), 1, 4))
        origin[0] -= np.clip(velocity[0], -16, 16)*back
        if back > 1:
            origin[1] = ry
            release -= back
    # The first point can still be in the hands during the gather.
    anchor, centre = release, origin
    if arc and origin[1] > ry+10 and abs(origin[0]-rx) < 80:
        anchor, centre = next(((n,p) for n,p in arc[:6] if p[1] <= ry+6), (release,origin))
    track = follow(people, anchor, centre) if arc else {}
    keys = {}
    def key(n, x, y, height):
        keys[n] = [x,y,height]

    # Give the ball handler space to move, especially across a missing detection.
    for n, (x, top, h) in sorted(track.items()):
        if n <= release-4:
            key(n, x, top+h*.46, np.clip(h*2.05, 246, 339))
    if keys:
        first = min(keys)
        key(0, *keys[first][:2], min(360, keys[first][2]+65))
    else:
        key(0, origin[0]*.85 + rx*.15, ry+45, 360)
    if arc:
        key(release-3, origin[0], max(ry, origin[1])+36, 265)
        for n, (x,y) in arc:
            if n >= goal:
                break
            key(n, x*.89+rx*.11, .6*y+.4*ry+38, 253)
    else:
        key(release, rx, ry+36, 327)
    key(goal, rx, ry+20, 210 if arc else 293)
    key(goal+3, rx, ry+24, 214 if arc else 295)
    travel = abs(origin[0] - rx)
    post = [(n,box) for n,box in sorted(track.items()) if n >= goal+12+travel/34]
    if len(post) >= 2 and len(arc) >= 6:
        for n,(x,top,h) in post:
            if travel < 65:
                key(n, .65*x+.35*rx, top+h*.39, 277)
            else:
                key(n, x, top+h*.34, np.clip(h*1.53, 178, 300))
    else:
        key(max(104,goal+12), rx, ry+52, 332)
    times = sorted(keys)
    path = PchipInterpolator(times, [keys[n] for n in times])(
        np.clip(np.arange(FRAMES)/2, times[0], times[-1])
    )
    path = gaussian_filter1d(path, 5, axis=0, mode="nearest")
    height = path[:,2]
    for col, size, ratio in [(0,WIDTH,.375),(1,HEIGHT,.5)]:
        margin = height*ratio
        path[:,col] = np.clip(path[:,col], margin, size-margin)
    return path


def render(src, dest, event, rim):
    frames = samples(src)
    people = bodies(frames)
    path = camera(balls(frames), people, round(event*15), np.array(rim)/3)
    del frames
    cap = cv2.VideoCapture(str(src))
    cmd = [
        "ffmpeg","-nostdin","-v","error","-f","rawvideo","-pix_fmt","bgr24",
        "-s","1080x1440","-r","30","-i","-","-i",str(src),"-map","0:v","-map","1:a:0",
        "-vf","scale=out_color_matrix=bt709,format=yuv420p,setsar=1",
        "-color_primaries","bt709","-color_trc","bt709","-colorspace","bt709",
        "-c:v","libx264","-crf","18","-preset","veryfast","-bf","0","-g","60",
        "-threads","4","-c:a","copy","-movflags","+faststart",str(dest),
    ]
    try:
        with sp.Popen(cmd, stdin=sp.PIPE) as proc:
            for x,y,h in path*3:
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"无法完整解码：{src.name}")
                scale = h/1440
                matrix = np.float32([[scale,0,x-h*.375],[0,scale,y-h*.5]])
                out = cv2.warpAffine(frame,matrix,(1080,1440),
                    flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
                proc.stdin.write(memoryview(out))
            proc.stdin.close()
            if proc.wait():
                raise ValueError(f"竖屏编码失败：{src.name}")
    finally:
        cap.release()
