import asyncio, json, math, random, time
import numpy as np
from unitree_webrtc_connect import (
    UnitreeWebRTCConnection, WebRTCConnectionMethod, RTC_TOPIC, SPORT_CMD_MCF
)

IP = "192.168.1.231"
AXIS = "+x"
LOG_FILE = "go2_debug_log.txt"

MAX_SPEED = 0.16
MIN_WALK_SPEED = 0.12
BACK_SPEED = -0.14
TURN_SPEED = 0.38
TURN_GAIN = 0.65
MAX_WZ = 0.32

WALL_TRIGGER = 0.55          # Trigger backup + turn if front gets closer than this (m)
PIVOT_ONLY_DIST = 0.65       # Stop forward motion and turn in place when front is between 0.55m and 0.65m
MIN_CLEAR_DIST = 0.55
CRUISE_STRAIGHT_DIST = 0.90  # Walk straight without dodging if front >= 0.90m
BACKUP_TIME = 1.0
TURN_TIME = 1.2              # Fixed ~35 deg turn, then resume walking as soon as front >= 0.75m
STUCK_TIMEOUT = 3.0

pts_global, state, last_lidar = None, None, 0.0
log_fh = None


def log(msg, console=True):
    ts = f"{time.time():.3f}"
    line = f"[{ts}] {msg}"
    if log_fh is not None:
        log_fh.write(line + "\n")
        log_fh.flush()
    if console:
        print(line, flush=True)


def find(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find(v, key)
            if r is not None:
                return r
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            r = find(v, key)
            if r is not None:
                return r


def on_lidar(msg):
    global pts_global, last_lidar
    pos, res, org = find(msg, "positions"), find(msg, "resolution"), find(msg, "origin")
    if pos is None:
        return
    pts = np.asarray(pos, dtype=float)
    pts = pts[: (len(pts) // 3) * 3].reshape(-1, 3) if pts.ndim == 1 else pts.reshape(-1, 3)
    if res is not None and org is not None:
        pts = np.asarray(org, dtype=float).reshape(3) + pts * float(res)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) > 60000:
        pts = pts[-60000::2]
    pts_global = pts
    last_lidar = time.time()


def on_state(msg):
    global state
    if isinstance(obj := msg, dict):
        state = obj.get("data", obj)


def get_pose():
    if not isinstance(state, dict):
        return None, None
    pos = np.asarray(find(state, "position"), dtype=float).reshape(-1)
    rpy = find(state, "rpy")
    if len(pos) < 2 or not rpy or len(rpy) < 3:
        return None, None
    return pos, float(rpy[2])


def get_body_points(axis):
    if pts_global is None or (time.time() - last_lidar > 1.5):
        return None
    pos, yaw = get_pose()
    if pos is None:
        return None

    p = pts_global.copy()
    p[:, 0] -= pos[0]
    p[:, 1] -= pos[1]
    if len(pos) >= 3:
        p[:, 2] -= pos[2]
    c, s = math.cos(yaw), math.sin(yaw)
    x, y = p[:, 0].copy(), p[:, 1].copy()
    p[:, 0], p[:, 1] = c * x + s * y, -s * x + c * y

    axes = {"+x": (0, 1, 1, 1), "-x": (0, 1, -1, -1), "+y": (1, 0, 1, -1), "-y": (1, 0, -1, 1)}
    fi, li, fs, ls = axes[axis]
    f, l, z = fs * p[:, fi], ls * p[:, li], p[:, 2]

    r = np.hypot(f, l)
    valid = (z > -0.22) & (z < 0.85) & (r > 0.44) & (r < 2.5)
    return f[valid], l[valid], r[valid]


def scan_environment(axis, prev_best_angle, preferred_dir=0.0):
    res = get_body_points(axis)
    if res is None:
        return None

    f, l, r = res
    angles = np.arctan2(l, f)
    in_fov = (f > 0.0) & (np.abs(angles) <= math.radians(85))
    f, l, r, angles = f[in_fov], l[in_fov], r[in_fov], angles[in_fov]

    bin_centers = np.linspace(math.radians(-80), math.radians(80), 17)
    half_width = math.radians(9)
    ray_dists = np.full(len(bin_centers), 2.5)

    for i, target_ang in enumerate(bin_centers):
        in_ray = np.abs(angles - target_ang) <= half_width
        if np.any(in_ray):
            ray_dists[i] = max(0.0, float(np.percentile(r[in_ray], 10)) - 0.16)

    body_clear_dists = np.convolve(ray_dists, [0.25, 0.50, 0.25], mode="same")
    body_clear_dists[0] = min(ray_dists[0], ray_dists[1])
    body_clear_dists[-1] = min(ray_dists[-1], ray_dists[-2])

    center_bonus = 0.15 * (1.0 - np.abs(bin_centers) / math.radians(80))
    stickiness_bonus = 0.25 * np.exp(-((bin_centers - prev_best_angle) / math.radians(22)) ** 2)
    escape_bias = 0.25 * preferred_dir * np.sin(bin_centers)
    scores = body_clear_dists + center_bonus + stickiness_bonus + escape_bias

    best_idx = int(np.argmax(scores))
    best_angle = float(bin_centers[best_idx])
    best_dist = float(body_clear_dists[best_idx])

    mid = len(bin_centers) // 2
    front_dist = float(np.min(ray_dists[mid - 2 : mid + 3]))
    near_left_min = float(np.min(ray_dists[mid + 2 : mid + 7]))
    near_right_min = float(np.min(ray_dists[mid - 6 : mid - 1]))

    return front_dist, best_angle, best_dist, near_left_min, near_right_min, ray_dists


def send_move(conn, vx, wz):
    conn.datachannel.pub_sub.publish_without_callback(
        RTC_TOPIC["SPORT_MOD"],
        {
            "header": {
                "identity": {"id": random.randint(1, 2_000_000_000), "api_id": SPORT_CMD_MCF["Move"]},
                "policy": {"priority": 0, "noreply": True},
            },
            "parameter": json.dumps({"x": float(vx), "y": 0.0, "z": float(wz)}),
            "binary": [],
        },
    )


async def ensure_firmware_avoidance_off(conn):
    """Guarantee built-in firmware avoidance stays OFF."""
    for name, api_id in [("ObstaclesAvoid", 2048), ("FreeAvoid", 1034)]:
        cmd_id = SPORT_CMD_MCF.get(name, api_id)
        try:
            resp = await conn.datachannel.pub_sub.publish_request_new(
                RTC_TOPIC["SPORT_MOD"], {"api_id": cmd_id, "parameter": {"data": False}}
            )
            status = resp.get("data", {}).get("header", {}).get("status", {})
            log(f"{name} ({cmd_id}) forced OFF: {status}")
        except Exception as e:
            log(f"{name} OFF warning: {e}", console=False)


async def main():
    global log_fh
    log_fh = open(LOG_FILE, "w", encoding="utf-8")
    log(f"=== GO2 RUN START V9 - FIRMWARE AVOID OFF (IP={IP}, AXIS={AXIS}) ===")

    conn = UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalSTA, ip=IP)
    await conn.connect()
    log("WebRTC connected")

    # Lock firmware obstacle avoidance OFF first
    await ensure_firmware_avoidance_off(conn)

    conn.datachannel.pub_sub.subscribe(RTC_TOPIC["LF_SPORT_MOD_STATE"], on_state)
    await conn.datachannel.disableTrafficSaving(True)
    conn.datachannel.set_decoder(decoder_type="libvoxel")

    conn.datachannel.pub_sub.publish_without_callback("rt/utlidar/switch", "off")
    await asyncio.sleep(0.4)
    conn.datachannel.pub_sub.publish_without_callback("rt/utlidar/switch", "on")
    conn.datachannel.pub_sub.subscribe("rt/utlidar/voxel_map_compressed", on_lidar)

    while pts_global is None or state is None:
        await asyncio.sleep(0.1)

    pos0, yaw0 = get_pose()
    log(f"Initial pose: pos=({pos0[0]:.3f},{pos0[1]:.3f}) yaw={math.degrees(yaw0):.1f}deg pts={len(pts_global)}")

    await conn.datachannel.pub_sub.publish_request_new(
        RTC_TOPIC["SPORT_MOD"], {"api_id": SPORT_CMD_MCF.get("RecoveryStand", 1006)}
    )
    await asyncio.sleep(1.2)
    await conn.datachannel.pub_sub.publish_request_new(
        RTC_TOPIC["SPORT_MOD"], {"api_id": SPORT_CMD_MCF.get("ClassicWalk", 2049), "parameter": {"data": True}}
    )
    await asyncio.sleep(0.6)

    mode = "WALK"
    mode_until = 0.0
    escape_turn_dir = 1.0
    escape_bias_until = 0.0
    walk_turn_latch = 0.0
    prev_best_angle = 0.0
    step = 0
    was_stale = False

    anchor_pos = np.array([pos0[0], pos0[1]], dtype=float)
    anchor_time = time.time()

    try:
        while True:
            now = time.time()
            step += 1
            pos, yaw = get_pose()
            pref_dir = escape_turn_dir if now < escape_bias_until else walk_turn_latch
            res = scan_environment(AXIS, prev_best_angle, pref_dir)

            if res is None or pos is None:
                send_move(conn, 0.0, 0.0)
                if not was_stale:
                    log(f"step={step:04d} LIDAR_PAUSED -> holding zero velocity", console=True)
                    await conn.datachannel.pub_sub.publish_request_new(
                        RTC_TOPIC["SPORT_MOD"], {"api_id": SPORT_CMD_MCF["StopMove"]}
                    )
                    was_stale = True
                await asyncio.sleep(0.05)
                continue

            was_stale = False
            front_dist, best_angle, best_dist, near_left_min, near_right_min, ray_dists = res
            prev_best_angle = best_angle
            prev_mode = mode

            cur_xy = np.array([pos[0], pos[1]], dtype=float)
            if np.linalg.norm(cur_xy - anchor_pos) >= 0.08:
                anchor_pos = cur_xy
                anchor_time = now

            if mode == "WALK":
                stagnant = (now - anchor_time) >= STUCK_TIMEOUT
                if front_dist < WALL_TRIGGER or best_dist < MIN_CLEAR_DIST or stagnant:
                    left_score = float(np.mean(ray_dists[10:15]))
                    right_score = float(np.mean(ray_dists[2:7]))
                    escape_turn_dir = 1.0 if left_score >= right_score else -1.0
                    walk_turn_latch = escape_turn_dir
                    mode = "BACKUP"
                    mode_until = now + BACKUP_TIME
                    anchor_pos = cur_xy
                    anchor_time = now
                    vx, wz = BACK_SPEED, 0.0
                else:
                    if front_dist >= CRUISE_STRAIGHT_DIST and near_left_min >= 0.40 and near_right_min >= 0.40:
                        walk_turn_latch = 0.0
                        wz = 0.0
                        vx = MAX_SPEED
                    else:
                        if walk_turn_latch == 0.0:
                            walk_turn_latch = 1.0 if best_angle >= 0.0 else -1.0

                        wz = TURN_GAIN * best_angle
                        if near_left_min < 0.36:
                            wz -= 0.50 * (0.36 - near_left_min)
                        if near_right_min < 0.36:
                            wz += 0.50 * (0.36 - near_right_min)

                        if (wz * walk_turn_latch) < 0:
                            wz = walk_turn_latch * 0.22
                        elif abs(wz) > 0.12:
                            wz = math.copysign(max(0.22, min(MAX_WZ, abs(wz))), wz)
                        else:
                            wz = 0.0

                        if front_dist < PIVOT_ONLY_DIST:
                            vx = 0.0
                            if wz == 0.0:
                                wz = walk_turn_latch * 0.28
                        else:
                            vx = max(MIN_WALK_SPEED, min(MAX_SPEED, 0.14 * (front_dist / 0.90)))

            elif mode == "BACKUP":
                if now >= mode_until:
                    mode = "TURN"
                    mode_until = now + TURN_TIME
                    vx, wz = 0.0, escape_turn_dir * TURN_SPEED
                else:
                    vx, wz = BACK_SPEED, 0.0

            elif mode == "TURN":
                if now >= mode_until and front_dist >= 0.75:
                    mode = "WALK"
                    escape_bias_until = now + 2.5
                    anchor_pos = cur_xy
                    anchor_time = now
                    vx, wz = 0.0, 0.0
                else:
                    vx, wz = 0.0, escape_turn_dir * TURN_SPEED

            send_move(conn, vx, wz)

            rays_str = " ".join(f"{d:.1f}" for d in ray_dists)
            log_line = (
                f"step={step:04d} mode={mode:<6} pos=({pos[0]:+.2f},{pos[1]:+.2f}) yaw={math.degrees(yaw):+6.1f}d | "
                f"F={front_dist:.2f} Lmin={near_left_min:.2f} Rmin={near_right_min:.2f} | "
                f"best={best_dist:.2f}@{math.degrees(best_angle):+4.0f}d | cmd=({vx:+.2f},{wz:+.2f}) | "
                f"rays[R->L]=[{rays_str}]"
            )
            log(log_line, console=(mode != prev_mode or step % 4 == 0))
            await asyncio.sleep(0.05)
    finally:
        log("=== SHUTTING DOWN ===")
        await conn.datachannel.pub_sub.publish_request_new(
            RTC_TOPIC["SPORT_MOD"], {"api_id": SPORT_CMD_MCF["StopMove"]}
        )
        await conn.datachannel.pub_sub.publish_request_new(
            RTC_TOPIC["SPORT_MOD"], {"api_id": SPORT_CMD_MCF.get("ClassicWalk", 2049), "parameter": {"data": False}}
        )
        await conn.datachannel.pub_sub.publish_request_new(
            RTC_TOPIC["SPORT_MOD"], {"api_id": SPORT_CMD_MCF.get("BalanceStand", 1002)}
        )
        conn.datachannel.pub_sub.publish_without_callback("rt/utlidar/switch", "off")
        await conn.disconnect()
        if log_fh is not None:
            log_fh.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass