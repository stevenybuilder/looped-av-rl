#!/usr/bin/env python3
"""Generate 100% real, SHA-verified closed-loop BEV driving rollouts from backed-up 3e16 Waymo checkpoints."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import torch

sys.path.insert(0, "/Users/stevenyang/Documents/qualcomm/badas/experiments")
from waymo_chinchilla_loop import data_stream as ds
from waymo_chinchilla_loop import models as wm
from waymo_chinchilla_loop import vec_sim as env
from waymo_chinchilla_loop import womd_parser as wp

LOGS = Path("/Users/stevenyang/Documents/qualcomm/badas/logs/waymo_chinchilla_e2e_2026_12_31")
CKPTS = LOGS / "checkpoints"
OUT_JSON = Path("/Users/stevenyang/Documents/qualcomm/looped-av-rl/media/bev_demo_rollouts.json")

MODELS = [
    ("untied_T3", "UntiedChinchilla T3", "32.18M", "untied_T3_pre_rl.pt", "untied_T3_pre_rl_receipt.json", "#e2e8f0"),
    ("looped_huginn_T1", "LoopedHuginn T1 (K=4)", "3.44M", "looped_huginn_T1_pre_rl.pt", "looped_huginn_T1_pre_rl_receipt.json", "#38bdf8"),
    ("looped_wam_search_T1", "LoopedWAMSearch T1 (K=4)", "3.84M", "looped_wam_search_T1_pre_rl.pt", "looped_wam_search_T1_pre_rl_receipt.json", "#34d399"),
    ("untied_T1", "UntiedChinchilla T1 (collapsed)", "8.55M", "untied_T1_pre_rl.pt", "untied_T1_pre_rl_receipt.json", "#fb7185"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_verified_models():
    loaded = {}
    meta = {}
    for key, label, params, pt_name, rc_name, color in MODELS:
        pt_path = CKPTS / pt_name
        rc = ds.verified(CKPTS / rc_name)
        pt_sha = sha256_file(pt_path)
        assert pt_sha == rc["checkpoint_sha256"], f"SHA mismatch on {pt_name}"
        saved = torch.load(pt_path, map_location="cpu", weights_only=True)
        cfg = saved["config"]
        model = wm.ARMS[cfg["arm"]](cfg["scale"]).eval()
        model.load_state_dict(saved["model"])
        loaded[key] = (model, cfg)
        meta[key] = {
            "key": key,
            "label": label,
            "params": params,
            "N": rc["N"],
            "arm": cfg["arm"],
            "scale": cfg["scale"],
            "K": cfg["K"],
            "dev_loss": round(float(rc["loss"]), 4),
            "dev_safe_goal_pct": round(float(rc["dev_safe_goal_pct"]), 2),
            "checkpoint_sha256": pt_sha,
            "color": color,
        }
        print(f"Verified & loaded {key}: {pt_sha[:12]}... (N={rc['N']:,}, dev_safe={rc['dev_safe_goal_pct']:.2f}%)")
    return loaded, meta


def download_dev_row(row: dict, tmp_dir: Path):
    repo, rev, name = row["source"]
    assert repo == wp.FULL
    url = f"{wp.HF}/datasets/{repo}/resolve/{rev}/{quote(name)}"
    raw, _ = wp.request(url)
    got_sha = hashlib.sha256(raw).hexdigest()
    assert got_sha == row["raw_sha256"], f"raw SHA mismatch for {row['scenario_id']}"
    return row, raw


def rotate_xy(x: float, y: float, c: float, s: float) -> tuple[float, float]:
    # Rotate by -yaw0 so initial ego heading aligns with +x
    return c * x + s * y, -s * x + c * y


@torch.no_grad()
def rollout_with_trace(model, batch):
    w = env.World(batch, mode=env.MODES[0], limit=1, protocol="route")
    B = batch["log"].shape[0]
    ego_xy = [[] for _ in range(B)]
    ego_yaw = [[] for _ in range(B)]
    ego_spd = [[] for _ in range(B)]
    # Record event step (first collision / offroad / departed)
    first_col = [None] * B
    first_off = [None] * B
    first_dep = [None] * B
    # Store reactive partner states at stride-2 steps (41 frames: step 0..80)
    # Wait: store partner states only for selected scenes later; here record ego & metrics fast!
    for step_idx in range(81):
        e = w.ego[:, 0]  # (B, 5)
        for bi in range(B):
            ego_xy[bi].append((float(e[bi, 0]), float(e[bi, 1])))
            ego_yaw[bi].append(float(e[bi, 2]))
            ego_spd[bi].append(float(math.hypot(float(e[bi, 3]), float(e[bi, 4]))))
        if step_idx == 80:
            break
        x, mask, _ = ds.observe(w)
        out = model(x.float(), mask, k=model.k_default)
        mu = out["action_mu"][:, 0].float()
        w.step(mu.reshape_as(w.size))
        for bi in range(B):
            if first_col[bi] is None and bool(w.collision[bi, 0]):
                first_col[bi] = step_idx + 1
            if first_off[bi] is None and bool(w.offroad[bi, 0]):
                first_off[bi] = step_idx + 1
            if first_dep[bi] is None and bool(w.departed[bi, 0]):
                first_dep[bi] = step_idx + 1
    m = w.metrics()
    out_list = []
    for bi in range(B):
        col = bool(m["collision"][bi] > 0.5)
        off = bool(m["offroad"][bi] > 0.5)
        dep = bool(m["corridor_departure"][bi] > 0.5)
        suc = bool(m["success"][bi] > 0.5)
        if suc:
            status = "SAFE GOAL"
            ev_step = 80
        elif col:
            status = "COLLISION"
            ev_step = first_col[bi]
        elif off:
            status = "OFFROAD"
            ev_step = first_off[bi]
        elif dep:
            status = "CORRIDOR EXIT"
            ev_step = first_dep[bi]
        else:
            status = "INCOMPLETE"
            ev_step = 80
        out_list.append({
            "status": status,
            "success": suc,
            "collision": col,
            "offroad": off,
            "departed": dep,
            "event_step": ev_step,
            "progress_m": round(float(m["route_progress_m"][bi]), 1),
            "ego_xy": ego_xy[bi],
            "ego_yaw": ego_yaw[bi],
            "ego_spd": ego_spd[bi],
        })
    return out_list


@torch.no_grad()
def capture_full_scene(model, single_tensors):
    """Re-run single scene to capture exact reactive traffic states every 2 steps (0.2s, 41 frames)."""
    batch = wp.collate([single_tensors], torch.device("cpu"))
    w = env.World(batch, mode=env.MODES[0], limit=1, protocol="route")
    sdc = int(batch["sdc"][0])
    yaw0 = float(batch["log"][0, sdc, 10, 2])
    c, s = math.cos(yaw0), math.sin(yaw0)

    # Identify nearby agents ever within [-40, +80] x [-38, +38] in rotated frame
    log = batch["log"][0]      # (N, 91, 5)
    valid = batch["valid"][0]  # (N, 91)
    size = batch["size"][0]    # (N, 2)
    kind = batch["kind"][0]    # (N,)
    keep_agents = []
    for ai in range(log.shape[0]):
        if ai == sdc or int(kind[ai]) >= 3:
            continue
        ok_t = valid[ai, 10:91]
        if not ok_t.any():
            continue
        xs = log[ai, 10:91, 0][ok_t]
        ys = log[ai, 10:91, 1][ok_t]
        rx = c * xs + s * ys
        ry = -s * xs + c * ys
        if ((rx > -42) & (rx < 88) & (ry.abs() < 42)).any():
            keep_agents.append(ai)
    # Cap to 24 closest agents at t=10 for ultra-clean compact JSON
    if len(keep_agents) > 24:
        d0 = [(float(log[ai, 10, :2].norm()) if valid[ai, 10] else 999.0, ai) for ai in keep_agents]
        d0.sort()
        keep_agents = [ai for _, ai in d0[:24]]

    ego_frames = []
    partner_frames = []
    first_col = first_off = first_dep = None

    for step_idx in range(81):
        if step_idx % 2 == 0:
            e = w.ego[0, 0]
            ex, ey = rotate_xy(float(e[0]), float(e[1]), c, s)
            eyaw = float(math.atan2(math.sin(float(e[2]) - yaw0), math.cos(float(e[2]) - yaw0)))
            espd = float(math.hypot(float(e[3]), float(e[4])))
            ego_frames.append([round(ex, 2), round(ey, 2), round(eyaw, 3), round(espd, 1)])

            st = w.state[0]
            vv = w.valid[0]
            p_list = []
            for ai in keep_agents:
                if bool(vv[ai]):
                    px, py = rotate_xy(float(st[ai, 0]), float(st[ai, 1]), c, s)
                    pyaw = float(math.atan2(math.sin(float(st[ai, 2]) - yaw0), math.cos(float(st[ai, 2]) - yaw0)))
                    p_list.append([
                        round(px, 2), round(py, 2), round(pyaw, 3),
                        round(float(size[ai, 0]), 2), round(float(size[ai, 1]), 2), int(kind[ai]),
                    ])
            partner_frames.append(p_list)
        if step_idx == 80:
            break
        x, mask, _ = ds.observe(w)
        out = model(x.float(), mask, k=model.k_default)
        mu = out["action_mu"][:, 0].float()
        w.step(mu.reshape_as(w.size))
        if first_col is None and bool(w.collision[0, 0]):
            first_col = step_idx + 1
        if first_off is None and bool(w.offroad[0, 0]):
            first_off = step_idx + 1
        if first_dep is None and bool(w.departed[0, 0]):
            first_dep = step_idx + 1

    m = w.metrics()
    col = bool(m["collision"][0] > 0.5)
    off = bool(m["offroad"][0] > 0.5)
    dep = bool(m["corridor_departure"][0] > 0.5)
    suc = bool(m["success"][0] > 0.5)
    if suc:
        status, ev_step = "SAFE GOAL", 80
    elif col:
        status, ev_step = "COLLISION", first_col
    elif off:
        status, ev_step = "OFFROAD", first_off
    elif dep:
        status, ev_step = "CORRIDOR EXIT", first_dep
    else:
        status, ev_step = "INCOMPLETE", 80

    return {
        "status": status,
        "success": suc,
        "collision": col,
        "offroad": off,
        "departed": dep,
        "event_time_s": round(ev_step * 0.1, 1) if ev_step is not None else 8.0,
        "progress_m": round(float(m["route_progress_m"][0]), 1),
        "ego_size": [round(float(size[sdc, 0]), 2), round(float(size[sdc, 1]), 2)],
        "ego": ego_frames,          # 41 frames (0.0s .. 8.0s at 0.2s)
        "partners": partner_frames, # 41 frames of reactive nearby agents
    }


def extract_static_geometry(single_tensors):
    sdc = int(single_tensors["sdc"])
    log = single_tensors["log"]
    valid = single_tensors["valid"]
    yaw0 = float(log[sdc, 10, 2])
    c, s = math.cos(yaw0), math.sin(yaw0)

    # Road segments: [x1, y1, x2, y2, type_idx]
    # Types: 0=lane, 1=road_edge, 2=road_line, 3=crosswalk
    road = single_tensors["road"]
    lanes, edges, lines, xwalks = [], [], [], []
    for row in road:
        x1, y1 = rotate_xy(float(row[0]), float(row[1]), c, s)
        x2, y2 = rotate_xy(float(row[2]), float(row[3]), c, s)
        if max(abs(x1 - 20), abs(x2 - 20)) > 75 or max(abs(y1), abs(y2)) > 48:
            continue
        seg = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
        t = int(row[4])
        if t == 0:
            lanes.append(seg)
        elif t == 1:
            edges.append(seg)
        elif t == 2:
            lines.append(seg)
        elif t == 3:
            xwalks.append(seg)

    # Downsample road segments lightly if gigantic so JSON stays snappy
    def cap_segs(segs, limit):
        if len(segs) <= limit:
            return segs
        stride = max(1, len(segs) // limit)
        return segs[::stride]

    # Human expert trajectory (every 2 steps, 0.0..8.0s)
    human = []
    for step_idx in range(0, 81, 2):
        t = 10 + step_idx
        if bool(valid[sdc, t]):
            hx, hy = rotate_xy(float(log[sdc, t, 0]), float(log[sdc, t, 1]), c, s)
            human.append([round(hx, 2), round(hy, 2)])
        else:
            human.append(None)

    gx, gy = rotate_xy(float(single_tensors["goal"][sdc, 0]), float(single_tensors["goal"][sdc, 1]), c, s)
    return {
        "human_progress_m": round(float(single_tensors["human_progress"][sdc]), 1),
        "goal": [round(gx, 1), round(gy, 1)],
        "lanes": cap_segs(lanes, 280),
        "edges": cap_segs(edges, 260),
        "lines": cap_segs(lines, 180),
        "crosswalks": cap_segs(xwalks, 80),
        "human": human,
    }


def main():
    manifest = ds.verified(LOGS / "split_manifest.json")
    dev_rows = manifest["splits"]["dev"]
    loaded_models, model_meta = load_verified_models()

    tmp_dir = Path(tempfile.mkdtemp(prefix="womd_bev_demo_"))
    try:
        # Fetch first 18 dev scenes with gentle concurrency (avoid HF 429) and parse cleanly
        print("Downloading & verifying 18 real WOMD dev scenes from pinned EMERGE-lab/GPUDrive...", flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            raw_list = list(pool.map(lambda r: download_dev_row(r, tmp_dir), dev_rows[:18]))
        print(f"Downloaded {len(raw_list)} verified JSONs. Parsing...", flush=True)

        # Filter to dynamic scenes with substantial human travel (>= 18m) and traffic
        candidates = []
        for idx_r, (row, raw) in enumerate(raw_list):
            tensors, parsed = wp.parse(json.loads(raw))
            sdc = int(tensors["sdc"])
            hprog = float(tensors["human_progress"][sdc])
            v0 = float(math.hypot(float(tensors["log"][sdc, 10, 3]), float(tensors["log"][sdc, 10, 4])))
            if hprog >= 18.0 and parsed["moving_vehicles"] >= 3 and v0 >= 1.5:
                candidates.append((row, tensors, parsed, hprog))
        print(f"Found {len(candidates)} dynamic multi-agent candidate scenes (human >= 18m, >=3 moving vehicles).", flush=True)
        candidates = candidates[:10]
        batch = wp.collate([c[1] for c in candidates], torch.device("cpu"))

        all_res = {}
        for key, (model, _) in loaded_models.items():
            print(f"Rolling out {key} across {len(candidates)} real scenes...", flush=True)
            all_res[key] = rollout_with_trace(model, batch)

        # Print summary table of all 16 scenes
        print("\nScene screening results:")
        for i, (row, _, parsed, hprog) in enumerate(candidates):
            st = {k: all_res[k][i]["status"] for k in loaded_models}
            pr = {k: all_res[k][i]["progress_m"] for k in loaded_models}
            print(f"  [{i:02d}] {row['scenario_id']} (h={hprog:.0f}m, mv={parsed['moving_vehicles']}): "
                  + " | ".join(f"{k}={st[k]}({pr[k]}m)" for k in ("untied_T3", "looped_huginn_T1", "looped_wam_search_T1", "untied_T1")))

        # Select 4 genuinely contrasting, informative scenes
        chosen = []
        used = set()

        def pick(pred, tag, title, subtitle):
            for i in range(len(candidates)):
                if i in used:
                    continue
                if pred(i):
                    used.add(i)
                    chosen.append((i, tag, title, subtitle))
                    return True
            return False

        # 1. WAMSearch succeeds while Untied T3 fails (shows where iterative world-critic looping wins)
        pick(
            lambda i: all_res["looped_wam_search_T1"][i]["success"] and not all_res["untied_T3"][i]["success"],
            "WAMSearch Win",
            "WAMSearch T1 (3.84M) clears traffic where Untied T3 (32.2M) fails",
            "Iterative world-critic recurrence stays on-corridor while the 8.4x larger untied model fails.",
        )
        # 2. Honest mixed pre-RL: Untied T3 succeeds while Huginn T1 fails (explains 15.2% vs 17.6% dev!)
        pick(
            lambda i: all_res["untied_T3"][i]["success"] and not all_res["looped_huginn_T1"][i]["success"],
            "Honest Counterexample",
            "Untied T3 succeeds where open-loop-best Huginn T1 fails",
            "Lowest dev action loss (-2.622) does not guarantee closed-loop safety before RL (15.2% vs. 17.6% dev safe).",
        )
        # 3. Equal-width T1 divergence: both looped T1 models survive/advance while degraded Untied T1 collapses
        pick(
            lambda i: (all_res["looped_huginn_T1"][i]["success"] or all_res["looped_wam_search_T1"][i]["success"])
                      and not all_res["untied_T1"][i]["success"]
                      and all_res["untied_T1"][i]["progress_m"] + 8.0 < max(all_res["looped_huginn_T1"][i]["progress_m"], all_res["looped_wam_search_T1"][i]["progress_m"]),
            "T1 Overfit Split",
            "Repeated-exposure stability: Looped T1 vs. degraded Untied T1",
            "At matched T1 width (~8.3k updates), Untied T1 (+2.05 loss collapse) loses control while looped T1 tracks the lane.",
        )
        # 4. High-density multi-agent failure / divergence (shows why pre-RL IL still needs closed-loop RL!)
        pick(
            lambda i: candidates[i][2]["moving_vehicles"] >= 6 and (
                not all_res["untied_T3"][i]["success"] or not all_res["looped_wam_search_T1"][i]["success"]
            ),
            "Dense Multi-Agent",
            "Dense multi-agent scene: why open-loop IL alone hits a ceiling",
            "Even at 3e16 FLOPs, pure imitation suffers compounding closed-loop drift without Stage-3 RL.",
        )
        # Backfill up to 4 scenes with highest moving-vehicle count + divergent outcomes if any predicate missed
        while len(chosen) < min(4, len(candidates)):
            rem = [i for i in range(len(candidates)) if i not in used]
            # Prefer scenes with diverse outcomes across models
            rem.sort(key=lambda i: (
                len({all_res[k][i]["status"] for k in loaded_models}),
                candidates[i][2]["moving_vehicles"],
            ), reverse=True)
            i = rem[0]
            used.add(i)
            chosen.append((
                i,
                f"WOMD Dev #{len(chosen)+1}",
                f"Real WOMD closed-loop divergence ({candidates[i][2]['moving_vehicles']} moving vehicles)",
                "Synchronized 8.0 s closed-loop rollouts in ego-reactive IDM simulation.",
            ))

        exported_scenes = []
        for idx, tag, title, subtitle in chosen:
            row, tensors, parsed, hprog = candidates[idx]
            geom = extract_static_geometry(tensors)
            rollouts = {}
            for key, (model, _) in loaded_models.items():
                rollouts[key] = capture_full_scene(model, tensors)
            exported_scenes.append({
                "tag": tag,
                "title": title,
                "subtitle": subtitle,
                "scenario_id": row["scenario_id"],
                "source_file": row["source"][2],
                "raw_sha256": row["raw_sha256"],
                "moving_vehicles": int(parsed["moving_vehicles"]),
                "geometry": geom,
                "rollouts": rollouts,
            })

        payload = {
            "simulator": "waymo_chinchilla_loop.vec_sim (ego_reactive_idm, protocol=route, 8.0s @ 10Hz, exported at 0.2s stride)",
            "dataset": "EMERGE-lab/GPUDrive (WOMD) pinned rev 96fdbc298733daca450c42f7fad441d21467a717",
            "split_manifest_sha256": manifest["sha256"],
            "models": model_meta,
            "scenes": exported_scenes,
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(payload, separators=(",", ":")))
        print(f"\nWROTE {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB, {len(exported_scenes)} real audited scenes)")
        for sc in exported_scenes:
            print("  EXPORTED:", sc["tag"], sc["scenario_id"],
                  {k: sc["rollouts"][k]["status"] for k in ("untied_T3", "looped_huginn_T1", "looped_wam_search_T1", "untied_T1")})
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
