"""Build the calibration bundle for ONE camera position. Run once; every clip from that
camera position (a whole multi-day series) reuses the bundle.

HOW TO USE: set SITE and CAMERA in SETTINGS below, then press Run (play button). No Terminal input.

.yamlMeasure route (METHOD = ".yamlMeasure", the normal one for own sites). Plug and play: reads only
Data/Sites/<site>/<camera>/homography/
    homo_pick_points.json     points A-Z picked with 2.0_homo_pick_points.py
    field_measurements.yaml   what the letters are + tape measurements between them
    reference_frame.png       the frame they were picked on (undistorted)
plus the camera's lens profile (site.json). It fits the camera (height, tilt, roll, focal
correction) so the picked points reproduce every tape measurement, then writes
    <camera>/calibration_master.json        the bundle everything downstream reads
    homography/build_report.txt             every measurement's miss, held-out checks, noise test
    homography/build_frame.jpg              1 m ground grid + points on the frame
    homography/plan.png                     plan: camera, what it sees, study area, points (no people)
    homography/scene.png                    map 1: frame with the 1 m ground grid + the plan (plan_maps.py)

Laser route (older own-site measurements with slant distances to the camera) reads, from Data/Sites/<site>/<camera>/:
    field_measurements.json   laser ground + slant distances
    homo_pick_points.json     pixels picked with 2.0_homo_pick_points.py (same point IDs)
    reference_frame.png       the (undistorted) frame they were picked on
and writes calibration_master.json + checks/build_*.

Imported route (WILDTRACK) wraps the existing H_<cam>_master.npy into the same bundle.
Stage 02 and the test notebooks only read the bundle (project_config.load_calibration).
"""

import datetime
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # Negotiating-Space/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from project_config import load_config  # noqa: E402
import homography_utils as hu  # noqa: E402

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01c"
METHOD = ".yamlMeasure"  # ".yamlMeasure" = build from homography/field_measurements.yaml + picked points (normal)
#                          "laser"        = older measurements with slant distances to the camera (field_measurements.json)
#                          "imported"     = a dataset's own calibration (WILDTRACK)
NOISE_RUNS = 200  # how many times the build is repeated with small random errors added to the tape (±1 cm) and
#                          the clicks (±2 px), to show how much the result could move. Higher = steadier estimate, slower.
# ===========================================================================

TODAY = datetime.date.today().isoformat()


def rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def next_version(path):
    if path.exists():
        try:
            return int(json.load(open(path)).get("version", 0)) + 1
        except (ValueError, json.JSONDecodeError):
            pass
    return 1


def jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    return o


# ================================ field route ================================
def load_picks(calib_dir, geom, lens):
    path = calib_dir / "homo_pick_points.json"
    if not path.exists():
        raise SystemExit(
            f"No {rel(path)} yet. Pick the points with 2.0_homo_pick_points.py first (step 2.0) "
            "(or run with --geometry-only)."
        )
    pj = json.load(open(path))
    picks = {p["name"]: np.array(p["pixel"], dtype=np.float64) for p in pj["points"]}
    field_ids, pick_ids = set(geom["ids"]), set(picks)
    unknown = pick_ids - field_ids
    missing = field_ids - pick_ids
    if unknown or missing:
        raise SystemExit(
            "Point IDs in homo_pick_points.json don't match field_measurements.json.\n"
            f"  picked but not measured: {sorted(unknown) or '-'}\n"
            f"  measured but not picked: {sorted(missing) or '-'}"
            + (
                f"  (skipped while picking: {pj.get('skipped')})"
                if pj.get("skipped")
                else ""
            )
            + "\nFix the IDs (or re-pick) before building."
        )
    if lens is not None:
        if not pj.get("undistorted"):
            raise SystemExit(
                "Picks were made on a distorted frame, but this camera has a lens profile. Re-pick."
            )
        if pj.get("lens_profile") != lens["name"]:
            raise SystemExit(
                f"Picks were made with lens profile {pj.get('lens_profile')}, camera uses {lens['name']}. Re-pick."
            )
        if not np.allclose(np.array(pj["new_K"]), lens["new_K"], atol=1e-3):
            raise SystemExit(
                "Undistortion settings changed since picking (new_K differs). Re-pick."
            )
    return picks, pj


def build_field(cfg, args):
    calib_dir, checks = cfg["calib_dir"], cfg["checks_dir"]
    meas = json.load(open(calib_dir / "field_measurements.json"))
    if meas.get("camera_position_id") not in (None, cfg["camera"]):
        raise SystemExit(
            f"field_measurements.json is for {meas['camera_position_id']}, not {cfg['camera']}"
        )

    print(f"Solving field geometry ({args.runs} noise runs)...")
    geom = hu.solve_site_geometry(meas, n_runs=args.runs)
    report = hu.geometry_report(geom)
    K = len(geom["comps"])

    if args.geometry_only:
        J = geom["joint"]
        # rotation between clusters is unknown: fan them out around the camera for display only
        shown = {}
        for k, c in enumerate(geom["comps"]):
            R = hu._rot(np.radians(-50.0 * k))
            shown.update({i: R @ J["pos"][i] for i in c})
        hu.draw_plan_check(
            geom,
            shown,
            np.zeros(2),
            J["residuals"],
            f"{cfg['site']} {cfg['camera']} — laser only, shared camera height {J['h']:.2f} m\n"
            + (
                "clusters drawn in arbitrary rotation (no distances between them)"
                if K > 1
                else ""
            ),
            checks / "geometry_plan.png",
        )
        (checks / "geometry_report.txt").write_text("\n".join(report) + "\n")
        print("\n".join(report))
        print(f"\nSaved {rel(checks / 'geometry_report.txt')} and geometry_plan.png")
        return

    # ---- lens ----
    lens, profile = None, None
    if cfg["lens_profile"]:
        profile = hu.load_lens_profile(cfg["lens_profile"])
        lens = hu.lens_setup(profile)
    picks, pj = load_picks(calib_dir, geom, lens)
    fitted_size = pj["frame_size"]
    if lens is not None and list(fitted_size) != list(lens["calib_size"]):
        raise SystemExit(
            f"Reference frame {fitted_size} != lens profile size {lens['calib_size']}"
        )

    status_reasons = []
    warnings = list(geom["warnings"])
    first, second = geom["comps"][0][0], geom["comps"][0][1]

    # ---- ground positions + H ----
    if K > 1:
        print(
            f"{K} clusters with no ground distances between them: joining them through the picked pixels..."
        )
        sol = hu.solve_joint_clusters(geom, picks)
        pos, h, H = sol["pos"], sol["h"], sol["H_p2g"]
        laser_res = sol["laser_residuals"]
        status_reasons.append(
            "clusters "
            + ", ".join(geom["comp_names"])
            + " share no ground distance: their rotation around the "
            "camera was solved from the picked pixels together with H"
        )
        joint_info = {
            "rotation_deg": dict(zip(geom["comp_names"][1:], sol["phis_deg"])),
            "mirrored": dict(
                zip(geom["comp_names"][1:], [m < 0 for m in sol["mirrors"]])
            ),
        }
    else:
        pos, h = geom["joint"]["pos"], geom["joint"]["h"]
        laser_res = geom["joint"]["residuals"]
        ids = [i for i in geom["ids"] if i in picks]
        fit = hu.fit_homography([pos[i] for i in ids], [picks[i] for i in ids], ids)
        H = fit["H"]
        warnings += fit["warnings"]
        joint_info = None

    # ---- handedness (lens K) and local frame ----
    Kpin = lens["new_K"] if lens is not None else None
    mirror = False
    if Kpin is not None:
        mirror = hu.implied_camera(H, Kpin)["xyz"][2] < 0
    world, cam_xy, H, T = hu.to_local_frame(
        pos, np.zeros(2), H, first, second, mirror=mirror
    )
    implied = hu.implied_camera(H, Kpin) if Kpin is not None else None

    # ---- held-out (leave one out) ----
    loo = {}
    for i in geom["ids"]:
        if K > 1:
            s = hu.solve_joint_clusters(
                geom, picks, exclude=i, init={"x": sol["x"], "mirrors": sol["mirrors"]}
            )
            g_pred = hu.transform([picks[i]], s["H_p2g"])[0]
            loo[i] = float(np.linalg.norm(g_pred - s["pos"][i]))
        else:
            loo[i] = fit["loo_m"].get(i)
    loo_vals = [v for v in loo.values() if v is not None]

    # ---- noise test with pixels: laser ±1 cm and picks ±2 px ----
    rng = np.random.default_rng(1)
    w, hgt = fitted_size
    test_px = np.array(
        [
            [u, v]
            for v in np.linspace(0.45 * hgt, 0.95 * hgt, 3)
            for u in np.linspace(0.1 * w, 0.9 * w, 5)
        ]
    )
    test_px = test_px[
        np.array([np.sign((H @ np.append(p, 1))[2]) for p in test_px])
        == np.sign((H @ [w / 2, hgt - 1, 1])[2])
    ]
    base_test = hu.transform(test_px, H)
    hs, disp_pts, disp_test, rots = [], {i: [] for i in geom["ids"]}, [], []
    for _ in range(args.runs):
        v = geom["values"] + rng.uniform(
            -hu.SIGMA_LASER_M, hu.SIGMA_LASER_M, len(geom["values"])
        )
        pk = {
            i: p + rng.uniform(-hu.SIGMA_PX, hu.SIGMA_PX, 2) for i, p in picks.items()
        }
        if K > 1:
            s = hu.solve_joint_clusters(
                geom, pk, values=v, init={"x": sol["x"], "mirrors": sol["mirrors"]}
            )
            p_, h_, H_ = s["pos"], s["h"], s["H_p2g"]
            rots.append(s["phis_deg"][0])
        else:
            h_, vecs, _ = hu._shared(
                geom, v, inits=[np.concatenate([[h]] + geom["joint"]["vecs"])]
            )
            p_ = hu._pos_from_vecs(geom, vecs)
            ids = list(pk)
            H_ = hu.fit_homography([p_[i] for i in ids], [pk[i] for i in ids])["H"]
        wl, _, Hl, _ = hu.to_local_frame(
            p_, np.zeros(2), H_, first, second, mirror=mirror
        )
        hs.append(h_)
        for i in geom["ids"]:
            disp_pts[i].append(np.linalg.norm(wl[i] - world[i]))
        disp_test.append(np.linalg.norm(hu.transform(test_px, Hl) - base_test, axis=1))
    disp_test = np.array(disp_test)
    sens = {
        "noise": f"uniform ±{hu.SIGMA_LASER_M * 100:.0f} cm on laser readings and ±{hu.SIGMA_PX:.0f} px on picks, {args.runs} runs",
        "camera_h_range95_m": hu._range95(hs),
        "point_r95_m": {i: hu._r95(d) for i, d in disp_pts.items()},
        "ground_r95_m_for_test_pixels": {
            "median": float(np.median(np.percentile(disp_test, 95, axis=0))),
            "max": float(np.max(np.percentile(disp_test, 95, axis=0))),
            "pixels": "5x3 grid over the lower 55% of the frame",
        },
        "laser_only": geom["sensitivity"],
    }
    if K > 1:
        sens["cluster_rotation_range95_deg"] = hu._range95(rots)
    flags = [f"laser only: {f}" for f in geom["sensitivity"]["flags"]]
    if sens["camera_h_range95_m"] > hu.SPREAD_FLAG_M:
        flags.append(
            f"camera height poorly determined (95% range {sens['camera_h_range95_m']:.2f} m)"
        )
    for i, r in sens["point_r95_m"].items():
        if 2 * r > hu.SPREAD_FLAG_M:
            flags.append(f"{i}: position poorly determined (moves up to {r:.2f} m)")
    if 2 * sens["ground_r95_m_for_test_pixels"]["max"] > hu.SPREAD_FLAG_M:
        flags.append(
            f"mapped ground positions move up to {sens['ground_r95_m_for_test_pixels']['max']:.2f} m under noise"
        )
    sens["flags"] = flags

    # ---- lens candidates: which one puts the camera where the laser says? ----
    lens_rows = None
    if profile is not None:
        cands = [(f"{profile['name']} (used)", profile)] + [
            (
                f"{k}: {a['lens_label']} by {a['calibrated_by']}",
                {**profile, "K": np.array(a["K"]), "D": np.array(a["D"])},
            )
            for k, a in profile.get("alternatives", {}).items()
        ]
        lens_rows = hu.compare_lens_profiles(world, picks, lens, cands, h, cam_xy)

    # ---- validation: measured ground distances reproduced through H ----
    mapped = {i: hu.transform([picks[i]], H)[0] for i in picks}
    z = geom["z"]
    dist_check = []
    for t, a, b, d in geom["meas_list"]:
        if t == "ground":
            dh = np.sqrt(max(d**2 - (z[a] - z[b]) ** 2, 0))
            dist_check.append(
                {
                    "a": a,
                    "b": b,
                    "measured_horizontal_m": dh,
                    "through_H_m": float(np.linalg.norm(mapped[a] - mapped[b])),
                    "diff_m": float(np.linalg.norm(mapped[a] - mapped[b]) - dh),
                }
            )

    # ---- status ----
    if lens is not None and "provisional" in str(profile.get("status", "")):
        status_reasons.append(
            "lens profile is a published one from another camera of the same model"
        )
    if geom["h_measured"] is None:
        status_reasons.append("camera height not measured")
    assumed = [i for i in geom["ids"] if meas["points"][i].get("height_assumed")]
    if assumed:
        status_reasons.append(f"assumed point heights: {', '.join(assumed)}")
    status = "provisional" if (K > 1 or status_reasons) else "master"

    # ---- check images ----
    tag = f"{cfg['camera']} v{next_version(calib_dir / 'calibration_master.json')} {status.upper()}"
    ref = cv2.imread(str(calib_dir / pj.get("reference_frame", "reference_frame.png")))
    if ref is not None:
        hu.draw_frame_check(
            ref, H, picks, world, cam_xy, tag, checks / "build_frame.jpg"
        )
    else:
        warnings.append("reference_frame.png not found: no frame check image")
    hu.draw_plan_check(
        geom,
        world,
        cam_xy,
        laser_res,
        f"{cfg['site']} {cfg['camera']} — {status}, camera height {h:.2f} m (local frame: {first} = origin, +x toward {second})",
        checks / "build_plan.png",
        H_p2g=H,
        img_size=fitted_size,
    )

    # ---- report ----
    L = list(report)
    L += [
        "",
        f"WITH PICKED PIXELS ({len(picks)} points, lens: {lens['name'] if lens else 'none'})",
    ]
    if K > 1:
        L.append(
            f"  !! PROVISIONAL: clusters {', '.join(geom['comp_names'])} were joined through the picked pixels, "
            "not through measured distances."
        )
        for n_, r_ in joint_info["rotation_deg"].items():
            L.append(
                f"     cluster {n_} rotation around the camera: {r_:.1f}°"
                f" (95% range under noise {sens['cluster_rotation_range95_deg']:.1f}°),"
                f" mirrored: {joint_info['mirrored'][n_]}"
            )
    L.append(
        f"  Camera height: {h:.2f} m (95% range {sens['camera_h_range95_m']:.2f} m)"
    )
    if mirror:
        L.append(
            "  (frame mirrored so it is right-handed with z up, decided by the lens + H)"
        )
    if implied:
        L.append(
            f"  Camera implied by lens + H: height {implied['xyz'][2]:.2f} m, "
            f"{np.linalg.norm(np.array(implied['xyz'][:2]) - cam_xy):.2f} m from the laser camera position "
            f"(axis ratio {implied['axis_ratio']:.3f}, angle {implied['axis_angle_deg']:.1f}°; 1.000 / 90° = perfect)"
        )
    L.append(
        "  Miss per measurement in this solve (cm): "
        + ", ".join(
            f"{a}{'-' + b if b else '-cam'} {r * 100:+.1f}"
            for (t, a, b, _), r in zip(geom["meas_list"], laser_res)
        )
    )
    L.append("")
    L.append("  point   pixel miss   pixel->ground miss   held-out error")
    pres = {
        i: float(
            np.linalg.norm(hu.transform([world[i]], np.linalg.inv(H))[0] - picks[i])
        )
        for i in picks
    }
    gres = {i: float(np.linalg.norm(mapped[i] - world[i])) for i in picks}
    for i in geom["ids"]:
        lo = f"{loo[i]:.2f} m" if loo[i] is not None else "n/a"
        L.append(f"  {i:<6}  {pres[i]:7.1f} px   {gres[i]:10.3f} m       {lo}")
    L.append(
        f"  Held-out (leave one out{', re-solving the cluster rotation' if K > 1 else ''}): "
        f"RMS {np.sqrt(np.mean(np.square(loo_vals))):.2f} m, max {max(loo_vals):.2f} m"
    )
    L.append("")
    L.append("  Measured ground distances reproduced through H:")
    for d in dist_check:
        L.append(
            f"    {d['a']}-{d['b']}: measured {d['measured_horizontal_m']:.3f} m, through H {d['through_H_m']:.3f} m ({d['diff_m'] * 100:+.1f} cm)"
        )
    L.append("")
    L.append(f"  Noise test ({sens['noise']}):")
    L.append(
        "    point movement (95th pct, m): "
        + ", ".join(f"{i} {r:.2f}" for i, r in sens["point_r95_m"].items())
    )
    gt = sens["ground_r95_m_for_test_pixels"]
    L.append(
        f"    mapped ground position of test pixels moves: median {gt['median']:.2f} m, worst {gt['max']:.2f} m (95th pct)"
    )
    for fl in flags:
        L.append(f"  FLAG: {fl}")
    if lens_rows:
        L.append("")
        L.append(
            "  Lens candidates (same picks and ground positions; a good lens puts the camera at the laser height):"
        )
        L.append(
            "    profile                                              fx    H rms   implied h   xy off   axis ratio/angle"
        )
        for r in lens_rows:
            L.append(
                f"    {r['profile'][:50]:<50} {r['fx']:6.0f}  {r['H_fit_rms_m']:.3f}   {r['implied_height_m']:6.2f} m  {r['implied_xy_offset_m']:5.2f} m   {r['axis_ratio']:.3f} / {r['axis_angle_deg']:.1f}°"
            )
    for wn in warnings:
        if wn not in geom["warnings"]:
            L.append(f"  ! {wn}")
    L.append("")
    L.append(f"STATUS: {status.upper()}" + ("" if not status_reasons else " because:"))
    for r in status_reasons:
        L.append(f"  - {r}")

    # ---- bundle ----
    out = calib_dir / "calibration_master.json"
    bundle = {
        "camera_position_id": cfg["camera"],
        "site": cfg["site"],
        "version": next_version(out),
        "date": TODAY,
        "method": "field",
        "status": status,
        "status_reasons": status_reasons,
        "H": H,
        "H_maps": "pixels at fitted_image_size, undistorted with lens.new_K -> ground meters in crs. Use homography_utils.apply_homography.",
        "fitted_image_size": list(fitted_size),
        "lens": (
            None
            if lens is None
            else {
                "name": lens["name"],
                "mode": lens["mode"],
                "model": lens["model"],
                "calib_size": lens["calib_size"],
                "K": lens["K"],
                "D": lens["D"],
                "new_K": lens["new_K"],
                "balance": lens["balance"],
                "profile_file": rel(cfg["lens_profile"]),
                "status": profile.get("status"),
            }
        ),
        "camera_xyz_m": [float(cam_xy[0]), float(cam_xy[1]), float(h)],
        "camera_xyz_implied_by_H_and_lens": implied["xyz"] if implied else None,
        "crs": "local",
        "crs_note": f"origin = {first}, +x toward {second}, right-handed, z up, meters. Georeference later.",
        "points": {
            i: {
                "cluster": geom["comp_names"][geom["comp_of"][i]],
                "ground_xy_m": world[i],
                "height_m": z[i],
                "pixel": picks[i],
                "pixel_residual_px": pres[i],
                "ground_residual_m": gres[i],
                "held_out_error_m": loo[i],
            }
            for i in geom["ids"]
        },
        "measurement_residuals_m": [
            {"type": t, "a": a, "b": b, "measured_m": d, "residual_m": float(r)}
            for (t, a, b, d), r in zip(geom["meas_list"], laser_res)
        ],
        "held_out": {
            "method": "leave one out"
            + (
                " (cluster rotation and H re-solved without that pixel)"
                if K > 1
                else ""
            ),
            "errors_m": loo,
            "rms_m": float(np.sqrt(np.mean(np.square(loo_vals)))),
            "max_m": float(max(loo_vals)),
        },
        "ground_distance_check": dist_check,
        "geometry": {
            "clusters": dict(zip(geom["comp_names"], geom["comps"])),
            "free_camera_height_per_cluster_m": dict(
                zip(geom["comp_names"], [f["h"] for f in geom["free"]])
            ),
            "shared_camera_height_laser_only_m": geom["joint"]["h"],
            "joined_through_pixels": joint_info,
            "laser_offset_m": geom["offset"],
        },
        "sensitivity": sens,
        "lens_candidates": lens_rows,
        "inputs": {
            "field_measurements": rel(calib_dir / "field_measurements.json"),
            "homo_pick_points": rel(calib_dir / "homo_pick_points.json"),
            "reference_frame": rel(
                calib_dir / pj.get("reference_frame", "reference_frame.png")
            ),
            "reference_clip": pj.get("clip_id"),
            "reference_time_s": pj.get("time_s"),
        },
        "notes": "Built by Detection/calibration/3.0_build_homography.py. Full report in checks/build_report.txt.",
    }
    json.dump(jsonable(bundle), open(out, "w"), indent=1)
    (checks / "build_report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nSaved {rel(out)} (version {bundle['version']}, {status})")
    print(f"Saved {rel(checks / 'build_report.txt')}, build_frame.jpg, build_plan.png")


# ============================ .yamlMeasure route ============================
def build_points(cfg, args):
    """.yamlMeasure route: field_measurements.yaml (tape distances between picked letters) + picks + lens."""
    import yaml

    hd, calib_dir = cfg["homography_dir"], cfg["calib_dir"]
    y = yaml.safe_load(open(hd / "field_measurements.yaml")) or {}
    pj_path = hd / "homo_pick_points.json"
    if not pj_path.exists():
        raise SystemExit(
            f"No {rel(pj_path)}: pick the points first (2.0_homo_pick_points.py, step 2.0)"
        )
    pj = json.load(open(pj_path))
    picks = {p["name"]: np.array(p["pixel"], float) for p in pj["points"]}
    if not cfg["lens_profile"]:
        raise SystemExit("This route needs the camera's lens_profile in site.json")
    profile = hu.load_lens_profile(cfg["lens_profile"])
    lens = hu.lens_setup(profile)
    if pj.get("lens_profile") != lens["name"] or not np.allclose(
        np.array(pj["new_K"]), lens["new_K"], atol=1e-3
    ):
        raise SystemExit(
            "The points were picked with different lens settings. Re-pick them."
        )

    # ---- read and check the measurements against the picked letters ----
    dists, problems = [], []
    for r in y.get("measurements") or []:
        a, b, v = (
            str(r.get("from", "")).upper(),
            str(r.get("to", "")).upper(),
            r.get("m"),
        )
        if a not in picks or b not in picks:
            problems.append(f"{a}-{b}: letter not picked")
        elif not isinstance(v, (int, float)) or v <= 0:
            problems.append(f"{a}-{b}: no valid number")
        else:
            dists.append((a, b, float(v)))
    if problems:
        raise SystemExit(
            "field_measurements.yaml has problems:\n  " + "\n  ".join(problems)
        )
    if len(dists) < 5:
        raise SystemExit(
            f"Need at least 5 measurements (have {len(dists)}): 4 camera unknowns + 1 spare"
        )
    used = sorted({n for d in dists for n in d[:2]})
    unused = sorted(set(picks) - set(used))
    heights = {
        n: float(v.get("height_m", 0))
        for n, v in (y.get("points") or {}).items()
        if isinstance(v, dict)
    }
    pk = {n: picks[n] for n in used}

    # ---- fit the camera ----
    sol = hu.solve_camera_model(pk, dists, lens["new_K"], heights)
    first, second = dists[0][0], dists[0][1]
    world, cam_xy, H, _ = hu.to_local_frame(
        sol["pos"], np.zeros(2), sol["H_p2g"], first, second
    )

    # ---- held out: refit without each measurement, predict it ----
    loo = []
    for k, (a, b, d) in enumerate(dists):
        s_ = hu.solve_camera_model(
            pk, dists[:k] + dists[k + 1 :], lens["new_K"], heights, init=sol["x"]
        )
        pred = float(np.linalg.norm(s_["pos"][a] - s_["pos"][b]))
        loo.append(
            {"a": a, "b": b, "measured_m": d, "predicted_m": pred, "miss_m": pred - d}
        )
    loo_rms = float(np.sqrt(np.mean([r["miss_m"] ** 2 for r in loo])))

    # ---- noise test: tape +-1 cm, picks +-2 px ----
    rng = np.random.default_rng(0)
    w, h_img = pj["frame_size"]
    test_px = np.array(
        [
            [u, v]
            for v in np.linspace(0.45 * h_img, 0.95 * h_img, 3)
            for u in np.linspace(0.1 * w, 0.9 * w, 5)
        ]
    )
    base = hu.transform(test_px, H)
    hs, mv = [], []
    for _ in range(args.runs):
        dd = [
            (a, b, d + rng.uniform(-hu.SIGMA_LASER_M, hu.SIGMA_LASER_M))
            for a, b, d in dists
        ]
        pp = {n: p + rng.uniform(-hu.SIGMA_PX, hu.SIGMA_PX, 2) for n, p in pk.items()}
        s_ = hu.solve_camera_model(pp, dd, lens["new_K"], heights, init=sol["x"])
        _, _, H_, _ = hu.to_local_frame(
            s_["pos"], np.zeros(2), s_["H_p2g"], first, second
        )
        hs.append(s_["height_m"])
        mv.append(np.linalg.norm(hu.transform(test_px, H_) - base, axis=1))
    mv = np.percentile(np.array(mv), 95, axis=0)
    sens = {
        "noise": f"tape ±{hu.SIGMA_LASER_M * 100:.0f} cm, picks ±{hu.SIGMA_PX:.0f} px, {args.runs} runs",
        "camera_height_range95_m": hu._range95(hs),
        "ground_move_95pct_m": {"median": float(np.median(mv)), "max": float(mv.max())},
    }

    # ---- tape-only rigidity (information) ----
    nbr = {n: set() for n in used}
    for a, b, _ in dists:
        nbr[a].add(b)
        nbr[b].add(a)
    rigid = {first, second}
    grew = True
    while grew:
        grew = False
        for n in used:
            if n not in rigid and len(nbr[n] & rigid) >= 2:
                rigid.add(n)
                grew = True

    # ---- status ----
    reasons = []
    if "provisional" in str(profile.get("status", "")):
        reasons.append(
            "lens profile is a published one from another camera of the same model"
        )
    if y.get("camera_height_measured_m") is None:
        reasons.append(
            "camera height not measured (fitted from the tape measurements and the lens)"
        )
    if loo_rms > 0.10:
        reasons.append(f"held-out error {loo_rms:.2f} m (> 0.10 m)")
    status = "provisional" if reasons else "master"

    out = calib_dir / "calibration_master.json"
    version = next_version(out)
    if out.exists():  # keep every earlier bundle
        (hd / "archive").mkdir(exist_ok=True)
        prev = hd / "archive" / f"calibration_v{version - 1}.json"
        if not prev.exists():
            prev.write_text(out.read_text())
            print(f"Previous bundle kept as {rel(prev)}")
    bundle = {
        "camera_position_id": cfg["camera"],
        "site": cfg["site"],
        "version": version,
        "date": TODAY,
        "method": "yamlMeasure (camera model fitted to homography/field_measurements.yaml)",
        "status": status,
        "status_reasons": reasons,
        "H": H,
        "H_maps": "pixels at fitted_image_size, undistorted with lens.new_K -> ground meters in crs. Use homography_utils.apply_homography.",
        "fitted_image_size": list(pj["frame_size"]),
        "lens": {
            "name": lens["name"],
            "mode": lens["mode"],
            "model": lens["model"],
            "calib_size": lens["calib_size"],
            "K": lens["K"],
            "D": lens["D"],
            "new_K": lens["new_K"],
            "balance": lens["balance"],
            "profile_file": rel(cfg["lens_profile"]),
            "status": profile.get("status"),
            "focal_scale_fitted": sol["focal_scale"],
        },
        "camera_xyz_m": [float(cam_xy[0]), float(cam_xy[1]), sol["height_m"]],
        "camera_tilt_deg": sol["pitch_deg"],
        "camera_roll_deg": sol["roll_deg"],
        "crs": "local",
        "crs_note": f"origin = {first}, +x toward {second}, right-handed, z up, meters. Georeference later.",
        "points": {
            n: {
                "ground_xy_m": world[n],
                "pixel": picks[n],
                "note": (
                    (y.get("points") or {}).get(n)
                    if not isinstance((y.get("points") or {}).get(n), dict)
                    else (y.get("points") or {}).get(n).get("note")
                ),
            }
            for n in used
        },
        "measurement_residuals_m": [
            {"a": a, "b": b, "measured_m": d, "residual_m": r}
            for (a, b, d), r in zip(dists, sol["residuals_m"])
        ],
        "held_out": {
            "method": "refit without each measurement, predict it",
            "rows": loo,
            "rms_m": loo_rms,
        },
        "sensitivity": sens,
        "spare_measurements": sol["redundancy"],
        "fixed_by_tape_alone": sorted(rigid),
        "inputs": {
            "field_measurements": rel(hd / "field_measurements.yaml"),
            "homo_pick_points": rel(pj_path),
            "reference_frame": rel(
                hd / pj.get("reference_frame", "reference_frame.png")
            ),
        },
        "notes": "Built by 3.0_build_homography.py (.yamlMeasure route). Report: homography/build_report.txt",
    }
    json.dump(jsonable(bundle), open(out, "w"), indent=1)

    # ---- checks: frame + plan ----
    ref = cv2.imread(str(hd / pj.get("reference_frame", "reference_frame.png")))
    tag = f"{cfg['camera']} v{version} {status.upper()}"
    if ref is not None:
        hu.draw_frame_check(
            ref,
            H,
            {n: picks[n] for n in used},
            world,
            cam_xy,
            tag,
            hd / "build_frame.jpg",
        )
    calib = dict(
        bundle,
        H=H,
        lens={
            k: (np.array(v) if k in ("K", "D", "new_K") else v)
            for k, v in bundle["lens"].items()
        },
    )
    sa_path = calib_dir / "study_area_px.json"
    hu.draw_site_plan(
        calib,
        world,
        dists,
        hd / "plan.png",
        f"{cfg['site']} / {cfg['camera']}: calibration v{version} ({status})",
        study_area_px=json.load(open(sa_path)) if sa_path.exists() else None,
    )

    # ---- report ----
    L = [
        f"{cfg['site']} / {cfg['camera']} — calibration v{version} ({status}), .yamlMeasure route, {TODAY}",
        "",
    ]
    L.append(
        f"Inputs: {len(used)} points used ({', '.join(used)}), {len(dists)} tape measurements"
        + (f"; picked but not measured: {', '.join(unused)}" if unused else "")
    )
    L.append(
        f"Camera: height {sol['height_m']:.2f} m (95% range under noise {sens['camera_height_range95_m']:.2f} m), "
        f"tilt {sol['pitch_deg']:.1f}° down, roll {sol['roll_deg']:.1f}°, focal correction ×{sol['focal_scale']:.3f}"
    )
    L.append(
        f"Spare measurements: {sol['redundancy']}   |   fixed by the tape alone: {', '.join(sorted(rigid))}"
    )
    L.append("")
    L.append("  measurement      measured   fit miss   held-out miss")
    for (a, b, d), r, l_ in zip(dists, sol["residuals_m"], loo):
        L.append(
            f"  {a}-{b:<12} {d:8.3f} m  {r * 100:+7.1f} cm   {l_['miss_m'] * 100:+7.1f} cm"
        )
    L.append(f"Held-out RMS: {loo_rms * 100:.1f} cm")
    L.append(
        f"Noise test ({sens['noise']}): ground positions move median {sens['ground_move_95pct_m']['median']:.2f} m, "
        f"worst {sens['ground_move_95pct_m']['max']:.2f} m (95th pct)"
    )
    L.append("")
    L.append(f"STATUS: {status.upper()}" + (" because:" if reasons else ""))
    L += [f"  - {r}" for r in reasons]
    (hd / "build_report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(
        f"\nSaved {rel(out)} (v{version}) and homography/build_report.txt, build_frame.jpg, plan.png"
    )


# ============================== imported route ==============================
def build_imported(cfg, args):
    """WILDTRACK: wrap H_<cam>_master.npy (from homography_calibration_imported.py)."""
    calib_dir, cam = cfg["calib_dir"], cfg["camera"]
    H_path = calib_dir / f"H_{cam}_master.npy"
    if not H_path.exists():
        raise SystemExit(
            f"No {rel(H_path)}. Run homography_calibration_imported.py first."
        )
    H = np.load(H_path)
    root = cfg["dataset_root"]
    if not root.exists():
        raise SystemExit(
            f"Dataset not found at {root} (needed for the camera position and the ground-truth check)"
        )
    Kc, R, tvec = hu.wildtrack_calibration(root, cfg["calib_name"])
    H_calib = np.diag([0.01, 0.01, 1.0]) @ np.linalg.inv(
        Kc @ np.column_stack([R[:, 0], R[:, 1], tvec])
    )
    S = H @ np.linalg.inv(
        H_calib
    )  # WILDTRACK ground frame -> site CRS (rigid, from the imported script)
    S /= S[2, 2]
    cam_cm = -R.T @ tvec
    cam_xy = hu.transform([cam_cm[:2] / 100], S)[0]
    frame0 = sorted(cfg["frames_dir"].glob("*.png"))[0]
    h_img, w_img = cv2.imread(str(frame0)).shape[:2]

    errors = []
    for f in sorted((root / "annotations_positions").glob("*.json")):
        for person in json.load(open(f)):
            v = next(v for v in person["views"] if v["viewNum"] == cfg["view_num"])
            if v["xmin"] == -1:
                continue
            g = hu.transform([[(v["xmin"] + v["xmax"]) / 2, v["ymax"]]], H_calib)[0]
            pid = person["positionID"]
            truth = np.array([-3.0 + 0.025 * (pid % 480), -9.0 + 0.025 * (pid // 480)])
            errors.append(np.linalg.norm(g - truth))
    errors = np.array(errors)

    out = calib_dir / "calibration_master.json"
    bundle = {
        "camera_position_id": cam,
        "site": cfg["site"],
        "version": next_version(out),
        "date": TODAY,
        "method": "imported",
        "status": "master",
        "status_reasons": [],
        "H": H,
        "H_maps": f"pixels at fitted_image_size -> ground meters in {cfg['crs']}. Use homography_utils.apply_homography.",
        "fitted_image_size": [w_img, h_img],
        "lens": {
            "name": f"WILDTRACK {cfg['calib_name']} intrinsic_zero",
            "mode": "dataset frames, already undistorted",
            "model": "pinhole",
            "K": Kc,
            "D": None,
            "new_K": None,
        },
        "camera_xyz_m": [
            float(cam_xy[0]),
            float(cam_xy[1]),
            float(abs(cam_cm[2]) / 100),
        ],
        "crs": cfg["crs"],
        "crs_note": "aligned to UTM with the Google Earth points in homo_pick_points.json (homography_calibration_imported.py)",
        "check_vs_ground_truth": {
            "what": "box bottom-centre of WILDTRACK annotations vs their ground-grid position (WILDTRACK frame)",
            "n": int(len(errors)),
            "median_m": float(np.median(errors)),
            "p90_m": float(np.percentile(errors, 90)),
        },
        "inputs": {
            "H": rel(H_path),
            "calibration": f"{cfg['calib_name']} (dataset calibrations/)",
        },
        "notes": "Wrapper around H_<cam>_master.npy so WILDTRACK and own sites are read the same way.",
    }
    json.dump(jsonable(bundle), open(out, "w"), indent=1)
    print(
        f"Camera at {cam_xy.round(2).tolist()}, height {abs(cam_cm[2]) / 100:.2f} m; fitted at {w_img}x{h_img}"
    )
    print(
        f"Ground-truth check: {len(errors)} people, median {np.median(errors):.2f} m, 90% under {np.percentile(errors, 90):.2f} m"
    )
    print(f"Saved {rel(out)} (version {bundle['version']}, imported/master)")


def main():
    import types

    args = types.SimpleNamespace(runs=NOISE_RUNS, geometry_only=False)
    cfg = load_config(SITE, CAMERA)
    routes = {
        "yamlmeasure": build_points,
        "laser": build_field,
        "imported": build_imported,
    }
    method = str(METHOD).lstrip(".").lower()
    if method not in routes:
        raise SystemExit(
            f'METHOD must be ".yamlMeasure", "laser" or "imported" (got {METHOD!r})'
        )
    print(f"{cfg['site']} / {cfg['camera']}: {METHOD} route")
    routes[method](cfg, args)
    g = hu.write_study_area_ground(
        SITE, CAMERA
    )  # keep the meter outline in step with the new bundle
    if g:
        print(f"Rewrote {g} with the new calibration")
    import plan_maps as pm

    sc = pm.write_scene(SITE, CAMERA)  # map 1: frame with the ground grid + plan
    if sc:
        print(f"Saved {sc} (map 1)")


if __name__ == "__main__":
    main()
