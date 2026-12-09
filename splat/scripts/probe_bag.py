"""Print what a robocar bag holds that matters for splatting.
usage: probe_bag.py TAR"""
import sys, itertools
import numpy as np
from bagio import open_bag, iter_msgs

reader, ts = open_bag(sys.argv[1])
summ = reader.get_summary()
print("chunks:", len(summ.chunk_indexes), "| start/end ns:", summ.statistics.message_start_time, summ.statistics.message_end_time)
t0 = summ.statistics.message_start_time

for topic in ("/oak/rgb/camera_info", "/oak/stereo/camera_info"):
    for _, t, m in itertools.islice(iter_msgs(reader, ts, [topic]), 1):
        print(f"\n{topic}: frame={m.header.frame_id} {m.width}x{m.height} model={m.distortion_model}")
        print("  K", np.round(m.k, 3).tolist()); print("  D", np.round(m.d, 5).tolist())
        print("  P", np.round(m.p, 3).tolist())

for topic in ("/oak/rgb/image_raw", "/oak/stereo/image_raw"):
    stamps = []
    for i, (_, t, m) in enumerate(iter_msgs(reader, ts, [topic], end_ns=t0 + 5_000_000_000)):
        if i == 0:
            a = np.frombuffer(m.data, np.uint8)
            print(f"\n{topic}: frame={m.header.frame_id} {m.width}x{m.height} enc={m.encoding} step={m.step} bytes={len(m.data)}")
        stamps.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
    print(f"  fps over first 5 s: {(len(stamps) - 1) / (stamps[-1] - stamps[0]):.1f}")

print("\n/tf_static:")
for _, t, m in iter_msgs(reader, ts, ["/tf_static"]):
    for tr in m.transforms:
        q, p = tr.transform.rotation, tr.transform.translation
        print(f"  {tr.header.frame_id} -> {tr.child_frame_id}: t=({p.x:.3f},{p.y:.3f},{p.z:.3f}) q=({q.x:.3f},{q.y:.3f},{q.z:.3f},{q.w:.3f})")

for topic in ("/odometry/filtered", "/odom", "/wheel/odom"):
    xy, tt, frames = [], [], set()
    for _, t, m in iter_msgs(reader, ts, [topic]):
        p = m.pose.pose.position; xy.append((p.x, p.y)); tt.append(t); frames.add((m.header.frame_id, m.child_frame_id))
    xy, tt = np.array(xy), (np.array(tt) - t0) * 1e-9
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    moving = step / np.maximum(np.diff(tt), 1e-6) > 0.05
    print(f"\n{topic}: n={len(xy)} frames={frames} path length {step.sum():.1f} m, "
          f"bbox {np.ptp(xy[:, 0]):.1f} x {np.ptp(xy[:, 1]):.1f} m, moving {moving.mean() * 100:.0f}% of the time, "
          f"start {xy[0].round(2).tolist()} end {xy[-1].round(2).tolist()}")
    # coarse timeline: distance covered per minute
    mins = (tt[1:] // 60).astype(int)
    print("  m/minute:", [round(float(step[mins == k].sum()), 1) for k in range(mins.max() + 1)])

print("\n/drive_gate/state changes:")
last = None
for _, t, m in iter_msgs(reader, ts, ["/drive_gate/state"]):
    if m.data != last: print(f"  {(t - t0) * 1e-9:7.1f}s {m.data}"); last = m.data
