import socket, time, json, math, base64
P = [tuple(map(float, l.split(","))) for l in open(r"C:/Users/cngam/Downloads/sdsandbox-master/sdsandbox-master/sdsim/Assets/Resources/Track/track2_path.txt") if l.strip()]
P = [(p[0], p[2]) for p in P]; N = len(P)
s = socket.create_connection(("127.0.0.1", 9091), timeout=5); s.settimeout(0.02)
dec = json.JSONDecoder(); buf = ""; last = None
def send(m): s.sendall(json.dumps(m).encode())
def pump():
    global buf, last
    try: buf += s.recv(1 << 20).decode("utf-8", "ignore")
    except socket.timeout: pass
    i = 0
    while True:
        j = buf.find("{", i)
        if j < 0: break
        try: m, end = dec.raw_decode(buf, j)
        except ValueError: break
        i = end
        if m.get("msg_type") == "telemetry": last = m
    buf = buf[i:]
def wait(sec):
    t = time.time()
    while time.time() - t < sec: pump()
wait(3)
send({"msg_type": "cam_config", "fov": "80", "fish_eye_x": "0", "fish_eye_y": "0", "img_w": "160", "img_h": "120", "img_d": "3",
      "img_enc": "JPG", "offset_x": "0", "offset_y": "1.59", "offset_z": "0.553", "rot_x": "2.4", "rot_y": "0", "rot_z": "0"})
send({"msg_type": "reset_car"}); wait(2)
t0 = time.time(); nxt = 0; shot = 0; maxcte = 0; start_node = None; laps_nodes = 0; prev = None
while time.time() - t0 < 60:
    wait(0.05)
    x, z = last["pos_x"] * 8, last["pos_z"] * 8; yaw = math.radians(last["yaw"])
    if last["pos_y"] < -0.5: print("fell off at", round(x/8,2), round(z/8,2)); break
    k = min(range(N), key=lambda i: (P[i][0]-x)**2 + (P[i][1]-z)**2)
    tx, tz = P[(k + 6) % N]; dx, dz = tx - x, tz - z
    lx = dx * math.cos(yaw) - dz * math.sin(yaw); lz = dx * math.sin(yaw) + dz * math.cos(yaw)
    err = math.degrees(math.atan2(lx, lz)); steer = max(-1, min(1, err / 25))
    thr = 0.35 if last["speed"] < 2.5 else 0.0
    send({"msg_type": "control", "steering": f"{steer:.3f}", "throttle": f"{thr:.2f}", "brake": "0.0"})
    maxcte = max(maxcte, abs(last.get("cte", 0)))
    if prev is not None: laps_nodes += (k - prev) % N if (k - prev) % N < N // 2 else 0
    prev = k
    if time.time() - t0 > nxt:
        open(f"lap_{shot:02d}.jpg", "wb").write(base64.b64decode(last["image"])); shot += 1; nxt += 4
    if laps_nodes >= N: print("completed a lap in %.1f s" % (time.time() - t0)); break
send({"msg_type": "control", "steering": "0", "throttle": "0", "brake": "1"}); wait(0.5)
print("nodes travelled", laps_nodes, "of", N, "| max |cte|", round(maxcte, 2), "| speed", round(last["speed"], 2), "| frames", shot)
