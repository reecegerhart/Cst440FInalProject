"""
nano_collect.py - collect measurements from the Arduino Nano running TrigNano.ino

Sends test angles to the Nano over USB serial, reads back its sin/cos predictions and timing,
and prints accuracy, speed and (optionally) a comparison with the Python model.

Setup:   pip install pyserial numpy      (tensorflow only if you use --model)
Run:     python nano_collect.py                         # auto-detects the port, uses testdata.csv
         python nano_collect.py --port COM5
         python nano_collect.py --model trig_model.tflite   # also compare with the Python model

IMPORTANT: close the Arduino Serial Monitor first. Only one program can use the port.

Output:  device_results.csv (one row per angle) and a summary printed to the screen.
"""
import argparse
import csv
import sys
import time

import numpy as np
import serial
import serial.tools.list_ports

TAN_SKIP_COS = 0.1       # tan error ignores angles where |cos| < 0.1 (tan blows up near 90/270)


def find_port():
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        text = f"{p.description} {p.manufacturer} {p.hwid}".lower()
        if "nano" in text or "arduino" in text or "2341" in text:
            return p.device
    if len(ports) == 1:
        return ports[0].device
    names = ", ".join(p.device for p in ports) or "none found"
    sys.exit(f"Could not pick a port automatically (ports: {names}). Use --port COM5 (or similar).")


def read_until(ser, token, timeout):
    """Read lines until one contains `token`. Returns (matching_line, all_lines) or (None, lines)."""
    end = time.time() + timeout
    lines = []
    while time.time() < end:
        raw = ser.readline()
        if not raw:
            continue
        line = raw.decode("utf-8", errors="replace").strip()
        lines.append(line)
        if token in line:
            return line, lines
    return None, lines


def ask(ser, command, token, timeout=3.0, retries=3):
    """Send a command and wait for a reply line containing `token`."""
    for _ in range(retries):
        ser.write((command + "\n").encode())
        line, lines = read_until(ser, token, timeout)
        if line is not None:
            return line, lines
        ser.reset_input_buffer()
    sys.exit(f"No reply to '{command}'. Is TrigNano.ino uploaded, and is the Serial Monitor closed?")


def load_test_angles(path):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        sys.exit(f"{path} is empty")
    if "degrees" in rows[0]:
        degs = [float(r["degrees"]) for r in rows]
    elif "x" in rows[0]:
        degs = [float(np.rad2deg(float(r["x"]))) for r in rows]
    else:
        sys.exit(f"{path} needs a 'degrees' or 'x' column")
    cats = [r.get("category", "all") for r in rows]
    if "category" not in rows[0]:
        print("Note: no 'category' column, so there is no per-category table. If this is the "
              "training file, run make_testdata.py to build testdata.csv.")
    return degs, cats


def python_model(path):
    import tensorflow as tf                      # imported late: only needed for --model
    interp = tf.lite.Interpreter(model_path=path)
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]

    def predict(x):
        interp.set_tensor(inp["index"], np.array([[x]], dtype=np.float32))
        interp.invoke()
        y = interp.get_tensor(out["index"])[0]
        return float(y[0]), float(y[1])
    return predict


def summarize(res, cats):
    p_sin, p_cos, t_sin, t_cos = res["p_sin"], res["p_cos"], res["t_sin"], res["t_cos"]
    err_s, err_c = np.abs(p_sin - t_sin), np.abs(p_cos - t_cos)
    dist = np.hypot(p_sin - t_sin, p_cos - t_cos)

    ok = np.abs(t_cos) >= TAN_SKIP_COS
    with np.errstate(divide="ignore", invalid="ignore"):
        tan_err = np.abs(p_sin[ok] / p_cos[ok] - t_sin[ok] / t_cos[ok])
    tan_err = tan_err[np.isfinite(tan_err)]

    print("\n=== Accuracy on the Nano ===")
    if len(set(cats)) > 1:
        print(f"  {'category':<10}{'rows':>5}  {'sin':>7} {'cos':>7}   {'accuracy':>8}")
        for cat in dict.fromkeys(cats):
            m = np.array([c == cat for c in cats])
            print(f"  {cat:<10}{m.sum():>5}  {err_s[m].mean():>7.4f} {err_c[m].mean():>7.4f}   "
                  f"{(1 - dist[m].mean() / 2) * 100:>7.2f}%")
    print(f"\n  Rows                 {len(p_sin)}")
    print(f"  Average error        sin {err_s.mean():.5f}   cos {err_c.mean():.5f}   "
          f"tan {tan_err.mean():.5f}  (tan skips {int((~ok).sum())} angles near 90/270)")
    print(f"  Largest error        sin {err_s.max():.5f}   cos {err_c.max():.5f}")
    print(f"  Accuracy             {(1 - dist.mean() / 2) * 100:.2f}%")
    us = res["us"]
    print(f"  Time per inference   mean {us.mean():.1f} us, min {us.min():.0f} us, max {us.max():.0f} us "
          f"(single calls, timer resolution 1 us or coarser)")


def main():
    ap = argparse.ArgumentParser(description="Collect results from the Nano running TrigNano.ino")
    ap.add_argument("--port", help="serial port, e.g. COM5 or /dev/ttyACM0 (default: auto-detect)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--data", default="testdata.csv", help="test angles (default testdata.csv)")
    ap.add_argument("--out", default="device_results.csv")
    ap.add_argument("--model", help="optional float .tflite to compare with, e.g. trig_model.tflite")
    args = ap.parse_args()

    degs, cats = load_test_angles(args.data)
    port = args.port or find_port()
    print(f"Opening {port} at {args.baud} baud")
    # serial_for_url also accepts real ports like COM5 and test URLs like socket://host:port
    ser = serial.serial_for_url(port, baudrate=args.baud, timeout=0.5)
    time.sleep(2)                    # let the board finish starting up
    ser.reset_input_buffer()

    # --- board and model info
    _, lines = ask(ser, "info", "INFO end")
    info = [l[l.index("INFO ") + 5:] for l in lines if "INFO " in l and "INFO end" not in l]
    print("\n=== Board info ===")
    for l in info:
        print("  " + l.replace("=", ": ", 1))

    # --- timing benchmark
    line, _ = ask(ser, "bench", "BENCH", timeout=10)
    bench = dict(kv.split("=") for kv in line[line.index("BENCH") + 6:].split())
    print(f"\n=== Speed ===\n  {bench['calls']} inferences in {bench['total_us']} us "
          f"-> {float(bench['avg_us']):.2f} us per inference (average)")

    # --- test angles
    keys = ["deg", "wrapped", "p_sin", "p_cos", "t_sin", "t_cos", "us"]
    rows = []
    print(f"\nSending {len(degs)} angles from {args.data} ...")
    for i, d in enumerate(degs, 1):
        line, _ = ask(ser, f"csv {d!r}", "DATA,")
        vals = line[line.index("DATA,") + 5:].split(",")
        rows.append([float(v) for v in vals])
        if i % 25 == 0 or i == len(degs):
            print(f"  {i}/{len(degs)}")
    ser.close()

    arr = np.array(rows)
    res = {k: arr[:, j] for j, k in enumerate(keys)}

    # --- compare with the Python model
    if args.model:
        py = python_model(args.model)
        ref = np.array([py(float(w)) for w in res["wrapped"]])
        diff = np.maximum(np.abs(ref[:, 0] - res["p_sin"]), np.abs(ref[:, 1] - res["p_cos"]))
        print(f"\n=== Nano vs {args.model} (same angles) ===")
        print(f"  Largest difference between the Nano and Python predictions: {diff.max():.2e}")
        print(f"  Mean difference: {diff.mean():.2e}")

    summarize(res, cats)

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "degrees", "wrapped_rad", "pred_sin", "pred_cos",
                    "true_sin", "true_cos", "err_sin", "err_cos", "inference_us"])
        for c, r in zip(cats, rows):
            w.writerow([c, r[0], r[1], r[2], r[3], r[4], r[5], abs(r[2] - r[4]), abs(r[3] - r[5]), r[6]])
    print(f"\nSaved every row to {args.out}")


if __name__ == "__main__":
    main()
