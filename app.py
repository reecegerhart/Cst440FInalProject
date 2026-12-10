"""
CST-440 Lecture 3 - Trig function application (Steps 4-5)

Loads the TensorFlow Lite model made by modelRAD.py, takes an angle in DEGREES from the
user, runs inference, and shows the predicted sin(x) and cos(x) next to the true values.

  python app.py                                 # interactive (enter angles in degrees)
  python app.py --test                          # edge cases + accuracy/size/speed report
  python app.py --model trig_model_int8.tflite  # try the quantized model
  python app.py --data testdata.csv             # score on the test dataset (make_testdata.py)
"""
import argparse
import os

import numpy as np
import tensorflow as tf

DEFAULT_MODEL = "trig_model.tflite"   # float32; the int8 models are too coarse for tan near 90/270 deg
TWO_PI = 2 * np.pi


class TrigModel:
    """Thin wrapper around a .tflite model (handles float32 and int8 models)."""

    def __init__(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path} (run modelRAD.py first)")
        self.path = path
        self.size_bytes = os.path.getsize(path)
        self.interpreter = tf.lite.Interpreter(model_path=path)
        self.interpreter.allocate_tensors()
        self.inp = self.interpreter.get_input_details()[0]
        self.out = self.interpreter.get_output_details()[0]

    def predict(self, angle_rad):
        """Return (sin, cos) predicted for an angle in radians (must be within 0..2*pi)."""
        x = np.float32(angle_rad)
        if self.inp["dtype"] == np.int8:                 # quantize the input
            scale, zero_point = self.inp["quantization"]
            x = np.clip(np.round(x / scale + zero_point), -128, 127)
        self.interpreter.set_tensor(self.inp["index"], np.array([[x]], dtype=self.inp["dtype"]))
        self.interpreter.invoke()
        y = self.interpreter.get_tensor(self.out["index"])[0].astype(np.float32)
        if self.out["dtype"] == np.int8:                 # dequantize the output
            scale, zero_point = self.out["quantization"]
            y = (y - zero_point) * scale
        return float(y[0]), float(y[1])


TAN_EPS = 1e-9   # only a (numerically) zero cos makes tan undefined, i.e. exactly 90/270 deg


def tan_from(sin_x, cos_x):
    """tan(x) = sin(x) / cos(x). Returns None only when cos is ~0 (exactly 90/270 deg)."""
    if abs(cos_x) < TAN_EPS:
        return None
    return sin_x / cos_x


def fmt_tan(value, width=0):
    return f"{'undefined':>{width}}" if value is None else f"{value:>{width}.6f}"


def true_values(angle_rad):
    return float(np.sin(angle_rad)), float(np.cos(angle_rad))


def accuracy_pct(pred, true):
    """Same metric as modelRAD.py: 1 - distance / 2, where distance is the Euclidean error
    between the predicted and true (sin, cos) pair (the largest possible distance is 2)."""
    distance = np.hypot(pred[0] - true[0], pred[1] - true[1])
    return (1.0 - distance / 2.0) * 100.0


def wrap_angle(angle_rad):
    """The model only saw 0..2*pi, so reduce any angle into that range first."""
    return float(angle_rad % TWO_PI)


# ----------------------------------------------------------------------------
# Step 4 - interactive application
# ----------------------------------------------------------------------------
def fmt_val(v, width=9):
    return f"{'n/a':>{width}}" if v is None else f"{v:>{width}.4f}"


def acc_pct(name, p, t):
    """Per-value accuracy. sin/cos use the app's metric (1 - error/2, since their range is 2);
    tan has no fixed range, so it uses relative error (1 - error/|actual|), floored at 0."""
    if p is None or t is None:
        return None
    err = abs(p - t)
    if name == "tan":
        return None if t == 0 else max(0.0, (1 - err / abs(t)) * 100)
    return (1 - err / 2) * 100


def show_result(angle_deg, wrapped, pred, true, was_wrapped):
    """Print a small model-vs-actual table for sin, cos and tan."""
    p_tan, t_tan = tan_from(*pred), tan_from(*true)
    rows = [("sin", pred[0], true[0]), ("cos", pred[1], true[1]), ("tan", p_tan, t_tan)]
    title = f"{angle_deg:g} deg" + (f"  (wrapped to {np.rad2deg(wrapped):.1f} deg)" if was_wrapped else "")
    print(f"\n  {title}")
    print(f"        {'model':>9} {'actual':>9} {'error':>9} {'accuracy':>10}")
    for name, p, t in rows:
        err = None if p is None or t is None else abs(p - t)
        acc = acc_pct(name, p, t)
        acc_cell = f"{'n/a':>10}" if acc is None else f"{acc:>9.2f}%"
        print(f"  {name}   {fmt_val(p)} {fmt_val(t)} {fmt_val(err)} {acc_cell}")
    print()


def run_interactive(model):
    print("\nTrig model: sin, cos and tan   (enter an angle in degrees, or 'exit')\n")

    while True:
        text = input("Angle (degrees): ").strip()
        if text.lower() == "exit":
            break
        try:
            angle_deg = float(text)
        except ValueError:
            print("Invalid input. Please enter a number.")
            continue

        angle_rad = np.deg2rad(angle_deg)      # the model works in radians internally
        wrapped = wrap_angle(angle_rad)

        pred = model.predict(wrapped)
        show_result(angle_deg, wrapped, pred, true_values(wrapped), wrapped != angle_rad)


# ----------------------------------------------------------------------------
# Step 5 - test the application
# ----------------------------------------------------------------------------
def tan_errors(preds, truth):
    """|tan error| for each angle, skipping angles near 90/270 deg where tan blows up."""
    ok = np.abs(truth[:, 1]) >= 0.1
    p_cos = preds[ok, 1]
    pred_tan = preds[ok, 0] / np.where(np.abs(p_cos) < TAN_EPS, np.nan, p_cos)
    return np.abs(pred_tan - truth[ok, 0] / truth[ok, 1]), int((~ok).sum())


def print_summary(preds, truth):
    errors = np.abs(preds - truth)
    tan_err, skipped = tan_errors(preds, truth)
    accuracy = (1 - np.linalg.norm(preds - truth, axis=1).mean() / 2) * 100
    print(f"  Average error   sin {errors[:, 0].mean():.4f}   cos {errors[:, 1].mean():.4f}   "
          f"tan {np.nanmean(tan_err):.4f}  (tan skips {skipped} angles near 90/270)")
    print(f"  Accuracy        {accuracy:.2f}%")


def run_tests(model):
    print(f"\n  {model.path}  ({model.size_bytes} bytes)\n")
    print(f"  {'angle':>6}   {'sin':>8} {'cos':>8} {'tan':>8}      (model value / error)")
    for deg in [0, 30, 45, 90, 180, 270, 360]:
        rad = wrap_angle(np.deg2rad(deg))
        pred, true = model.predict(rad), true_values(rad)
        p_tan, t_tan = tan_from(*pred), tan_from(*true)
        tan_cell = fmt_val(p_tan, 8)
        print(f"  {deg:>5}\u00b0   {pred[0]:>8.4f} {pred[1]:>8.4f} {tan_cell}      "
              f"err {abs(pred[0] - true[0]):.3f} / {abs(pred[1] - true[1]):.3f} / "
              + ("n/a" if p_tan is None or t_tan is None else f"{abs(p_tan - t_tan):.3f}"))

    angles = np.linspace(0.0, TWO_PI, 1000)
    preds = np.array([model.predict(a) for a in angles])
    truth = np.column_stack([np.sin(angles), np.cos(angles)])
    print("\n  Sweep of 1000 angles, 0-360 deg")
    print_summary(preds, truth)
    print()


def run_dataset(model, path):
    """Score the model on a CSV made by make_testdata.py (category, degrees, x, sin_x, cos_x)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Test data not found: {path} (run make_testdata.py first)")
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")

    preds = np.array([model.predict(x) for x in data["x"]])
    truth = np.column_stack([data["sin_x"], data["cos_x"]])
    errors = np.abs(preds - truth)
    distance = np.linalg.norm(preds - truth, axis=1)

    print(f"\n  {path}: {len(data)} angles on {model.path}\n")
    print(f"  {'category':<10}{'rows':>5}  {'sin':>7} {'cos':>7}   {'accuracy':>8}")
    categories = list(dict.fromkeys(data["category"]))   # keep file order
    for cat in categories:
        m = data["category"] == cat
        print(f"  {cat:<10}{m.sum():>5}  {errors[m, 0].mean():>7.4f} {errors[m, 1].mean():>7.4f}   "
              f"{(1 - distance[m].mean() / 2) * 100:>7.2f}%")
    print("\n  Overall (average error, tan skips angles near 90/270)")
    print_summary(preds, truth)
    print()


def main():
    parser = argparse.ArgumentParser(description="Trig function ML application (sin and cos)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="path to a .tflite model")
    parser.add_argument("--test", action="store_true", help="run the edge-case/accuracy report")
    parser.add_argument("--data", help="score the model on a test CSV (see make_testdata.py)")
    args = parser.parse_args()

    model = TrigModel(args.model)
    print(f"Loaded model: {args.model}")

    if args.test:
        run_tests(model)
    if args.data:
        run_dataset(model, args.data)
    if not (args.test or args.data):
        run_interactive(model)


if __name__ == "__main__":
    main()
