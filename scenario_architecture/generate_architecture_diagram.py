"""Task A2: render the LogiEdge system architecture diagram to
system_architecture.png. Format is not assessed -- clarity is -- so this
is a plain box-and-arrow diagram built with matplotlib rather than a
dedicated diagramming tool.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(__file__)

BOX_STYLE = dict(boxstyle="round,pad=0.08", linewidth=1.4)

TRUCK_COLOR = "#5B7FBD"
OPS_COLOR = "#6FAE7C"
LINK_COLOR = "#D98C4A"


def box(ax, x, y, w, h, text, color, fontsize=9, text_color="white"):
    patch = FancyBboxPatch((x, y), w, h, **BOX_STYLE, facecolor=color, edgecolor="#333333")
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
             fontsize=fontsize, color=text_color, wrap=True)
    return (x, y, w, h)


def arrow(ax, start, end, label=None, color="#444444", style="-|>"):
    a = FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=14,
                         color=color, linewidth=1.4, shrinkA=2, shrinkB=2)
    ax.add_patch(a)
    if label:
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        ax.text(mx, my + 0.15, label, ha="center", fontsize=7.5, color=color)


def main():
    fig, ax = plt.subplots(figsize=(13, 9.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 11)
    ax.axis("off")

    # --- Truck edge node group ---
    truck_outer = FancyBboxPatch((0.3, 0.9), 7.6, 9.3, boxstyle="round,pad=0.3",
                                  linewidth=1.6, edgecolor=TRUCK_COLOR, facecolor="none",
                                  linestyle="--")
    ax.add_patch(truck_outer)
    ax.text(0.6, 9.9, "TRUCK EDGE NODE  (Raspberry Pi 5 + AI HAT+, 7.5W, 12V DC-DC)",
            fontsize=11, fontweight="bold", color=TRUCK_COLOR)

    # Row 1: sensors (y=8.3-9.3)
    b_temp = box(ax, 0.7, 8.3, 2.1, 1.0, "Temperature\nsensor (1 Hz)", TRUCK_COLOR, 9)
    b_vib = box(ax, 3.1, 8.3, 2.1, 1.0, "Vibration\nsensor (0.5 Hz)", TRUCK_COLOR, 9)
    b_door = box(ax, 5.5, 8.3, 2.1, 1.0, "Door sensor\n(event)", TRUCK_COLOR, 9)

    # Row 2: broker (y=6.9-7.7)
    b_broker = box(ax, 2.6, 6.9, 3.2, 0.8, "Local MQTT Broker\n(Mosquitto, localhost)", "#3F5D8A", 9.5)

    # Row 3: preprocessing / inference (y=5.4-6.4)
    b_pre = box(ax, 0.7, 5.4, 3.1, 1.0, "Preprocessing\n(filter -> 30s/10s\nsliding window)", "#4C6FA5", 9)
    b_infer = box(ax, 4.2, 5.4, 3.1, 1.0, "TFLite Inference\n(on-device classifier,\nDocker container)", "#4C6FA5", 9)

    # Row 4: alert log / drift monitor (y=3.7-4.7)
    b_alertlog = box(ax, 0.7, 3.7, 3.1, 1.0, "Local Alert Log\n(alert_log.jsonl,\ndurable, offline-safe)", "#8A5B3F", 9)
    b_drift = box(ax, 4.2, 3.7, 3.1, 1.0, "PSI Drift Monitor\n(rolling 100-sample\nconfidence window)", "#8A5B3F", 9)

    # sensors -> broker
    arrow(ax, (1.75, 8.3), (3.5, 7.7), color=TRUCK_COLOR)
    arrow(ax, (4.15, 8.3), (4.2, 7.7), color=TRUCK_COLOR)
    arrow(ax, (6.55, 8.3), (5.0, 7.7), color=TRUCK_COLOR)

    # broker -> preprocessing; preprocessing -> inference
    arrow(ax, (3.6, 6.9), (2.2, 6.4), color="#333333")
    arrow(ax, (3.8, 5.9), (4.2, 5.9), label="6-value\nfeature vector")

    # inference -> alert log + drift monitor
    arrow(ax, (5.0, 5.4), (2.5, 4.7), color="#333333")
    arrow(ax, (5.8, 5.4), (5.8, 4.7), color="#333333")

    # inference -> broker (publish result, feeds back up)
    arrow(ax, (6.6, 6.4), (5.5, 6.9), label="inference topic (QoS 1)")

    # --- Cellular uplink (intermittent) ---
    b_cell = box(ax, 8.4, 6.1, 2.3, 1.5,
                 "Cellular Uplink\n(intermittent -- 35-90 min\ngaps at 7 known locations)",
                 LINK_COLOR, 8.5, text_color="#1a1a1a")
    arrow(ax, (7.9, 7.3), (8.4, 6.9), label="only alerts +\nsync'd logs cross here")

    # --- Ops centre backend ---
    ops_outer = FancyBboxPatch((11.1, 4.6), 1.6, 3.6, boxstyle="round,pad=0.3",
                                linewidth=1.6, edgecolor=OPS_COLOR, facecolor="none", linestyle="--")
    ax.add_patch(ops_outer)
    b_ops = box(ax, 11.2, 6.6, 1.4, 1.4, "Ops Centre\nBackend\n(alert dashboard,\nfleet OTA)", OPS_COLOR, 8)
    b_reg = box(ax, 11.2, 4.8, 1.4, 1.3, "Docker\nRegistry", OPS_COLOR, 8)
    arrow(ax, (10.7, 6.85), (11.2, 7.3))

    # --- Ansible OTA path (from registry, down and across to truck) ---
    arrow(ax, (11.2, 5.3), (3.75, 4.2), color="#8A5B3F", style="-|>")
    ax.text(6.5, 2.4, "Ansible OTA (logibridge_deploy.yml): push new model.tflite -> pull image -> restart container",
            fontsize=8, color="#8A5B3F", ha="center")

    ax.set_title("LogiEdge System Architecture -- Cold-Chain Truck Edge Node to Ops Centre",
                  fontsize=13, fontweight="bold", pad=16)

    fig.tight_layout()
    out_path = os.path.join(HERE, "system_architecture.png")
    fig.savefig(out_path, dpi=160)
    print(f"written -> {out_path}")


if __name__ == "__main__":
    main()
