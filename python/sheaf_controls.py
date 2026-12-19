"""Send scalar controls to Studio via loopback. Optional OSC and MIDI adapters."""
import argparse
import json
import math
import socket


class Controls:
    def __init__(self, port=9120):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.address = ("127.0.0.1", port)

    def send(self, **values):
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("control values must be finite")
        data = json.dumps(values).encode()
        if len(data) > 4096:
            raise ValueError("control packet exceeds 4096 bytes")
        self.socket.sendto(data, self.address)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=9120)
    parser.add_argument("--name", default="knob")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--value", type=float)
    source.add_argument("--osc", type=int, metavar="PORT")
    source.add_argument("--midi", type=int, metavar="CC")
    source.add_argument("--pad", action="store_true", help="mouse X and spacebar gate")
    source.add_argument("--gamepad", type=int, metavar="AXIS")
    source.add_argument("--camera", type=int, metavar="DEVICE", help="local frame difference")
    args = parser.parse_args()
    controls = Controls(args.port)

    def send(value):
        controls.send(**{args.name: value})

    if args.pad:
        import tkinter as tk
        window = tk.Tk()
        window.title("Sheaf • move horizontally / hold Space")
        window.geometry("480x140")
        window.bind("<Motion>", lambda e: send(e.x / max(window.winfo_width(), 1)))
        window.bind("<KeyPress-space>", lambda e: controls.send(bass=1.0))
        window.bind("<KeyRelease-space>", lambda e: controls.send(bass=0.0))
        window.bind("<FocusOut>", lambda e: controls.send(bass=0.0))
        window.mainloop()
    elif args.gamepad is not None:
        import pygame
        pygame.display.init()
        pygame.joystick.init()
        stick = pygame.joystick.Joystick(0)
        try:
            while True:
                pygame.event.get()
                send((1 + stick.get_axis(args.gamepad)) / 2)
                pygame.time.wait(8)
        finally:
            pygame.quit()
    elif args.camera is not None:
        import cv2
        camera = cv2.VideoCapture(args.camera)
        previous = None
        try:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("cannot read camera")
                gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
                if previous is not None:
                    send(float(cv2.absdiff(previous, gray).mean()) / 255)
                previous = gray
        finally:
            camera.release()
    elif args.osc is not None:
        from pythonosc.dispatcher import Dispatcher
        from pythonosc.osc_server import BlockingOSCUDPServer

        def receive(address, *values):
            if values and isinstance(values[0], (float, int)) and math.isfinite(values[0]):
                send(values[0])

        dispatcher = Dispatcher()
        dispatcher.map("/" + args.name, receive)
        with BlockingOSCUDPServer(("127.0.0.1", args.osc), dispatcher) as server:
            server.serve_forever()
    elif args.midi is not None:
        import mido
        with mido.open_input() as port:
            for message in port:
                if message.type == "control_change" and message.control == args.midi:
                    send(message.value / 127)
    else:
        send(args.value)


if __name__ == "__main__":
    main()
