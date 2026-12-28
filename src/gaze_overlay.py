import tkinter as tk
import pyautogui

class GazeOverlay:
    def __init__(self, gaze_processor, radius=65, color="#FFD700", update_interval=20, hide_distance=150):
        self.gaze_processor = gaze_processor
        self.radius = radius
        self.color = color
        self.update_interval = update_interval 
        self.hide_distance = hide_distance
        self.fade_distance = hide_distance * 1.5

        self.root = tk.Toplevel()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-transparentcolor", "white")
        self.root.config(bg="white")
        self.size = self.radius * 2 + 10

        self.canvas = tk.Canvas(self.root, width=self.size, height=self.size, bg="white", highlightthickness=0)
        self.canvas.pack()

        self.running = True

    def _draw_eye(self, center_x, center_y, width, height):
        eye_color = "gray"
        fill_color = "white"

        half_w = width // 2
        half_h = height // 2

        points = [
            center_x - half_w, center_y,  
            center_x - half_w * 0.4, center_y - half_h, 
            center_x, center_y - half_h * 1.1,  
            center_x + half_w * 0.4, center_y - half_h,  
            center_x + half_w, center_y, 
            center_x + half_w * 0.4, center_y + half_h,  
            center_x, center_y + half_h * 1.1, 
            center_x - half_w * 0.4, center_y + half_h,  
        ]

        # self.canvas.create_polygon(
        #     points, outline=eye_color, width=8, fill=fill_color,
        #     smooth=True, tags="gaze_circle"
        # )

        iris_r = min(width, height) // 2.8
        self.canvas.create_oval(
            center_x - iris_r, center_y - iris_r,
            center_x + iris_r, center_y + iris_r,
            fill=eye_color, outline="", tags="gaze_circle"
        )

        pupil_r = iris_r // 2
        self.canvas.create_oval(
            center_x - pupil_r, center_y - pupil_r,
            center_x + pupil_r, center_y + pupil_r,
            fill="white", outline="", tags="gaze_circle"
        )

    def update_once(self):
        if not self.running:
            return
        self.canvas.delete("gaze_circle")
        x, y = self.gaze_processor.get_gaze_position()
        if x is not None and y is not None:
            x, y = int(x), int(y)

            mouse_x, mouse_y = pyautogui.position()
            distance = ((x - mouse_x) ** 2 + (y - mouse_y) ** 2) ** 0.5

            if distance < self.hide_distance:
                self.root.withdraw()
            else:
                self.root.deiconify()
                if distance < self.fade_distance:
                    alpha = 0.7 * max(1, (distance - self.hide_distance) / (self.fade_distance - self.hide_distance))
                else:
                    alpha = 0.7
                self.root.attributes("-alpha", alpha)
                self.root.geometry(f"{self.size}x{self.size}+{x - self.radius}+{y - self.radius}")
                self._draw_eye(
                    center_x=self.size // 2,
                    center_y=self.size // 2,
                    width=self.radius * 2,
                    height=self.radius
                )


    def close(self):
        self.running = False
        try:
            self.root.destroy()
        except tk.TclError:
            pass