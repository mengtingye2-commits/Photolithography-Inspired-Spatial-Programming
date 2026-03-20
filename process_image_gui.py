"""
Image to HPC Processor - GUI Application

Processes images to generate:
1. A transparency black image based on wavelength-to-non_translucency mapping
2. A simulated hue-only image
"""

import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

from process_image import process_image


class ImageProcessorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Image to HPC Processor")
        self.root.geometry("600x500")
        self.root.resizable(True, True)

        self.input_path = tk.StringVar()
        self.output_dir = tk.StringVar(value=os.path.expanduser("~/Desktop"))
        self.height = tk.StringVar(value="100")
        self.width = tk.StringVar(value="100")
        self.pixel_size = tk.StringVar(value="0.5")

        self.create_widgets()

    def create_widgets(self):
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(main_frame, text="Image to HPC Processor", font=('Helvetica', 18, 'bold')).pack(pady=(0, 20))

        # Input file selection
        input_frame = ttk.LabelFrame(main_frame, text="Input Image", padding="10")
        input_frame.pack(fill=tk.X, pady=(0, 10))
        ttk.Entry(input_frame, textvariable=self.input_path, width=50).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        ttk.Button(input_frame, text="Browse...", command=self.browse_input).pack(side=tk.RIGHT)

        # Output directory selection
        output_frame = ttk.LabelFrame(main_frame, text="Output Directory", padding="10")
        output_frame.pack(fill=tk.X, pady=(0, 10))
        ttk.Entry(output_frame, textvariable=self.output_dir, width=50).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        ttk.Button(output_frame, text="Browse...", command=self.browse_output).pack(side=tk.RIGHT)

        # Parameters
        params_frame = ttk.LabelFrame(main_frame, text="Parameters", padding="10")
        params_frame.pack(fill=tk.X, pady=(0, 10))

        res_frame = ttk.Frame(params_frame)
        res_frame.pack(fill=tk.X, pady=(0, 5))
        ttk.Label(res_frame, text="Resolution:").pack(side=tk.LEFT)
        ttk.Label(res_frame, text="Height:").pack(side=tk.LEFT, padx=(20, 5))
        ttk.Entry(res_frame, textvariable=self.height, width=8).pack(side=tk.LEFT)
        ttk.Label(res_frame, text="Width:").pack(side=tk.LEFT, padx=(20, 5))
        ttk.Entry(res_frame, textvariable=self.width, width=8).pack(side=tk.LEFT)

        pixel_frame = ttk.Frame(params_frame)
        pixel_frame.pack(fill=tk.X, pady=(5, 0))
        ttk.Label(pixel_frame, text="Pixel Size (mm):").pack(side=tk.LEFT)
        ttk.Entry(pixel_frame, textvariable=self.pixel_size, width=8).pack(side=tk.LEFT, padx=(10, 0))

        # Progress and status
        self.progress_var = tk.DoubleVar()
        ttk.Progressbar(main_frame, variable=self.progress_var, maximum=100).pack(fill=tk.X, pady=(10, 10))

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(main_frame, textvariable=self.status_var).pack(pady=(0, 10))

        self.process_btn = ttk.Button(main_frame, text="Process Image", command=self.start_processing)
        self.process_btn.pack(pady=(10, 0))

        # Preview
        preview_frame = ttk.LabelFrame(main_frame, text="Preview", padding="10")
        preview_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        self.preview_label = ttk.Label(preview_frame, text="No image loaded")
        self.preview_label.pack(expand=True)

    def browse_input(self):
        filetypes = [("Image files", "*.png *.jpg *.jpeg *.gif *.bmp *.tiff"), ("All files", "*.*")]
        filename = filedialog.askopenfilename(title="Select Input Image", filetypes=filetypes)
        if filename:
            self.input_path.set(filename)
            self.load_preview(filename)

    def browse_output(self):
        directory = filedialog.askdirectory(title="Select Output Directory")
        if directory:
            self.output_dir.set(directory)

    def load_preview(self, filepath):
        try:
            img = Image.open(filepath)
            img.thumbnail((200, 150))
            photo = ImageTk.PhotoImage(img)
            self.preview_label.configure(image=photo, text="")
            self.preview_label.image = photo  # keep reference to prevent GC
        except Exception as e:
            self.preview_label.configure(image="", text=f"Cannot preview: {e}")

    def update_progress(self, value):
        self.progress_var.set(value)
        self.root.update_idletasks()

    def start_processing(self):
        if not self.input_path.get():
            messagebox.showerror("Error", "Please select an input image")
            return
        if not os.path.exists(self.input_path.get()):
            messagebox.showerror("Error", "Input file does not exist")
            return

        try:
            height = int(self.height.get())
            width = int(self.width.get())
            pixel_size = float(self.pixel_size.get())
            if height <= 0 or width <= 0 or pixel_size <= 0:
                raise ValueError("Values must be positive")
        except ValueError as e:
            messagebox.showerror("Error", f"Invalid parameter values: {e}")
            return

        self.process_btn.configure(state='disabled')
        self.status_var.set("Processing...")
        self.progress_var.set(0)

        def process_thread():
            try:
                transparency_path, hue_path = process_image(
                    self.input_path.get(),
                    height, width, pixel_size,
                    self.output_dir.get(),
                    progress_callback=lambda p: self.root.after(0, lambda: self.update_progress(p))
                )
                self.root.after(0, lambda: self.processing_complete(transparency_path, hue_path))
            except Exception as e:
                self.root.after(0, lambda: self.processing_error(str(e)))

        threading.Thread(target=process_thread).start()

    def processing_complete(self, transparency_path, hue_path):
        self.process_btn.configure(state='normal')
        self.status_var.set("Complete!")
        self.progress_var.set(100)
        messagebox.showinfo("Success", f"Processing complete!\n\nOutput files:\n{transparency_path}\n{hue_path}")

    def processing_error(self, error_msg):
        self.process_btn.configure(state='normal')
        self.status_var.set("Error")
        self.progress_var.set(0)
        messagebox.showerror("Error", f"Processing failed:\n{error_msg}")


def main():
    root = tk.Tk()
    ImageProcessorApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
