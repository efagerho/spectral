#!/usr/bin/env python3
"""
Spectral Image Visualizer

A program to visualize hyperspectral image data from .npz files.
Allows scrolling through different spectral channels using arrow keys.
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk

# Add parent directory to path to import process module
sys.path.insert(0, str(Path(__file__).parent.parent))
from process import sort_and_deduplicate_wavelengths, pca_to_rgb
from detection import YOLODetector


class SpectralVisualizer:
    """Interactive visualizer for hyperspectral image data."""

    def __init__(self, npz_path: Path):
        """
        Initialize the visualizer with a .npz file.

        Args:
            npz_path: Path to the .npz file containing spectral data
        """
        self.npz_path = Path(npz_path)
        self.use_pca = False  # Start in channel mode
        self.use_random = False  # Random RGB mode off by default
        self.random_channels = None  # Store current random channel indices
        self.use_gaussian_filter = False  # Gaussian filter off by default
        self.gaussian_stddev = 1.0  # Default stddev
        self.use_object_detection = False  # Object detection off by default
        self.detection_confidence = 0.5  # Default confidence threshold
        self.yolo_detector = None  # YOLO detector instance (lazy load)

        # Load and process the spectral data
        print(f"Loading {self.npz_path}...")
        self.cube, self.wls = sort_and_deduplicate_wavelengths(self.npz_path)
        print(f"Loaded cube with shape {self.cube.shape}")
        print(f"Number of channels: {len(self.wls)}")

        # Current channel index (start with first channel)
        self.current_channel = 0

        # Track which channels are selected (all selected by default)
        self.selected_channels = [True] * len(self.wls)

        # Store original cube and wavelengths
        self.original_cube = self.cube.copy()
        self.original_wls = self.wls.copy()
        
        # Store filtered cube (with gaussian filter applied if enabled)
        self.filtered_cube_cache = None

        # Normalize the cube for display (0-255 range)
        self._normalize_cube()

        # Pre-compute PCA RGB image (will be recomputed when channels change)
        self.rgb_image = None
        self.rgb_image_np = None
        self._update_pca()

        # Setup GUI
        self.setup_gui()

    def _apply_gaussian_filter(self, cube):
        """Apply Gaussian lowpass filter to all channels of the cube."""
        from scipy.ndimage import gaussian_filter
        filtered_cube = np.zeros_like(cube, dtype=cube.dtype)
        for i in range(cube.shape[2]):
            filtered_cube[:, :, i] = gaussian_filter(cube[:, :, i], sigma=self.gaussian_stddev)
        return filtered_cube
    
    def _get_filtered_cube(self):
        """Get the cube filtered by selected channels and optionally Gaussian filter."""
        # Start with original cube
        cube_to_use = self.original_cube
        
        # Apply Gaussian filter if enabled
        if self.use_gaussian_filter:
            # Use cached version if stddev hasn't changed
            if self.filtered_cube_cache is None:
                print(f"Applying Gaussian filter with stddev={self.gaussian_stddev}...")
                cube_to_use = self._apply_gaussian_filter(self.original_cube)
                self.filtered_cube_cache = cube_to_use
            else:
                cube_to_use = self.filtered_cube_cache
        
        # Apply channel selection
        selected_indices = [
            i for i, selected in enumerate(self.selected_channels) if selected
        ]
        if len(selected_indices) == 0:
            # If no channels selected, return empty cube
            return cube_to_use[:, :, :0], np.array([])
        return (
            cube_to_use[:, :, selected_indices],
            self.original_wls[selected_indices],
        )

    def _normalize_cube(self):
        """Normalize the cube to 0-255 range for display."""
        # Get filtered cube
        filtered_cube, _ = self._get_filtered_cube()
        # Normalize each channel independently
        self.normalized_cube = np.zeros_like(filtered_cube, dtype=np.uint8)
        for i in range(filtered_cube.shape[2]):
            channel = filtered_cube[:, :, i].astype(np.float32)
            # Normalize to 0-1 range
            if channel.max() > channel.min():
                channel_norm = (channel - channel.min()) / (
                    channel.max() - channel.min()
                )
            else:
                channel_norm = np.zeros_like(channel)
            # Convert to 0-255
            self.normalized_cube[:, :, i] = (channel_norm * 255).astype(np.uint8)

    def _update_pca(self):
        """Update PCA RGB image based on selected channels."""
        filtered_cube, _ = self._get_filtered_cube()
        if filtered_cube.shape[2] < 3:
            # Need at least 3 channels for PCA
            self.rgb_image_np = None
            return

        import torch

        print(f"Updating PCA with {filtered_cube.shape[2]} channels...")
        self.rgb_image = pca_to_rgb(filtered_cube, n_components=3)
        # Convert to numpy for display
        self.rgb_image_np = self.rgb_image.cpu().numpy()
        print(f"RGB image shape: {self.rgb_image_np.shape}")

    def setup_gui(self):
        """Setup the GUI window and matplotlib figure."""
        # Create Tkinter root
        self.root = tk.Tk()
        self.root.title(f"Spectral Image Visualizer - {self.npz_path.name}")
        self.root.minsize(1200, 600)  # Set minimum window size

        # Create main container frame
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Store main_frame for instructions
        self.main_frame = main_frame

        # Create left panel for wavelengths
        left_panel = tk.Frame(
            main_frame, width=200, bg="lightgray", relief=tk.RAISED, borderwidth=2
        )
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        left_panel.pack_propagate(False)

        # Add label for wavelengths section
        wavelengths_label = tk.Label(
            left_panel, text="Wavelengths", font=("Arial", 12, "bold"), bg="lightgray"
        )
        wavelengths_label.pack(anchor=tk.W, pady=(10, 5), padx=10)

        # Create scrollable frame for wavelength checkboxes
        scroll_frame = tk.Frame(left_panel, bg="lightgray")
        scroll_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Create canvas and scrollbar
        canvas_wls = tk.Canvas(scroll_frame, bg="lightgray", highlightthickness=0)
        scrollbar_wls = tk.Scrollbar(
            scroll_frame, orient="vertical", command=canvas_wls.yview
        )
        scrollable_wls_frame = tk.Frame(canvas_wls, bg="lightgray")

        # Create window in canvas for the scrollable frame
        canvas_window_id = canvas_wls.create_window(
            (0, 0), window=scrollable_wls_frame, anchor="nw"
        )

        # Configure scrollbar
        canvas_wls.configure(yscrollcommand=scrollbar_wls.set)

        # Function to update scroll region and canvas window width
        def update_scroll_region(event=None):
            # Update canvas window width to match canvas width
            canvas_width = canvas_wls.winfo_width()
            if canvas_width > 1:
                canvas_wls.itemconfig(canvas_window_id, width=canvas_width)
            
            # Update scroll region based on scrollable frame's required height
            scrollable_wls_frame.update_idletasks()
            frame_height = scrollable_wls_frame.winfo_reqheight()
            
            # Set scrollregion to the full height of the frame
            if frame_height > 0:
                canvas_wls.configure(scrollregion=(0, 0, canvas_width, frame_height))

        # Bind configure events
        def on_frame_configure(event):
            update_scroll_region()

        scrollable_wls_frame.bind("<Configure>", on_frame_configure)

        def on_canvas_configure(event):
            if event.width > 1:
                canvas_wls.itemconfig(canvas_window_id, width=event.width)
            update_scroll_region()

        canvas_wls.bind("<Configure>", on_canvas_configure)
        
        # Bind to scroll frame and left panel for resize
        def on_scroll_frame_configure(event):
            update_scroll_region()
        
        scroll_frame.bind("<Configure>", on_scroll_frame_configure)
        left_panel.bind("<Configure>", lambda e: self.root.after_idle(update_scroll_region))

        # Unified mouse wheel handler
        def handle_mousewheel(event):
            # Check if we're over the scrollable area
            try:
                if hasattr(event, 'delta') and event.delta:
                    # Windows/Linux
                    canvas_wls.yview_scroll(int(-1 * (event.delta / 120)), "units")
                elif hasattr(event, 'num'):
                    # macOS
                    if event.num == 4:
                        canvas_wls.yview_scroll(-1, "units")
                    elif event.num == 5:
                        canvas_wls.yview_scroll(1, "units")
            except:
                pass
            return "break"

        # Bind mouse wheel to all relevant widgets
        for widget in [canvas_wls, scrollable_wls_frame, scroll_frame, left_panel]:
            widget.bind("<MouseWheel>", handle_mousewheel)
            widget.bind("<Button-4>", handle_mousewheel)
            widget.bind("<Button-5>", handle_mousewheel)

        # Create checkboxes for each wavelength
        self.wavelength_vars = []
        for i, wl in enumerate(self.wls):
            var = tk.BooleanVar(value=True)  # All checked by default
            self.wavelength_vars.append(var)
            checkbox = tk.Checkbutton(
                scrollable_wls_frame,
                text=f"{wl:.1f} nm",
                variable=var,
                command=lambda idx=i: self.on_wavelength_toggle(idx),
                font=("Arial", 9),
                bg="lightgray",
                anchor=tk.W,
            )
            checkbox.pack(anchor=tk.W, padx=10, pady=2)

        # Pack scrollable area - scrollbar first on the right, then canvas fills the rest
        scrollbar_wls.pack(side=tk.RIGHT, fill=tk.Y)
        canvas_wls.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Store references for later updates
        self.canvas_wls = canvas_wls
        self.scrollable_wls_frame = scrollable_wls_frame
        self.scrollbar_wls = scrollbar_wls
        self.update_scroll_region = update_scroll_region

        # Create right panel for controls BEFORE canvas
        self.right_panel = tk.Frame(
            main_frame, width=200, bg="lightblue", relief=tk.RAISED, borderwidth=3
        )
        self.right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=5, pady=5)
        self.right_panel.pack_propagate(False)

        # Add label for controls section with more visible styling
        controls_label = tk.Label(
            self.right_panel,
            text="Controls",
            font=("Arial", 14, "bold"),
            bg="lightblue",
            fg="darkblue",
        )
        controls_label.pack(anchor=tk.W, pady=(10, 5), padx=10)

        # Add PCA checkbox
        self.pca_var = tk.BooleanVar(value=False)
        self.pca_checkbox = tk.Checkbutton(
            self.right_panel,
            text="PCA (channels)",
            variable=self.pca_var,
            command=self.on_pca_toggle,
            font=("Arial", 12, "bold"),
            bg="lightblue",
            anchor=tk.W,
            activebackground="lightblue",
        )
        self.pca_checkbox.pack(anchor=tk.W, pady=(10, 5), padx=10)
        
        # Add Random RGB checkbox
        self.random_var = tk.BooleanVar(value=False)
        self.random_checkbox = tk.Checkbutton(
            self.right_panel,
            text="Random RGB",
            variable=self.random_var,
            command=self.on_random_toggle,
            font=("Arial", 12, "bold"),
            bg="lightblue",
            anchor=tk.W,
            activebackground="lightblue",
        )
        self.random_checkbox.pack(anchor=tk.W, pady=(0, 10), padx=10)
        
        # Add separator
        separator1 = tk.Frame(self.right_panel, height=2, bg='darkblue', relief=tk.SUNKEN)
        separator1.pack(fill=tk.X, padx=10, pady=10)
        
        # Add Gaussian filter checkbox
        self.gaussian_filter_var = tk.BooleanVar(value=False)
        self.gaussian_checkbox = tk.Checkbutton(
            self.right_panel,
            text="Lowpass filter (gaussian)",
            variable=self.gaussian_filter_var,
            command=self.on_gaussian_toggle,
            font=("Arial", 11, "bold"),
            bg="lightblue",
            anchor=tk.W,
            activebackground="lightblue",
        )
        self.gaussian_checkbox.pack(anchor=tk.W, pady=(10, 5), padx=10)
        
        # Add stddev label and entry
        stddev_frame = tk.Frame(self.right_panel, bg="lightblue")
        stddev_frame.pack(anchor=tk.W, padx=20, pady=(0, 10))
        
        stddev_label = tk.Label(
            stddev_frame,
            text="Stddev:",
            font=("Arial", 9),
            bg="lightblue"
        )
        stddev_label.pack(side=tk.LEFT, padx=(0, 5))
        
        # Validate function to ensure only numbers are entered
        def validate_stddev(value):
            if value == "":
                return True
            try:
                float(value)
                return True
            except ValueError:
                return False
        
        vcmd = (self.right_panel.register(validate_stddev), '%P')
        
        self.stddev_var = tk.StringVar(value="1.0")
        self.stddev_entry = tk.Entry(
            stddev_frame,
            textvariable=self.stddev_var,
            width=8,
            font=("Arial", 9),
            validate='key',
            validatecommand=vcmd
        )
        self.stddev_entry.pack(side=tk.LEFT)
        
        # Trace changes to stddev variable to auto-update
        self.stddev_update_scheduled = None
        
        def on_stddev_change(*args):
            # Cancel any pending update
            if self.stddev_update_scheduled is not None:
                self.root.after_cancel(self.stddev_update_scheduled)
            # Schedule update after 500ms of no changes (debounce)
            self.stddev_update_scheduled = self.root.after(500, self.on_stddev_change)
        
        self.stddev_var.trace_add('write', on_stddev_change)
        
        # Bind Enter key to immediately update filter
        self.stddev_entry.bind('<Return>', lambda e: self.on_stddev_change_immediate())
        
        # Add separator
        separator2 = tk.Frame(self.right_panel, height=2, bg='darkblue', relief=tk.SUNKEN)
        separator2.pack(fill=tk.X, padx=10, pady=10)
        
        # Add Object Detection checkbox
        self.object_detection_var = tk.BooleanVar(value=False)
        self.object_detection_checkbox = tk.Checkbutton(
            self.right_panel,
            text="Detect objects",
            variable=self.object_detection_var,
            command=self.on_object_detection_toggle,
            font=("Arial", 11, "bold"),
            bg="lightblue",
            anchor=tk.W,
            activebackground="lightblue",
        )
        self.object_detection_checkbox.pack(anchor=tk.W, pady=(10, 5), padx=10)
        
        # Add confidence label and entry
        confidence_frame = tk.Frame(self.right_panel, bg="lightblue")
        confidence_frame.pack(anchor=tk.W, padx=20, pady=(0, 10))
        
        confidence_label = tk.Label(
            confidence_frame,
            text="Confidence:",
            font=("Arial", 9),
            bg="lightblue"
        )
        confidence_label.pack(side=tk.LEFT, padx=(0, 5))
        
        # Validate function to ensure only numbers are entered
        def validate_confidence(value):
            if value == "":
                return True
            try:
                val = float(value)
                return 0 <= val <= 1
            except ValueError:
                return False
        
        vcmd_conf = (self.right_panel.register(validate_confidence), '%P')
        
        self.confidence_var = tk.StringVar(value="0.5")
        self.confidence_entry = tk.Entry(
            confidence_frame,
            textvariable=self.confidence_var,
            width=8,
            font=("Arial", 9),
            validate='key',
            validatecommand=vcmd_conf
        )
        self.confidence_entry.pack(side=tk.LEFT)
        
        # Trace changes to confidence variable to auto-update
        self.confidence_update_scheduled = None
        
        def on_confidence_change(*args):
            # Cancel any pending update
            if self.confidence_update_scheduled is not None:
                self.root.after_cancel(self.confidence_update_scheduled)
            # Schedule update after 500ms of no changes (debounce)
            self.confidence_update_scheduled = self.root.after(500, self.on_confidence_change)
        
        self.confidence_var.trace_add('write', on_confidence_change)
        
        # Bind Enter key to immediately update
        self.confidence_entry.bind('<Return>', lambda e: self.on_confidence_change_immediate())

        # Add some padding at the bottom of right panel
        spacer = tk.Frame(self.right_panel, bg="lightblue", height=20)
        spacer.pack(fill=tk.X, side=tk.BOTTOM)

        # Create matplotlib figure
        self.fig, self.ax = plt.subplots(figsize=(10, 8))
        self.ax.axis("off")

        # Embed matplotlib in Tkinter (center) - pack AFTER right panel
        self.canvas = FigureCanvasTkAgg(self.fig, master=main_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Bind keyboard events
        self.root.bind("<Left>", self.on_left_arrow)
        self.root.bind("<Right>", self.on_right_arrow)
        self.root.bind("<KeyPress-q>", self.on_quit)
        self.root.bind("<KeyPress-Q>", self.on_quit)
        self.root.focus_set()  # Set focus to receive keyboard events

        # Add instructions (must be before update_display)
        self.add_instructions()

        # Initial display
        self.update_display()
        
        # Update scroll region after window is shown
        self.root.update_idletasks()
        if hasattr(self, 'update_scroll_region'):
            # Call multiple times to ensure it's set correctly
            self.root.after(50, self.update_scroll_region)
            self.root.after(200, self.update_scroll_region)
            self.root.after(500, self.update_scroll_region)

    def add_instructions(self):
        """Add instructions label to the window."""
        # We'll update this in update_display
        self.instructions_label = tk.Label(self.main_frame, text="", font=("Arial", 10))
        self.instructions_label.pack(side=tk.BOTTOM, fill=tk.X, pady=5)

    def on_pca_toggle(self):
        """Handle PCA checkbox toggle."""
        self.use_pca = self.pca_var.get()
        # If enabling PCA, disable random mode
        if self.use_pca and self.use_random:
            self.use_random = False
            self.random_var.set(False)
        self.update_display()
    
    def on_random_toggle(self):
        """Handle Random RGB checkbox toggle."""
        self.use_random = self.random_var.get()
        # If enabling random mode, disable PCA
        if self.use_random and self.use_pca:
            self.use_pca = False
            self.pca_var.set(False)
        # Generate initial random channels if enabling
        if self.use_random:
            self._generate_random_channels()
        self.update_display()
    
    def _generate_random_channels(self):
        """Generate 3 random channel indices from selected channels."""
        filtered_indices = [
            i for i, selected in enumerate(self.selected_channels) if selected
        ]
        if len(filtered_indices) >= 3:
            self.random_channels = np.random.choice(filtered_indices, size=3, replace=False)
        elif len(filtered_indices) > 0:
            # If less than 3 channels, sample with replacement
            self.random_channels = np.random.choice(filtered_indices, size=3, replace=True)
        else:
            self.random_channels = None
    
    def on_stddev_change(self):
        """Handle stddev value change with debouncing."""
        # Only process if filter is enabled
        if not self.use_gaussian_filter:
            return
        
        # Get stddev from entry field
        try:
            stddev_value = float(self.stddev_var.get())
            if stddev_value <= 0:
                return  # Don't process invalid values
        except ValueError:
            return  # Don't process invalid values
        
        # Check if stddev changed - if so, invalidate cache and reprocess
        if stddev_value != self.gaussian_stddev:
            self.filtered_cube_cache = None
            self.gaussian_stddev = stddev_value
            
            # Update normalized cube and PCA
            self._normalize_cube()
            if self.use_pca:
                self._update_pca()
            
            # Update display
            self.update_display()
    
    def on_stddev_change_immediate(self):
        """Handle immediate stddev change (e.g., when Enter is pressed)."""
        # Cancel any pending debounced update
        if hasattr(self, 'stddev_update_scheduled') and self.stddev_update_scheduled is not None:
            self.root.after_cancel(self.stddev_update_scheduled)
            self.stddev_update_scheduled = None
        
        # Process immediately
        self.on_stddev_change()
    
    def on_gaussian_toggle(self):
        """Handle Gaussian filter checkbox toggle."""
        self.use_gaussian_filter = self.gaussian_filter_var.get()
        
        # Get stddev from entry field
        try:
            stddev_value = float(self.stddev_var.get())
            if stddev_value <= 0:
                stddev_value = 1.0
                self.stddev_var.set("1.0")
        except ValueError:
            stddev_value = 1.0
            self.stddev_var.set("1.0")
        
        # Check if stddev changed - if so, invalidate cache
        if stddev_value != self.gaussian_stddev:
            self.filtered_cube_cache = None
            self.gaussian_stddev = stddev_value
        
        # Clear cache if filter is disabled
        if not self.use_gaussian_filter:
            self.filtered_cube_cache = None
        
        # Update normalized cube and PCA
        self._normalize_cube()
        if self.use_pca:
            self._update_pca()
        
        # Update display
        self.update_display()
    
    def on_confidence_change(self):
        """Handle confidence value change with debouncing."""
        # Only process if object detection is enabled
        if not self.use_object_detection:
            return
        
        # Get confidence from entry field
        try:
            confidence_value = float(self.confidence_var.get())
            if not (0 <= confidence_value <= 1):
                return  # Don't process invalid values
        except ValueError:
            return  # Don't process invalid values
        
        # Check if confidence changed
        if confidence_value != self.detection_confidence:
            self.detection_confidence = confidence_value
            
            # Update display
            self.update_display()
    
    def on_confidence_change_immediate(self):
        """Handle immediate confidence change (e.g., when Enter is pressed)."""
        # Cancel any pending debounced update
        if hasattr(self, 'confidence_update_scheduled') and self.confidence_update_scheduled is not None:
            self.root.after_cancel(self.confidence_update_scheduled)
            self.confidence_update_scheduled = None
        
        # Process immediately
        self.on_confidence_change()
    
    def on_object_detection_toggle(self):
        """Handle object detection checkbox toggle."""
        self.use_object_detection = self.object_detection_var.get()
        
        # Lazy load YOLO detector on first use
        if self.use_object_detection and self.yolo_detector is None:
            print("Loading YOLO detector...")
            try:
                # Use YOLOv11n model (nano - smallest and fastest)
                self.yolo_detector = YOLODetector('yolo11n.pt')
                print("YOLO detector loaded successfully")
            except Exception as e:
                print(f"Error loading YOLO detector: {e}")
                self.use_object_detection = False
                self.object_detection_var.set(False)
                return
        
        # Get confidence from entry field
        try:
            confidence_value = float(self.confidence_var.get())
            if not (0 <= confidence_value <= 1):
                confidence_value = 0.5
                self.confidence_var.set("0.5")
        except ValueError:
            confidence_value = 0.5
            self.confidence_var.set("0.5")
        
        self.detection_confidence = confidence_value
        
        # Update display
        self.update_display()

    def on_wavelength_toggle(self, channel_idx):
        """Handle wavelength checkbox toggle."""
        self.selected_channels[channel_idx] = self.wavelength_vars[channel_idx].get()

        # Update filtered cube and normalized cube
        self._normalize_cube()

        # Update PCA if needed
        if self.use_pca:
            self._update_pca()

        # Adjust current channel index if needed
        filtered_indices = [
            i for i, selected in enumerate(self.selected_channels) if selected
        ]
        if len(filtered_indices) == 0:
            # No channels selected, can't display anything
            self.update_display()
            return

        # Make sure current_channel is valid
        if self.current_channel >= len(filtered_indices):
            self.current_channel = len(filtered_indices) - 1
        elif self.current_channel < 0:
            self.current_channel = 0

        # Update display
        self.update_display()

    def update_display(self):
        """Update the displayed image with the current channel or PCA RGB image."""
        # Clear the plot
        self.ax.clear()

        # Get filtered data
        filtered_indices = [
            i for i, selected in enumerate(self.selected_channels) if selected
        ]
        num_selected = len(filtered_indices)
        filtered_cube, filtered_wls = self._get_filtered_cube()
        
        # Variable to store the image for object detection
        display_image = None

        if self.use_pca:
            # Display RGB image from PCA
            if self.rgb_image_np is not None:
                display_image = self.rgb_image_np
                self.ax.imshow(display_image, vmin=0, vmax=1)
                self.ax.set_title(
                    f"PCA RGB Projection | {num_selected} channels → 3 channels",
                    fontsize=12,
                    fontweight="bold",
                )
            else:
                # Not enough channels for PCA
                self.ax.text(
                    0.5,
                    0.5,
                    f"Need at least 3 channels for PCA\nCurrently: {num_selected} selected",
                    ha="center",
                    va="center",
                    fontsize=14,
                )
                self.ax.set_title("PCA RGB Projection", fontsize=12, fontweight="bold")
            self.ax.axis("off")

            # Update instructions
            self.instructions_label.config(
                text=f"Press Q to quit | PCA RGB projection ({num_selected} channels)"
            )
        elif self.use_random:
            # Display random RGB image
            if self.random_channels is not None and len(self.random_channels) == 3:
                # Get the original filtered cube (before channel selection)
                # to extract the 3 random channels
                if self.use_gaussian_filter:
                    if self.filtered_cube_cache is None:
                        print(f"Applying Gaussian filter with stddev={self.gaussian_stddev}...")
                        cube_for_random = self._apply_gaussian_filter(self.original_cube)
                        self.filtered_cube_cache = cube_for_random
                    else:
                        cube_for_random = self.filtered_cube_cache
                else:
                    cube_for_random = self.original_cube
                
                random_rgb = np.zeros((cube_for_random.shape[0], cube_for_random.shape[1], 3), dtype=np.float32)
                
                for i, ch_idx in enumerate(self.random_channels):
                    channel = cube_for_random[:, :, ch_idx].astype(np.float32)
                    # Normalize to 0-1 range
                    if channel.max() > channel.min():
                        channel_norm = (channel - channel.min()) / (channel.max() - channel.min())
                    else:
                        channel_norm = np.zeros_like(channel)
                    random_rgb[:, :, i] = channel_norm
                
                display_image = random_rgb
                self.ax.imshow(display_image, vmin=0, vmax=1)
                
                # Get wavelengths for the random channels
                wl_r = self.original_wls[self.random_channels[0]]
                wl_g = self.original_wls[self.random_channels[1]]
                wl_b = self.original_wls[self.random_channels[2]]
                
                self.ax.set_title(
                    f"Random RGB | R: {wl_r:.1f} nm, G: {wl_g:.1f} nm, B: {wl_b:.1f} nm",
                    fontsize=12,
                    fontweight="bold",
                )
            else:
                # Not enough channels for random RGB
                self.ax.text(
                    0.5,
                    0.5,
                    f"Need at least 3 channels for Random RGB\nCurrently: {num_selected} selected",
                    ha="center",
                    va="center",
                    fontsize=14,
                )
                self.ax.set_title("Random RGB", fontsize=12, fontweight="bold")
            self.ax.axis("off")

            # Update instructions
            self.instructions_label.config(
                text=f"Press ← → to generate new random RGB | Press Q to quit | ({num_selected} channels available)"
            )
        else:
            # Get current channel from filtered cube
            if num_selected == 0:
                # No channels selected
                self.ax.text(
                    0.5,
                    0.5,
                    "No channels selected\nPlease select at least one wavelength",
                    ha="center",
                    va="center",
                    fontsize=14,
                )
                self.ax.set_title(
                    "No Channels Selected", fontsize=12, fontweight="bold"
                )
                self.ax.axis("off")
            else:
                # Make sure current_channel is valid
                if self.current_channel >= num_selected:
                    self.current_channel = num_selected - 1
                if self.current_channel < 0:
                    self.current_channel = 0

                channel_data = self.normalized_cube[:, :, self.current_channel]
                wavelength = filtered_wls[self.current_channel]

                # Display grayscale channel
                display_image = channel_data
                self.ax.imshow(display_image, cmap="gray", vmin=0, vmax=255)
                self.ax.set_title(
                    f"Channel {self.current_channel + 1}/{num_selected} | "
                    f"Wavelength: {wavelength:.1f} nm",
                    fontsize=12,
                    fontweight="bold",
                )
                self.ax.axis("off")

            # Update instructions
            self.instructions_label.config(
                text=(
                    f"Use ← → arrow keys to navigate channels | "
                    f"Press Q to quit | "
                    f"Channel {self.current_channel + 1}/{num_selected} ({len(self.wls)} total)"
                )
            )
        
        # Apply object detection if enabled
        if self.use_object_detection and self.yolo_detector is not None and display_image is not None:
            self._draw_detections(display_image)

        # Redraw
        self.canvas.draw()
    
    def _draw_detections(self, image):
        """Draw bounding boxes for detected objects on the current image."""
        import torch
        import cv2
        
        # Convert image to format suitable for YOLO
        if image.ndim == 2:
            # Grayscale image - convert to RGB
            image_rgb = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_GRAY2RGB)
        elif image.ndim == 3 and image.shape[2] == 3:
            # Already RGB, normalize to 0-255 if needed
            if image.max() <= 1.0:
                image_rgb = (image * 255).astype(np.uint8)
            else:
                image_rgb = image.astype(np.uint8)
        else:
            return  # Unsupported image format
        
        # Run YOLO detection
        try:
            # Convert to torch tensor
            image_tensor = torch.from_numpy(image_rgb)
            
            # Run detection
            results = self.yolo_detector.model(image_rgb, conf=self.detection_confidence, verbose=False)
            
            # Draw bounding boxes on the matplotlib axes
            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                for box in boxes:
                    # Get box coordinates
                    xyxy = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    
                    # Get class name
                    class_names = results[0].names
                    class_name = class_names[cls] if cls in class_names else f"Class {cls}"
                    
                    # Draw rectangle
                    rect = plt.Rectangle(
                        (xyxy[0], xyxy[1]),
                        xyxy[2] - xyxy[0],
                        xyxy[3] - xyxy[1],
                        linewidth=2,
                        edgecolor='red',
                        facecolor='none'
                    )
                    self.ax.add_patch(rect)
                    
                    # Draw label
                    label = f"{class_name} {conf:.2f}"
                    self.ax.text(
                        xyxy[0],
                        xyxy[1] - 5,
                        label,
                        color='red',
                        fontsize=10,
                        fontweight='bold',
                        bbox=dict(facecolor='white', alpha=0.7, edgecolor='red', boxstyle='round,pad=0.3')
                    )
        except Exception as e:
            print(f"Error during object detection: {e}")

    def on_left_arrow(self, event):
        """Handle left arrow key press - go to previous channel or generate new random RGB."""
        if self.use_random:
            # Generate new random channels
            self._generate_random_channels()
            self.update_display()
        elif not self.use_pca:
            filtered_indices = [
                i for i, selected in enumerate(self.selected_channels) if selected
            ]
            if len(filtered_indices) > 0 and self.current_channel > 0:
                self.current_channel -= 1
                self.update_display()

    def on_right_arrow(self, event):
        """Handle right arrow key press - go to next channel or generate new random RGB."""
        if self.use_random:
            # Generate new random channels
            self._generate_random_channels()
            self.update_display()
        elif not self.use_pca:
            filtered_indices = [
                i for i, selected in enumerate(self.selected_channels) if selected
            ]
            if (
                len(filtered_indices) > 0
                and self.current_channel < len(filtered_indices) - 1
            ):
                self.current_channel += 1
                self.update_display()

    def on_quit(self, event):
        """Handle quit key press."""
        self.root.quit()
        self.root.destroy()

    def run(self):
        """Start the visualization."""
        print("\n" + "="*70)
        print("HYPERSPECTRAL IMAGE VISUALIZER")
        print("="*70)
        print("\nKeyboard Controls:")
        print("  ← Left arrow:  Previous channel (in channel mode) or new random RGB")
        print("  → Right arrow: Next channel (in channel mode) or new random RGB")
        print("  Q:             Quit application")
        print("\nGUI Controls:")
        print("  Left Panel:")
        print("    • Wavelength checkboxes - Select/deselect channels for visualization")
        print("    • Scroll through wavelength list using mouse wheel")
        print("\n  Right Panel:")
        print("    • PCA (channels) - Toggle between single channel and RGB PCA view")
        print("    • Random RGB - Generate random 3-channel RGB from selected channels")
        print("      - Press ← → arrow keys to generate new random combinations")
        print("    • Lowpass filter (gaussian) - Apply noise reduction")
        print("      - Stddev field: Adjust Gaussian blur strength (try 1.0-3.0)")
        print("    • Detect objects - Enable YOLO11 object detection")
        print("      - Confidence field: Set detection threshold (0.0-1.0)")
        print("\n" + "="*70)
        print("Starting visualization...")
        print("="*70 + "\n")
        self.root.mainloop()


def main():
    """Main entry point for the visualizer."""
    parser = argparse.ArgumentParser(
        description="Visualize hyperspectral image data from .npz files"
    )
    parser.add_argument(
        "npz_file", type=str, help="Path to the .npz file containing spectral data"
    )

    args = parser.parse_args()

    npz_path = Path(args.npz_file)
    if not npz_path.exists():
        print(f"Error: File not found: {npz_path}", file=sys.stderr)
        sys.exit(1)

    if not npz_path.suffix == ".npz":
        print(f"Error: File must be a .npz file: {npz_path}", file=sys.stderr)
        sys.exit(1)

    try:
        visualizer = SpectralVisualizer(npz_path)
        visualizer.run()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
