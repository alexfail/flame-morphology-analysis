# main.py
# Entry point

import tkinter as tk
from src.gui import FlameAnalysisGUI

if __name__ == "__main__":
    root = tk.Tk()
    app = FlameAnalysisGUI(root)
    root.mainloop()