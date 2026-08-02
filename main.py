import sys
from PySide6.QtWidgets import QApplication
from gui.main_window import MainWindow

def main():
    app = QApplication(sys.argv)
    
    # Global stylesheet for dark mode
    app.setStyleSheet("""
        QMainWindow, QWidget {
            background-color: #121212;
            color: #ffffff;
            font-family: "Segoe UI", sans-serif;
        }
        QGroupBox {
            border: 1px solid #333333;
            border-radius: 5px;
            margin-top: 10px;
            font-weight: bold;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            subcontrol-position: top left;
            padding: 0 3px;
        }
        QTabWidget::pane {
            border: 1px solid #333333;
        }
        QTabBar::tab {
            background: #1e1e1e;
            border: 1px solid #333333;
            padding: 8px 12px;
            min-width: 100px;
        }
        QTabBar::tab:selected {
            background: #333333;
            font-weight: bold;
        }
        QPushButton {
            background-color: #2d2d2d;
            border: 1px solid #444444;
            padding: 5px 15px;
            border-radius: 3px;
        }
        QPushButton:hover {
            background-color: #3d3d3d;
        }
        QPushButton:disabled {
            background-color: #1a1a1a;
            color: #666666;
            border: 1px solid #222222;
        }
        QComboBox, QSpinBox {
            background-color: #1e1e1e;
            border: 1px solid #333333;
            padding: 5px;
            border-radius: 3px;
        }
        QTableWidget {
            background-color: #1e1e1e;
            alternate-background-color: #252525;
            gridline-color: #333333;
        }
        QHeaderView::section {
            background-color: #2d2d2d;
            padding: 5px;
            border: 1px solid #333333;
            font-weight: bold;
        }
        QProgressBar {
            border: 1px solid #333333;
            border-radius: 3px;
            text-align: center;
        }
        QProgressBar::chunk {
            background-color: #2d5a27;
        }
    """)
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
