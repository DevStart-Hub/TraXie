import logging
import os
import signal
import sys
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

for path in (PROJECT_ROOT,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# Keep Qt/PySide from picking up OpenCV's Qt plugin path on Windows.
os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", "")

signal.signal(signal.SIGINT, signal.SIG_DFL)

if sys.platform == 'win32':
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('TraXie.TraXie')
    except Exception:
        pass


if __name__ == "__main__":
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication
    import qdarktheme
    import cutie

    from TraXie.controllers.main_controller import MainController
    from TraXie.tracking.resource_manager import ResourceManager

    log = logging.getLogger()

    # cutie is installed as a namespace package (cutie.__file__ is None);
    # use __path__ to locate the package directory.
    config_dir = str(Path(list(cutie.__path__)[0]) / "config")
    with initialize_config_dir(version_base='1.3.2', config_dir=config_dir, job_name="traxie_gui"):
        cfg = compose(config_name="gui_config")

    torch.set_grad_enabled(False)
    if torch.cuda.is_available():
        device = 'cuda'
        torch.backends.cudnn.benchmark = True
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    log.info(f'Using device: {device}')

    with open_dict(cfg):
        cfg['device'] = device
        cfg['video'] = None
        cfg['workspace'] = None
        cfg.images = None
        cfg.weights = str(PACKAGE_DIR / "weights" / "cutie-base-mega.pth")
        cfg.ritm_weights = str(PACKAGE_DIR / "weights" / "coco_lvis_h18_itermask.pth")
        cfg.workspace_root = str(PACKAGE_DIR / "workspace")

    removed = ResourceManager.purge_workspace_root_scratch(cfg.workspace_root)
    if removed:
        print(f'Removed stale workspace scratch from previous sessions ({removed} file(s)).')

    app = QApplication(sys.argv)
    app.setApplicationName('TraXie')
    app.setApplicationDisplayName('TraXie')
    app.setWindowIcon(QIcon(str(PACKAGE_DIR / 'docs' / 'icon.png')))
    qdarktheme.setup_theme("auto")
    controller = MainController(cfg)
    sys.exit(app.exec())
