import copy
from functools import partial
import math
from pathlib import Path
import pickle
from threading import Thread

import numpy as np

from PySide6 import QtCore, QtGui
from PySide6.QtGui import QKeyEvent, QAction
from PySide6.QtWidgets import (QApplication, QLabel, QSizePolicy, QMainWindow,
                               QScrollArea, QMessageBox, QFileDialog,
                               QColorDialog, QInputDialog, QWidget, QDialog,
                               QVBoxLayout, QHBoxLayout, QPlainTextEdit,
                               QDialogButtonBox, QPushButton, QSpinBox,
                               QDoubleSpinBox, QFormLayout, QGestureEvent,
                               QStackedWidget)

import openmc
import openmc.lib

try:
    import vtk
    _HAVE_VTK = True
except ImportError:
    _HAVE_VTK = False

from .plotmodel import (PlotModel, DomainTableModel, hash_model,
                        CELL_SEARCH_DEFAULTS, apply_cell_search_defaults,
                        _OVERLAP, OPENMC_LIB_LOCK, bump_lib_generation)
from .plotgui import PlotImage, ColorDialog
from .docks import TabbedDock
from .overlays import ShortcutsOverlay
from .tools import ExportDataDialog, SourceSitesDialog
from .panels3d import View3DPanel, ParticlePanel
from .particles import (assign_colors, focus_width, load_particle_file,
                        scan_directory)
from .render3d import View3DState
from .view3d import Viewport3D, capability_message


def _openmcReload(threads=None, model_path='.'):
    # The lock keeps the 2D plot and 3D render threads out of openmc.lib
    # while it is re-initialized
    with OPENMC_LIB_LOCK:
        # reset OpenMC memory, instances
        openmc.lib.reset()
        openmc.lib.finalize()
        # Ray-traced plots refer to the finalized geometry
        bump_lib_generation()
        # initialize geometry (for volume calculation)
        openmc.lib.settings.output_summary = False
        args = ["-c"]
        if threads is not None:
            args += ["-s", str(threads)]
        args.append(str(model_path))
        openmc.lib.init(args)
        openmc.lib.settings.verbosity = 1


class CellInputDialog(QDialog):
    """Custom dialog for cell ID input with navigation option."""

    def __init__(self, parent, title, model_cells, search_settings=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.model_cells = model_cells
        self.cell_id = None
        self.should_navigate = False
        self.search_settings = dict(CELL_SEARCH_DEFAULTS)
        if search_settings is not None:
            self.search_settings.update(search_settings)

        # Create layout
        layout = QVBoxLayout()

        form_layout = QFormLayout()

        # Add spin box for cell ID
        self.spinBox = QSpinBox()
        self.spinBox.setMinimum(1)
        self.spinBox.setMaximum(2147483647)  # Max int
        self.spinBox.setValue(1)
        form_layout.addRow("Cell ID:", self.spinBox)

        settings_label = QLabel("Navigate-to-cell search parameters:")
        layout.addWidget(settings_label)

        self.sliceCountBox = QSpinBox()
        self.sliceCountBox.setRange(1, 500)
        self.sliceCountBox.setValue(self.search_settings['cellSearchNumSlices'])
        self.sliceCountBox.setToolTip(
            'Number of slices to probe when the cell is outside the current '
            'slice.')
        form_layout.addRow("Slice search count:", self.sliceCountBox)

        self.sliceResolutionBox = QSpinBox()
        self.sliceResolutionBox.setRange(10, 1000)
        self.sliceResolutionBox.setValue(
            self.search_settings['cellSearchSliceResolution'])
        self.sliceResolutionBox.setToolTip(
            'Resolution of each slice probe. Increase for very small cells.')
        form_layout.addRow("Slice search resolution:", self.sliceResolutionBox)

        self.sampleCountBox = QSpinBox()
        self.sampleCountBox.setRange(100, 1000000)
        self.sampleCountBox.setSingleStep(100)
        self.sampleCountBox.setValue(
            self.search_settings['cellSearchNumSamples'])
        self.sampleCountBox.setToolTip(
            'Number of random samples used as the final fallback search.')
        form_layout.addRow("Random samples:", self.sampleCountBox)

        self.centerBiasBox = QDoubleSpinBox()
        self.centerBiasBox.setRange(0.0, 1.0)
        self.centerBiasBox.setDecimals(2)
        self.centerBiasBox.setSingleStep(0.05)
        self.centerBiasBox.setValue(
            self.search_settings['cellSearchCenterBias'])
        self.centerBiasBox.setToolTip(
            'Fraction of random samples focused near the geometry center.')
        form_layout.addRow("Center-biased sample share:", self.centerBiasBox)

        self.centerSpanBox = QDoubleSpinBox()
        self.centerSpanBox.setRange(0.01, 1.0)
        self.centerSpanBox.setDecimals(2)
        self.centerSpanBox.setSingleStep(0.05)
        self.centerSpanBox.setValue(
            self.search_settings['cellSearchCenterSpan'])
        self.centerSpanBox.setToolTip(
            'Relative width of the center-focused sampling region.')
        form_layout.addRow("Center-biased search width:", self.centerSpanBox)

        self.fallbackRangeBox = QDoubleSpinBox()
        self.fallbackRangeBox.setRange(0.5, 1000.0)
        self.fallbackRangeBox.setDecimals(1)
        self.fallbackRangeBox.setSingleStep(0.5)
        self.fallbackRangeBox.setValue(
            self.search_settings['cellSearchFallbackRange'])
        self.fallbackRangeBox.setToolTip(
            'Multiplier for the fallback search range when the global '
            'bounding box is infinite.')
        form_layout.addRow("Fallback range multiplier:", self.fallbackRangeBox)

        layout.addLayout(form_layout)

        # Add buttons
        button_layout = QHBoxLayout()

        self.navigateBtn = QPushButton("Navigate to Cell")
        self.navigateBtn.clicked.connect(self.onNavigate)
        button_layout.addWidget(self.navigateBtn)

        self.okBtn = QPushButton("OK")
        self.okBtn.setDefault(True)
        self.okBtn.clicked.connect(self.onOk)
        button_layout.addWidget(self.okBtn)

        self.cancelBtn = QPushButton("Cancel")
        self.cancelBtn.clicked.connect(self.reject)
        button_layout.addWidget(self.cancelBtn)

        layout.addLayout(button_layout)
        self.setLayout(layout)

    def _updateSearchSettings(self):
        self.search_settings = {
            'cellSearchNumSlices': self.sliceCountBox.value(),
            'cellSearchSliceResolution': self.sliceResolutionBox.value(),
            'cellSearchNumSamples': self.sampleCountBox.value(),
            'cellSearchCenterBias': self.centerBiasBox.value(),
            'cellSearchCenterSpan': self.centerSpanBox.value(),
            'cellSearchFallbackRange': self.fallbackRangeBox.value(),
        }

    def onNavigate(self):
        """Handle Navigate to Cell button click."""
        cell_id = self.spinBox.value()
        if cell_id not in self.model_cells:
            QMessageBox.warning(
                self, self.windowTitle(),
                f"Cell ID {cell_id} was not found in the current model.")
            return
        self._updateSearchSettings()
        self.cell_id = cell_id
        self.should_navigate = True
        self.accept()

    def onOk(self):
        """Handle OK button click."""
        cell_id = self.spinBox.value()
        if cell_id not in self.model_cells:
            QMessageBox.warning(
                self, self.windowTitle(),
                f"Cell ID {cell_id} was not found in the current model.")
            return
        self._updateSearchSettings()
        self.cell_id = cell_id
        self.should_navigate = False
        self.accept()


class MainWindow(QMainWindow):
    def __init__(self,
                 font=QtGui.QFontMetrics(QtGui.QFont()),
                 screen_size=QtCore.QSize(),
                 model_path='.',
                 threads=None,
                 resolution=None,
                 no_gpu=False):
        super().__init__()

        self.screen = screen_size
        self.font_metric = font
        self.setWindowTitle('OpenMC Plot Explorer')
        self.model_path = Path(model_path)
        self.threads = threads
        self.default_res = resolution
        # Whether the 3D view must not use the GPU
        self.no_gpu = bool(no_gpu)
        self.model = None
        self.plot_manager = None
        self.materialPropsDialog = None
        self.materialPropsText = None
        self.overlap_cycle_locations = []
        self.overlap_cycle_signature = None
        self.overlap_cycle_index = -1

    def loadGui(self, use_settings_pkl=True):

        self.pixmap = None
        self.zoom = 100
        self.in3D = False
        # The 2D plot needs a redraw that was deferred while in the 3D view
        self._pixmapDirty = False

        self.loadModel(use_settings_pkl=use_settings_pkl)

        # Create viewing area
        self.frame = QScrollArea(self)
        cw = QWidget()
        self.frame.setCornerWidget(cw)
        self.frame.setAlignment(QtCore.Qt.AlignCenter)
        self.frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # The 2D plot and the ray-traced 3D view share the central area
        self.viewport3d = Viewport3D(self.model, self,
                                     gpu_allowed=not self.no_gpu)
        self.viewStack = QStackedWidget(self)
        self.viewStack.addWidget(self.frame)
        self.viewStack.addWidget(self.viewport3d)
        self.viewStack.setCurrentWidget(self.frame)
        self.setCentralWidget(self.viewStack)

        # connect pinch gesture (OSX)
        self.grabGesture(QtCore.Qt.PinchGesture)

        # Create plot image
        self.plotIm = PlotImage(self.model, self.frame, self)
        self.plotIm.frozen = True
        self.frame.setWidget(self.plotIm)

        # Tabbed Dock (contains Geometry, Tallies, and Meshes)
        self.dock = TabbedDock(self.model, self.font_metric, self)
        self.dock.setObjectName("Options Dock")
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, self.dock)

        # Create shortcuts for accessing panels
        self.geometryPanel = self.dock.geometryPanel
        self.tallyPanel = self.dock.tallyPanel
        self.meshAnnotationPanel = self.dock.meshAnnotationPanel

        # 3D view settings and particle tracks
        self.view3DPanel = View3DPanel(self.model, self.font_metric, self,
                                       self.viewport3d, self.dock)
        self.particlePanel = ParticlePanel(self.model, self.font_metric, self,
                                           self.dock)
        self.dock.addPanel(self.view3DPanel, "3D View")
        self.dock.addPanel(self.particlePanel, "Particles")
        self.viewport3d.stateChanged.connect(self.particlePanel.updateOptions)

        # Color Dialog
        self.colorDialog = ColorDialog(self.model, self.font_metric, self)
        self.colorDialog.hide()

        # Tools
        self.exportDataDialog = ExportDataDialog(self.model, self.font_metric, self)
        self.sourceSitesDialog = SourceSitesDialog(self.model, self.font_metric, self)

        # Keyboard overlay
        self.shortcutOverlay = ShortcutsOverlay(self)
        self.shortcutOverlay.hide()

        # Restore Window Settings
        self.restoreWindowSettings()

        # Create menubar
        self.createMenuBar()
        self.updateEditMenu()
        self._sync3DControls()

        # Status Bar
        self.coord_label = QLabel()
        self.statusBar().addPermanentWidget(self.coord_label)
        self.coord_label.hide()

        self.plot_manager = self.model.plot_manager
        self.plot_manager.plot_started.connect(self._on_plot_started)
        self.plot_manager.plot_queued.connect(self._on_plot_queued)
        self.plot_manager.plot_finished.connect(self._on_plot_finished)
        self.plot_manager.plot_error.connect(self._on_plot_error)
        self.plot_manager.plot_idle.connect(self._on_plot_idle)

        # Load Plot
        self.geometryPanel.update()
        self.tallyPanel.update()
        self.colorDialog.updateDialogValues()

        # Bounds of the 3D scene and ranges of the cut planes
        if self.viewport3d.available:
            self.viewport3d.modelReloaded()

        QtCore.QTimer.singleShot(0, self.requestPlotUpdate)

        self.plotIm.frozen = False

        self._announceLostParticles()

    def event(self, event):
        # use pinch event to update zoom
        if isinstance(event, QGestureEvent):
            pinch = event.gesture(QtCore.Qt.PinchGesture)
            self.editZoom(self.zoom * pinch.scaleFactor())
        if isinstance(event, QKeyEvent) and hasattr(self, "shortcutOverlay"):
            self.shortcutOverlay.event(event)
        return super().event(event)

    def show(self):
        super().show()
        self.plotIm._resize()

    def toggleShortcuts(self):
        if self.shortcutOverlay.isVisible():
            self.shortcutOverlay.close()
        else:
            self.shortcutOverlay.move(0, 0)
            self.shortcutOverlay.resize(self.width(), self.height())
            self.shortcutOverlay.show()

    # Create and update menus:
    def createMenuBar(self):
        self.mainMenu = self.menuBar()

        # File Menu
        self.reloadModelAction = QAction("&Reload model...", self)
        self.reloadModelAction.setShortcut("Ctrl+Shift+R")
        self.reloadModelAction.setToolTip("Reload current model")
        self.reloadModelAction.setStatusTip("Reload current model")
        reload_connector = partial(self.loadModel, reload=True)
        self.reloadModelAction.triggered.connect(reload_connector)

        self.saveImageAction = QAction("&Save Image As...", self)
        self.saveImageAction.setShortcut("Ctrl+Shift+S")
        self.saveImageAction.setToolTip('Save plot image')
        self.saveImageAction.setStatusTip('Save plot image')
        save_image_connector = partial(self.saveImage, filename=None)
        self.saveImageAction.triggered.connect(save_image_connector)

        self.copyImageAction = QAction("&Copy Image", self)
        self.copyImageAction.setShortcut("Ctrl+Shift+C")
        self.copyImageAction.setToolTip('Copy plot image to clipboard')
        self.copyImageAction.setStatusTip('Copy plot image to clipboard')
        self.copyImageAction.triggered.connect(self.copyImageToClipboard)

        self.saveViewAction = QAction("Save &View...", self)
        self.saveViewAction.setShortcut(QtGui.QKeySequence.Save)
        self.saveViewAction.setStatusTip('Save current view settings')
        self.saveViewAction.triggered.connect(self.saveView)

        self.openAction = QAction("&Open View...", self)
        self.openAction.setShortcut(QtGui.QKeySequence.Open)
        self.openAction.setToolTip('Open saved view settings')
        self.openAction.setStatusTip('Open saved view settings')
        self.openAction.triggered.connect(self.openView)

        self.quitAction = QAction("&Quit", self)
        self.quitAction.setShortcut(QtGui.QKeySequence.Quit)
        self.quitAction.setToolTip('Quit OpenMC Plot Explorer')
        self.quitAction.setStatusTip('Quit OpenMC Plot Explorer')
        self.quitAction.triggered.connect(self.close)

        self.exportDataAction = QAction('E&xport...', self)
        self.exportDataAction.setToolTip('Export model and tally data VTK')
        self.setStatusTip('Export current model and tally data to VTK')
        self.exportDataAction.triggered.connect(self.exportTallyData)
        if not _HAVE_VTK:
            self.exportDataAction.setEnabled(False)
            self.exportDataAction.setToolTip("Disabled: VTK Python module is not installed")

        self.fileMenu = self.mainMenu.addMenu('&File')
        self.fileMenu.addAction(self.reloadModelAction)
        self.fileMenu.addAction(self.copyImageAction)
        self.fileMenu.addAction(self.saveImageAction)
        self.fileMenu.addAction(self.exportDataAction)
        self.fileMenu.addSeparator()
        self.fileMenu.addAction(self.saveViewAction)
        self.fileMenu.addAction(self.openAction)
        self.fileMenu.addSeparator()
        self.fileMenu.addAction(self.quitAction)

        # Data Menu
        self.openStatePointAction = QAction("&Open statepoint...", self)
        self.openStatePointAction.setToolTip('Open statepoint file')
        self.openStatePointAction.triggered.connect(self.openStatePoint)

        self.sourceSitesAction = QAction('&Sample source sites...', self)
        self.sourceSitesAction.setToolTip('Add source sites to plot')
        self.setStatusTip('Sample and add source sites to the plot')
        self.sourceSitesAction.triggered.connect(self.plotSourceSites)

        self.importPropertiesAction = QAction("&Import properties...", self)
        self.importPropertiesAction.setToolTip("Import properties")
        self.importPropertiesAction.triggered.connect(self.importProperties)

        self.openParticlesAction = QAction("Open &Particle Files...", self)
        self.openParticlesAction.setShortcut("Ctrl+Shift+L")
        self.openParticlesAction.setToolTip(
            "Load lost particle restart files or track files")
        self.openParticlesAction.setStatusTip(
            "Show the tracks of lost particles (particle_*.h5) or of track "
            "files in the 2D and 3D views")
        self.openParticlesAction.triggered.connect(self.openParticleFiles)

        self.openParticleFolderAction = QAction(
            "Open Lost Particle &Folder...", self)
        self.openParticleFolderAction.setToolTip(
            "Load all particle_*.h5 files of a folder")
        self.openParticleFolderAction.setStatusTip(
            "Load all lost particle restart files (particle_*.h5) of a folder")
        self.openParticleFolderAction.triggered.connect(
            self.openParticleFolder)

        self.clearParticlesAction = QAction("Clear Particle &Tracks", self)
        self.clearParticlesAction.setToolTip("Remove all particle tracks")
        self.clearParticlesAction.setStatusTip("Remove all particle tracks")
        self.clearParticlesAction.triggered.connect(self.clearParticleTracks)
        self.clearParticlesAction.setEnabled(bool(self.model.particleTracks))

        self.dataMenu = self.mainMenu.addMenu('D&ata')
        self.dataMenu.addAction(self.openStatePointAction)
        self.dataMenu.addAction(self.sourceSitesAction)
        self.dataMenu.addAction(self.importPropertiesAction)
        self.particleMenuSeparator = self.dataMenu.addSeparator()
        self.dataMenu.addAction(self.openParticlesAction)
        self.dataMenu.addAction(self.openParticleFolderAction)
        self.dataMenu.addAction(self.clearParticlesAction)
        self.updateDataMenu()

        # Edit Menu
        self.applyAction = QAction("&Apply Changes", self)
        self.applyAction.setShortcut("Ctrl+Return")
        self.applyAction.setToolTip('Generate new view with changes applied')
        self.applyAction.setStatusTip('Generate new view with changes applied')
        self.applyAction.triggered.connect(self.applyChanges)

        self.undoAction = QAction('&Undo', self)
        self.undoAction.setShortcut(QtGui.QKeySequence.Undo)
        self.undoAction.setToolTip('Undo')
        self.undoAction.setStatusTip('Undo last plot view change')
        self.undoAction.setDisabled(True)
        self.undoAction.triggered.connect(self.undo)

        self.redoAction = QAction('&Redo', self)
        self.redoAction.setDisabled(True)
        self.redoAction.setToolTip('Redo')
        self.redoAction.setStatusTip('Redo last plot view change')
        self.redoAction.setShortcut(QtGui.QKeySequence.Redo)
        self.redoAction.triggered.connect(self.redo)

        self.restoreAction = QAction("&Restore Default Plot", self)
        self.restoreAction.setShortcut("Ctrl+R")
        self.restoreAction.setToolTip('Restore to default plot view')
        self.restoreAction.setStatusTip('Restore to default plot view')
        self.restoreAction.triggered.connect(self.restoreDefault)

        self.editMenu = self.mainMenu.addMenu('&Edit')
        self.editMenu.addAction(self.applyAction)
        self.editMenu.addSeparator()
        self.editMenu.addAction(self.undoAction)
        self.editMenu.addAction(self.redoAction)
        self.editMenu.addSeparator()
        self.editMenu.addAction(self.restoreAction)
        self.editMenu.addSeparator()
        self.editMenu.aboutToShow.connect(self.updateEditMenu)

        # Edit -> Basis Menu
        self.xyAction = QAction('&xy  ', self)
        self.xyAction.setCheckable(True)
        self.xyAction.setShortcut('Alt+X')
        self.xyAction.setToolTip('Change to xy basis')
        self.xyAction.setStatusTip('Change to xy basis')
        xy_connector = partial(self.editBasis, 'xy', apply=True)
        self.xyAction.triggered.connect(xy_connector)

        self.xzAction = QAction('x&z  ', self)
        self.xzAction.setCheckable(True)
        self.xzAction.setShortcut('Alt+Z')
        self.xzAction.setToolTip('Change to xz basis')
        self.xzAction.setStatusTip('Change to xz basis')
        xz_connector = partial(self.editBasis, 'xz', apply=True)
        self.xzAction.triggered.connect(xz_connector)

        self.yzAction = QAction('&yz  ', self)
        self.yzAction.setCheckable(True)
        self.yzAction.setShortcut('Alt+Y')
        self.yzAction.setToolTip('Change to yz basis')
        self.yzAction.setStatusTip('Change to yz basis')
        yz_connector = partial(self.editBasis, 'yz', apply=True)
        self.yzAction.triggered.connect(yz_connector)

        self.basisMenu = self.editMenu.addMenu('&Basis')
        self.basisMenu.addAction(self.xyAction)
        self.basisMenu.addAction(self.xzAction)
        self.basisMenu.addAction(self.yzAction)
        self.basisMenu.aboutToShow.connect(self.updateBasisMenu)

        # Edit -> Color By Menu
        self.cellAction = QAction('&Cell', self)
        self.cellAction.setCheckable(True)
        self.cellAction.setShortcut('Alt+C')
        self.cellAction.setToolTip('Color by cell')
        self.cellAction.setStatusTip('Color plot by cell')
        cell_connector = partial(self.editColorBy, 'cell', apply=True)
        self.cellAction.triggered.connect(cell_connector)

        self.materialAction = QAction('&Material', self)
        self.materialAction.setCheckable(True)
        self.materialAction.setShortcut('Alt+M')
        self.materialAction.setToolTip('Color by material')
        self.materialAction.setStatusTip('Color plot by material')
        material_connector = partial(self.editColorBy, 'material', apply=True)
        self.materialAction.triggered.connect(material_connector)

        self.temperatureAction = QAction('&Temperature', self)
        self.temperatureAction.setCheckable(True)
        self.temperatureAction.setShortcut('Alt+T')
        self.temperatureAction.setToolTip('Color by temperature')
        self.temperatureAction.setStatusTip('Color plot by temperature')
        temp_connector = partial(self.editColorBy, 'temperature', apply=True)
        self.temperatureAction.triggered.connect(temp_connector)

        self.densityAction = QAction('&Density', self)
        self.densityAction.setCheckable(True)
        self.densityAction.setShortcut('Alt+D')
        self.densityAction.setToolTip('Color by density')
        self.densityAction.setStatusTip('Color plot by density')
        density_connector = partial(self.editColorBy, 'density', apply=True)
        self.densityAction.triggered.connect(density_connector)

        self.colorbyMenu = self.editMenu.addMenu('&Color By')
        self.colorbyMenu.addAction(self.cellAction)
        self.colorbyMenu.addAction(self.materialAction)
        self.colorbyMenu.addAction(self.temperatureAction)
        self.colorbyMenu.addAction(self.densityAction)

        self.colorbyMenu.aboutToShow.connect(self.updateColorbyMenu)

        self.editMenu.addSeparator()

        # Edit -> Other Options
        self.maskingAction = QAction('Enable &Masking', self)
        self.maskingAction.setShortcut('Ctrl+M')
        self.maskingAction.setCheckable(True)
        self.maskingAction.setToolTip('Toggle masking')
        self.maskingAction.setStatusTip('Toggle whether masking is enabled')
        masking_connector = partial(self.toggleMasking, apply=True)
        self.maskingAction.toggled.connect(masking_connector)
        self.editMenu.addAction(self.maskingAction)

        self.highlightingAct = QAction('Enable High&lighting', self)
        self.highlightingAct.setShortcut('Ctrl+L')
        self.highlightingAct.setCheckable(True)
        self.highlightingAct.setToolTip('Toggle highlighting')
        self.highlightingAct.setStatusTip('Toggle whether '
                                          'highlighting is enabled')
        highlight_connector = partial(self.toggleHighlighting, apply=True)
        self.highlightingAct.toggled.connect(highlight_connector)
        self.editMenu.addAction(self.highlightingAct)

        self.overlapAct = QAction('Enable Overlap Coloring', self)
        self.overlapAct.setShortcut('Ctrl+P')
        self.overlapAct.setCheckable(True)
        self.overlapAct.setToolTip('Toggle overlapping regions')
        self.overlapAct.setStatusTip('Toggle display of overlapping '
                                     'regions when enabled')
        overlap_connector = partial(self.toggleOverlaps, apply=True)
        self.overlapAct.toggled.connect(overlap_connector)
        self.editMenu.addAction(self.overlapAct)

        self.outlineAct = QAction('Enable Domain Outlines', self)
        self.outlineAct.setShortcut('Ctrl+U')
        self.outlineAct.setCheckable(True)
        self.outlineAct.setToolTip('Display Cell/Material Boundaries')
        self.outlineAct.setStatusTip('Toggle display of domain '
                                     'outlines when enabled')
        outline_connector = partial(self.toggleOutlinesCell, apply=True)
        self.outlineAct.toggled.connect(outline_connector)
        self.editMenu.addAction(self.outlineAct)

        self.editMenu.addSeparator()

        # Edit -> Cell Isolation
        self.highlightCellAction = QAction('&Highlight Cell...', self)
        self.highlightCellAction.setShortcut('Ctrl+H')
        self.highlightCellAction.setToolTip('Highlight a specific cell ID')
        self.highlightCellAction.setStatusTip('Enter a cell ID to highlight')
        self.highlightCellAction.triggered.connect(self.highlightCellDialog)
        self.addAction(self.highlightCellAction)
        self.editMenu.addAction(self.highlightCellAction)

        self.isolateCellAction = QAction('&Isolate Cell...', self)
        self.isolateCellAction.setShortcut('Ctrl+I')
        self.isolateCellAction.setToolTip('Show only a specific cell ID')
        self.isolateCellAction.setStatusTip(
            'Enter a cell ID to isolate (mask all others)')
        self.isolateCellAction.triggered.connect(self.isolateCellDialog)
        self.addAction(self.isolateCellAction)
        self.editMenu.addAction(self.isolateCellAction)

        self.navigateOverlapAction = QAction('Navigate to &Overlap', self)
        self.navigateOverlapAction.setShortcut('Ctrl+Shift+I')
        self.navigateOverlapAction.setToolTip('Find and zoom to an overlap region')
        self.navigateOverlapAction.setStatusTip(
            'Search nearby slices for an overlap region and zoom to it')
        self.navigateOverlapAction.triggered.connect(self.navigateToOverlap)
        self.addAction(self.navigateOverlapAction)
        self.editMenu.addAction(self.navigateOverlapAction)

        self.nextOverlapAction = QAction('Go to Ne&xt Overlap', self)
        self.nextOverlapAction.setShortcut('Ctrl+Alt+I')
        self.nextOverlapAction.setToolTip('Cycle to the next overlap region')
        self.nextOverlapAction.setStatusTip(
            'Move to the next detected overlap region')
        self.nextOverlapAction.triggered.connect(self.nextOverlap)
        self.addAction(self.nextOverlapAction)
        self.editMenu.addAction(self.nextOverlapAction)

        self.clearCellIsolationAction = QAction(
            'C&lear Cell Isolation', self)
        self.clearCellIsolationAction.setShortcut('Ctrl+Shift+H')
        self.clearCellIsolationAction.setToolTip(
            'Clear cell highlighting/isolation')
        self.clearCellIsolationAction.setStatusTip(
            'Remove all cell highlighting and isolation')
        self.clearCellIsolationAction.triggered.connect(
            self.clearCellIsolation)
        self.addAction(self.clearCellIsolationAction)
        self.editMenu.addAction(self.clearCellIsolationAction)

        # View Menu
        self.dockAction = QAction('Hide &Dock', self)
        self.dockAction.setShortcut("Ctrl+D")
        self.dockAction.setToolTip('Toggle dock visibility')
        self.dockAction.setStatusTip('Toggle dock visibility')
        self.dockAction.triggered.connect(self.toggleDockView)

        self.zoomAction = QAction('&Zoom...', self)
        self.zoomAction.setShortcut('Alt+Shift+Z')
        self.zoomAction.setToolTip('Edit zoom factor')
        self.zoomAction.setStatusTip('Edit zoom factor')
        self.zoomAction.triggered.connect(self.editZoomAct)

        self.toggle3DAction = QAction('&3D View', self)
        self.toggle3DAction.setShortcut('Ctrl+3')
        self.toggle3DAction.setCheckable(True)
        self.toggle3DAction.setToolTip('Switch between the 2D and 3D views')
        self.toggle3DAction.setStatusTip(
            'Switch between the 2D slice plot and the ray-traced 3D view')
        self.toggle3DAction.triggered.connect(self.toggle3DView)

        self.fit3DAction = QAction('&Fit 3D View to Model', self)
        self.fit3DAction.setToolTip('Show the whole model in the 3D view')
        self.fit3DAction.setStatusTip('Show the whole model in the 3D view')
        self.fit3DAction.triggered.connect(
            lambda checked=False: self._run3D(self.viewport3d.fit))

        self.reset3DCameraAction = QAction('Reset 3D &Camera', self)
        self.reset3DCameraAction.setToolTip(
            'Isometric view of the whole model')
        self.reset3DCameraAction.setStatusTip(
            'Reset the 3D camera to an isometric view of the whole model')
        self.reset3DCameraAction.triggered.connect(
            lambda checked=False: self._run3D(self.viewport3d.resetCamera))

        self.viewMenu = self.mainMenu.addMenu('&View')
        self.viewMenu.addAction(self.dockAction)
        self.viewMenu.addSeparator()
        self.viewMenu.addAction(self.zoomAction)
        self.viewMenu.addSeparator()
        self.viewMenu.addAction(self.toggle3DAction)
        self.viewMenu.addAction(self.fit3DAction)
        self.viewMenu.addAction(self.reset3DCameraAction)
        self.viewMenu.aboutToShow.connect(self.updateViewMenu)

        # Window Menu
        self.mainWindowAction = QAction('&Main Window', self)
        self.mainWindowAction.setCheckable(True)
        self.mainWindowAction.setToolTip('Bring main window to front')
        self.mainWindowAction.setStatusTip('Bring main window to front')
        self.mainWindowAction.triggered.connect(self.showMainWindow)

        self.colorDialogAction = QAction('Color &Options', self)
        self.colorDialogAction.setCheckable(True)
        self.colorDialogAction.setToolTip('Bring Color Dialog to front')
        self.colorDialogAction.setStatusTip('Bring Color Dialog to front')
        self.colorDialogAction.triggered.connect(self.showColorDialog)

        # Keyboard Shortcuts Overlay
        self.keyboardShortcutsAction = QAction("&Keyboard Shortcuts...", self)
        self.keyboardShortcutsAction.setShortcut("?")
        self.keyboardShortcutsAction.setToolTip("Display Keyboard Shortcuts")
        self.keyboardShortcutsAction.setStatusTip("Display Keyboard Shortcuts")
        self.keyboardShortcutsAction.triggered.connect(self.toggleShortcuts)

        self.windowMenu = self.mainMenu.addMenu('&Window')
        self.windowMenu.addAction(self.mainWindowAction)
        self.windowMenu.addAction(self.colorDialogAction)
        self.windowMenu.addAction(self.keyboardShortcutsAction)
        self.windowMenu.aboutToShow.connect(self.updateWindowMenu)

    def updateEditMenu(self):
        changed = self.model.currentView != self.model.defaultView
        self.restoreAction.setDisabled(not changed)

        toggle_actions = (self.maskingAction, self.highlightingAct,
                          self.outlineAct, self.overlapAct)
        # Temporarily block signals to avoid triggering plot update
        for action in toggle_actions:
            action.blockSignals(True)
        self.maskingAction.setChecked(self.model.currentView.masking)
        self.highlightingAct.setChecked(self.model.currentView.highlighting)
        self.outlineAct.setChecked(self.model.currentView.outlinesCell)
        self.overlapAct.setChecked(self.model.currentView.color_overlaps)
        for action in toggle_actions:
            action.blockSignals(False)

        num_previous_views = len(self.model.previousViews)
        self.undoAction.setText('&Undo ({})'.format(num_previous_views))
        num_subsequent_views = len(self.model.subsequentViews)
        self.redoAction.setText('&Redo ({})'.format(num_subsequent_views))

    def updateBasisMenu(self):
        self.xyAction.setChecked(self.model.currentView.basis == 'xy')
        self.xzAction.setChecked(self.model.currentView.basis == 'xz')
        self.yzAction.setChecked(self.model.currentView.basis == 'yz')

    def updateColorbyMenu(self):
        cv = self.model.currentView
        self.cellAction.setChecked(cv.colorby == 'cell')
        self.materialAction.setChecked(cv.colorby == 'material')
        self.temperatureAction.setChecked(cv.colorby == 'temperature')
        self.densityAction.setChecked(cv.colorby == 'density')

    def updateViewMenu(self):
        if self.dock.isVisible():
            self.dockAction.setText('Hide &Dock')
        else:
            self.dockAction.setText('Show &Dock')
        self._sync3DControls()

    def updateWindowMenu(self):
        self.colorDialogAction.setChecked(self.colorDialog.isActiveWindow())
        self.mainWindowAction.setChecked(self.isActiveWindow())

    def saveBatchImage(self, view_file):
        """
        Loads a view in the GUI and generates an image

        Parameters
        ----------
        view_file : str or pathlib.Path
            The path to a view file that is compatible with the loaded model.
        """
        # store the
        cv = self.model.currentView
        # load the view from file
        self.loadViewFile(view_file)
        self.waitForPlotIdle()
        self.plotIm.saveImage(view_file.replace('.pltvw', ''))

    # Menu and shared methods
    def loadModel(self, reload=False, use_settings_pkl=True):
        if reload:
            if self.plot_manager is not None:
                self.plot_manager.wait_for_idle()
            self.resetModels()
        else:
            self.model = PlotModel(use_settings_pkl, self.model_path, self.default_res)

            # update plot and model settings
            self.updateRelativeBases()

        self.cellsModel = DomainTableModel(self.model.activeView.cells)
        self.materialsModel = DomainTableModel(self.model.activeView.materials)

        openmc_args = {'threads': self.threads, 'model_path': self.model_path}

        if reload:
            viewport3d = getattr(self, 'viewport3d', None)
            if viewport3d is not None:
                viewport3d.modelReloading()
            loader_thread = Thread(target=_openmcReload, kwargs=openmc_args)
            loader_thread.start()
            while loader_thread.is_alive():
                self.statusBar().showMessage("Reloading model...")
                QApplication.processEvents()

            self.plotIm.model = self.model
            if viewport3d is not None:
                viewport3d.modelReloaded()
            self.applyChanges()

    def saveImage(self, filename=None):
        if filename is None:
            filename, ext = QFileDialog.getSaveFileName(self,
                                                        "Save Plot Image",
                                                        "untitled",
                                                        "Images (*.png)")
        if filename:
            if self.in3D:
                filename = str(filename)
                if not Path(filename).suffix:
                    filename += '.png'
                # Wait for the full-resolution image
                self.viewport3d.waitForRender(30000)
                if not self.viewport3d.exportImage().save(filename):
                    self.statusBar().showMessage(
                        'Could not save the image to {}'.format(filename),
                        5000)
                    return
            else:
                self.plotIm.saveImage(filename)
            self.statusBar().showMessage('Plot Image Saved', 5000)

    def copyImageToClipboard(self):
        if self.in3D:
            self.viewport3d.waitForRender(30000)
            image = self.viewport3d.exportImage()
            if not image.isNull():
                QApplication.clipboard().setImage(image)
                self.statusBar().showMessage('3D View Image Copied', 5000)
                return True
        elif self.plotIm.copyImageToClipboard():
            self.statusBar().showMessage('Plot Image Copied', 5000)
            return True

        self.statusBar().showMessage('No Plot Image Available', 5000)
        return False

    def saveView(self):
        filename, ext = QFileDialog.getSaveFileName(self,
                                                    "Save View Settings",
                                                    "untitled",
                                                    "View Settings (*.pltvw)")
        if filename:
            if "." not in filename:
                filename += ".pltvw"

            saved = {'version': self.model.version,
                     'current': self.model.currentView,
                     'view3d': self.model.view3d.to_dict(),
                     'in3D': self.in3D}
            with open(filename, 'wb') as file:
                pickle.dump(saved, file)

    def loadViewFile(self, filename):
        try:
            with open(filename, 'rb') as file:
                saved = pickle.load(file)
        except Exception:
            message = 'Error loading plot settings'
            saved = {'version': None,
                     'current': None}

        if saved['version'] == self.model.version:
            self.model.activeView = saved['current']
            apply_cell_search_defaults(self.model.activeView)
            # Handle backward compatibility for outline attributes
            if not hasattr(self.model.activeView, 'outlinesCell'):
                self.model.activeView.outlinesCell = False
            if not hasattr(self.model.activeView, 'outlinesMat'):
                self.model.activeView.outlinesMat = False
            # View files written by older versions have no 3D settings
            view3d = saved.get('view3d')
            if isinstance(view3d, dict):
                self.model.view3d = View3DState.from_dict(view3d)
                self.view3DPanel.update()
                self.particlePanel.updateOptions()
                self.viewport3d.settingsChanged()
                self.viewport3d.domainStylesChanged()
            self.geometryPanel.update()
            self.colorDialog.updateDialogValues()
            self.applyChanges()
            if 'in3D' in saved and self.isVisible():
                self.toggle3DView(bool(saved['in3D']))
            message = '{} loaded'.format(filename)
        else:
            message = 'Error loading plot settings. Incompatible model.'
        self.statusBar().showMessage(message, 5000)

    def openView(self):
        filename, ext = QFileDialog.getOpenFileName(self, "Open View Settings",
                                                    ".", "*.pltvw")
        if filename:
            self.loadViewFile(filename)

    def openStatePoint(self):
        # check for an alread-open statepoint
        if self.model.statepoint:
            msg_box = QMessageBox()
            msg_box.setText("Please close the current statepoint file before "
                            "opening a new one.")
            msg_box.setIcon(QMessageBox.Information)
            msg_box.setStandardButtons(QMessageBox.Ok)
            msg_box.exec()
            return
        filename, ext = QFileDialog.getOpenFileName(self, "Open StatePoint",
                                                    ".", "*.h5")
        if filename:
            try:
                self.model.openStatePoint(filename)
                message = 'Opened statepoint file: {}'
            except (FileNotFoundError, OSError):
                message = 'Error opening statepoint file: {}'
                msg_box = QMessageBox()
                msg = "Could not open statepoint file: \n\n {} \n"
                msg_box.setText(msg.format(filename))
                msg_box.setIcon(QMessageBox.Warning)
                msg_box.setStandardButtons(QMessageBox.Ok)
                msg_box.exec()
            finally:
                self.statusBar().showMessage(message.format(filename), 5000)
            self.updateDataMenu()
            self.tallyPanel.update()

    def importProperties(self):
        filename, ext = QFileDialog.getOpenFileName(self, "Import properties",
                                                    ".", "*.h5")
        if not filename:
            return

        try:
            openmc.lib.import_properties(filename)
            message = 'Imported properties: {}'
        except (FileNotFoundError, OSError, openmc.lib.exc.OpenMCError) as e:
            message = 'Error opening properties file: {}'
            msg_box = QMessageBox()
            msg_box.setText(f"Error opening properties file: \n\n {e} \n")
            msg_box.setIcon(QMessageBox.Warning)
            msg_box.setStandardButtons(QMessageBox.Ok)
            msg_box.exec()
        finally:
            self.statusBar().showMessage(message.format(filename), 5000)

        if self.model.activeView.colorby == 'temperature':
            self.applyChanges()

    def closeStatePoint(self):
        # remove the statepoint object and update the data menu
        filename = self.model.statepoint.filename
        self.model.statepoint = None
        self.model.currentView.selectedTally = None
        self.model.activeView.selectedTally = None

        msg = "Closed statepoint file {}".format(filename)
        self.statusBar().showMessage(msg)
        self.updateDataMenu()
        self.tallyPanel.selectTally()
        self.tallyPanel.update()
        self.plotIm.updatePixmap()

    def updateDataMenu(self):
        if self.model.statepoint:
            self.closeStatePointAction = QAction("&Close statepoint", self)
            self.closeStatePointAction.setToolTip("Close current statepoint")
            self.closeStatePointAction.triggered.connect(self.closeStatePoint)
            separator = getattr(self, "particleMenuSeparator", None)
            if separator is not None:
                self.dataMenu.insertAction(separator,
                                           self.closeStatePointAction)
            else:
                self.dataMenu.addAction(self.closeStatePointAction)
        elif hasattr(self, "closeStatePointAction"):
            self.dataMenu.removeAction(self.closeStatePointAction)


    def updateMeshAnnotations(self):
        self.model.activeView.mesh_annotations = self.meshAnnotationPanel.get_checked_meshes()

    def plotSourceSites(self):
        self.sourceSitesDialog.show()
        self.sourceSitesDialog.raise_()
        self.sourceSitesDialog.activateWindow()

    # Particle tracks

    def _modelDirectory(self):
        path = Path(self.model_path)
        return path.parent if path.is_file() else path

    def _announceLostParticles(self):
        """Point out lost particle files written next to the model"""
        try:
            n = len(scan_directory(self._modelDirectory()))
        except OSError:
            return
        if n:
            self.statusBar().showMessage(
                'Found {} lost particle file{} in the model directory. Use '
                'Data > Open Lost Particle Folder... to show their '
                'tracks.'.format(n, '' if n == 1 else 's'), 15000)

    def openParticleFiles(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, 'Open Particle Files', str(self._modelDirectory()),
            'Particle files (*.h5);;All files (*)')
        if paths:
            self.addParticles(paths)

    def openParticleFolder(self):
        directory = QFileDialog.getExistingDirectory(
            self, 'Open Lost Particle Folder', str(self._modelDirectory()))
        if not directory:
            return
        try:
            paths = scan_directory(directory)
        except OSError:
            paths = []
        if not paths:
            QMessageBox.information(
                self, 'Open Lost Particle Folder',
                'No lost particle files (particle_*.h5) were found in\n\n'
                '{}'.format(directory))
            return
        self.addParticles(paths)

    @staticmethod
    def _particleKey(particle):
        path = particle.path
        if path:
            try:
                path = str(Path(path).resolve())
            except OSError:
                pass
        return (path, particle.label)

    def addParticles(self, paths):
        """Load particle restart or track files and show their tracks

        Parameters
        ----------
        paths : iterable of str or pathlib.Path
            Particle restart files (``particle_*.h5``) or track files

        Returns
        -------
        list of openmc_plotter.particles.ParticleTrackData
            The particles that were added. Particles that are already loaded
            are skipped.
        """
        existing = self.model.particleTracks
        known = {self._particleKey(p) for p in existing}
        new = []
        errors = []
        QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            for path in paths:
                try:
                    particles = load_particle_file(path)
                except Exception as e:
                    errors.append('{}: {}'.format(Path(path).name, e))
                    continue
                for particle in particles:
                    key = self._particleKey(particle)
                    if key not in known:
                        known.add(key)
                        new.append(particle)
        finally:
            QApplication.restoreOverrideCursor()

        if errors:
            shown = errors[:20]
            if len(errors) > len(shown):
                shown.append('... and {} more'.format(
                    len(errors) - len(shown)))
            QMessageBox.warning(
                self, 'Open Particle Files',
                'Could not read {} file{}:\n\n{}'.format(
                    len(errors), '' if len(errors) == 1 else 's',
                    '\n'.join(shown)))

        if new:
            assign_colors(new, start=len(existing))
            existing.extend(new)
            self.particlesChanged()
            self.dock.setVisible(True)
            self.dock.showPanel(self.particlePanel)
            if len(new) == 1:
                self.particlePanel.selectParticle(new[0])
            self.statusBar().showMessage('Loaded {} particle{}'.format(
                len(new), '' if len(new) == 1 else 's'), 5000)
        elif not errors:
            self.statusBar().showMessage(
                'The particles are already loaded', 5000)
        return new

    def clearParticleTracks(self):
        self.particlePanel.cancelReplay()
        self.model.particleTracks.clear()
        self.particlesChanged()
        self.statusBar().showMessage('Particle tracks cleared', 5000)

    def particlesChanged(self, refresh_panel=True):
        """Redraw the particle tracks after particles or options changed

        Parameters
        ----------
        refresh_panel : bool
            Whether to update the table and options of the particle panel
        """
        if self.in3D:
            # The hidden 2D plot is redrawn when it is shown again
            self._pixmapDirty = True
        else:
            self.plotIm.updatePixmap()
        self.viewport3d.particlesChanged()
        if refresh_panel:
            self.particlePanel.update()
        self.clearParticlesAction.setEnabled(bool(self.model.particleTracks))

    def toggleParticleTracks2D(self, checked):
        self.model.particleOptions['show2d'] = bool(checked)
        self.particlesChanged()

    def showParticleDetails(self, particle):
        """Select a particle in the particle panel to show its details"""
        self.dock.setVisible(True)
        self.dock.showPanel(self.particlePanel)
        self.particlePanel.selectParticle(particle)

    def _referenceWidth(self, axes):
        """Size in [cm] of the model along some axes"""
        state = self.model.view3d
        try:
            extent = [float(state.scene_upper_right[i]) -
                      float(state.scene_lower_left[i]) for i in axes]
        except (TypeError, ValueError, IndexError):
            extent = []
        extent = [e for e in extent if math.isfinite(e) and e > 0.0]
        if self.viewport3d.available and extent:
            return max(extent)
        dv = self.model.defaultView
        return max(float(dv.width), float(dv.height))

    @staticmethod
    def _particlePosition(particle):
        position = particle.key_position()
        if position is None:
            return None
        position = np.asarray(position, dtype=float).reshape(-1)[:3]
        if position.size < 3 or not np.all(np.isfinite(position)):
            return None
        return position

    def showParticle(self, particle, in3d=None):
        """Center the 2D or 3D view on where a particle was lost

        Parameters
        ----------
        particle : openmc_plotter.particles.ParticleTrackData
            Particle to show
        in3d : bool, optional
            Whether to show the particle in the 3D view. Defaults to the view
            that is currently shown.
        """
        position = self._particlePosition(particle)
        if position is None:
            self.statusBar().showMessage(
                '{} has no recorded position'.format(particle.summary()),
                5000)
            return
        in3d = self.in3D if in3d is None else bool(in3d)
        if in3d and not self.viewport3d.available:
            self.statusBar().showMessage(
                capability_message(self.viewport3d.capability), 10000)
            return

        particle.visible = True
        if in3d:
            self.model.view3d.show_tracks = True
            self.toggle3DView(True)
            self.particlesChanged()
            self.particlePanel.selectParticle(particle)
            axes = (0, 1, 2)
            width = focus_width(particle, axes, self._referenceWidth(axes))
            self.viewport3d.lookAt(position, width)
            self.viewport3d.stateChanged.emit()
        else:
            self.model.particleOptions['show2d'] = True
            self.particlesChanged()
            self.particlePanel.selectParticle(particle)
            axes = (self.xBasis, self.yBasis)
            width = focus_width(particle, axes, self._referenceWidth(axes))
            self.showPointIn2D(position, width)

        self.statusBar().showMessage('Showing {} at ({})'.format(
            particle.summary(),
            ', '.join('{:.6g}'.format(x) for x in position)), 5000)

    def cutThroughParticle(self, particle, axis=None):
        """Cut the 3D view with a plane through where a particle was lost

        Parameters
        ----------
        particle : openmc_plotter.particles.ParticleTrackData
            Particle to show
        axis : {'x', 'y', 'z'}, optional
            Normal of the cut plane. Defaults to the axis closest to the
            viewing direction.
        """
        position = self._particlePosition(particle)
        if position is None:
            self.statusBar().showMessage(
                '{} has no recorded position'.format(particle.summary()),
                5000)
            return
        if not self.toggle3DView(True):
            return
        particle.visible = True
        self.model.view3d.show_tracks = True
        self.particlesChanged()
        self.particlePanel.selectParticle(particle)
        self.viewport3d.lookAt(position)
        self.viewport3d.cutThrough(position, axis)
        self.statusBar().showMessage(
            'Cut through {}'.format(particle.summary()), 5000)

    def applyChanges(self):
        if self.model.activeView != self.model.currentView:
            if self.model.activeView.selectedTally is not None:
                self.tallyPanel.updateModel()
            self.updateMeshAnnotations()
            self.model.storeCurrent()
            self.model.subsequentViews = []
            self.requestPlotUpdate()
        else:
            self.statusBar().showMessage('No changes to apply.', 3000)

    def undo(self):
        if not self.model.previousViews:
            return
        self.model.undo()
        self.geometryPanel.update()
        self.colorDialog.updateDialogValues()
        self.requestPlotUpdate()

        if not self.model.previousViews:
            self.undoAction.setDisabled(True)
        self.redoAction.setDisabled(False)

    def redo(self):
        if not self.model.subsequentViews:
            return
        self.model.redo()
        self.geometryPanel.update()
        self.colorDialog.updateDialogValues()
        self.requestPlotUpdate()

        if not self.model.subsequentViews:
            self.redoAction.setDisabled(True)
        self.undoAction.setDisabled(False)

    def restoreDefault(self):
        if self.model.currentView != self.model.defaultView:
            self.model.storeCurrent()
            self.model.activeView.adopt_plotbase(self.model.defaultView)
            self.geometryPanel.update()
            self.colorDialog.updateDialogValues()
            self.requestPlotUpdate()

            self.model.subsequentViews = []

    def editBasis(self, basis, apply=False):
        self.model.activeView.basis = basis
        self.geometryPanel.updateBasis()
        if apply:
            self.applyChanges()

    def editColorBy(self, domain_kind, apply=False):
        self.model.activeView.colorby = domain_kind
        self.geometryPanel.updateColorBy()
        self.colorDialog.updateColorBy()
        if apply:
            self.applyChanges()

    def editUniverseLevel(self, level, apply=False):
        if level in ('all', ''):
            self.model.activeView.level = -1
        else:
            self.model.activeView.level = int(level)
        self.geometryPanel.updateUniverseLevel()
        self.colorDialog.updateUniverseLevel()
        if apply:
            self.applyChanges()

    def toggleOverlaps(self, state, apply=False):
        self.model.activeView.color_overlaps = bool(state)
        self.colorDialog.updateOverlap()
        if apply:
            self.applyChanges()

    def editColorMap(self, colormap_name, property_type, apply=False):
        self.model.activeView.colormaps[property_type] = colormap_name
        self.plotIm.updateColorMap(colormap_name, property_type)
        self.colorDialog.updateColorMaps()
        if apply:
            self.applyChanges()

    def editColorbarMin(self, min_val, property_type, apply=False):
        av = self.model.activeView
        current = av.user_minmax[property_type]
        av.user_minmax[property_type] = (min_val, current[1])
        self.colorDialog.updateColorMinMax()
        self.plotIm.updateColorMinMax(property_type)
        if apply:
            self.applyChanges()

    def editColorbarMax(self, max_val, property_type, apply=False):
        av = self.model.activeView
        current = av.user_minmax[property_type]
        av.user_minmax[property_type] = (current[0], max_val)
        self.colorDialog.updateColorMinMax()
        self.plotIm.updateColorMinMax(property_type)
        if apply:
            self.applyChanges()

    def toggleColorbarScale(self, state, property, apply=False):
        av = self.model.activeView
        av.color_scale_log[property] = bool(state)
        # temporary, should be resolved diferently in the future
        cv = self.model.currentView
        cv.color_scale_log[property] = bool(state)
        self.plotIm.updateColorbarScale()
        if apply:
            self.applyChanges()

    def toggleUserMinMax(self, state, property):
        av = self.model.activeView
        av.use_custom_minmax[property] = bool(state)
        if av.user_minmax[property] == (0.0, 0.0):
            av.user_minmax[property] = copy.copy(av.data_minmax[property])
        self.plotIm.updateColorMinMax('temperature')
        self.plotIm.updateColorMinMax('density')
        self.colorDialog.updateColorMinMax()

    def toggleDataIndicatorCheckBox(self, state, property, apply=False):
        av = self.model.activeView
        av.data_indicator_enabled[property] = bool(state)

        cv = self.model.currentView
        cv.data_indicator_enabled[property] = bool(state)

        self.plotIm.updateDataIndicatorVisibility()
        if apply:
            self.applyChanges()

    def toggleMasking(self, state, apply=False):
        self.model.activeView.masking = bool(state)
        self.colorDialog.updateMasking()
        if apply:
            self.applyChanges()

    def toggleHighlighting(self, state, apply=False):
        self.model.activeView.highlighting = bool(state)
        self.colorDialog.updateHighlighting()
        if apply:
            self.applyChanges()

    def _navigateToCell(self, cell_id):
        """Navigate to and zoom in on a specific cell.

        Uses a multi-strategy approach to locate cells reliably for both
        native CSG models and DAGMC geometries:
          1. Check if the cell is visible in the current rendered slice (fast).
          2. For cells with a finite bounding box, use it directly (CSG path).
          3. For DAGMC/infinite-bbox cells, scan slices along the perpendicular
             axis to find a slice that intersects the cell.
          4. Fall back to targeted random sampling within the global bbox.

        Parameters
        ----------
        cell_id : int
            The ID of the cell to navigate to
        """
        cell = self.model.modelCells[cell_id]
        bbox = cell.bounding_box
        av = self.model.activeView
        apply_cell_search_defaults(av)

        # --- Strategy 1: Check the current rendered pixel map ---
        # This is the fastest path and works identically for CSG and DAGMC.
        location = self._findCellInCurrentSlice(cell_id)
        if location is not None:
            av.origin = list(location["center"])
            av.width = location["width"]
            av.height = location["height"]
            self._updateGeometryPanelFromActiveView()
            self.applyChanges()
            return

        # Check if bounding box is finite (typical for native CSG cells)
        has_inf = (np.any(np.isinf(bbox.lower_left)) or
                   np.any(np.isinf(bbox.upper_right)))

        if not has_inf:
            # --- Strategy 2: Finite bounding box (CSG cells) ---
            location = self._findCellByBoundingBox(
                cell_id, bbox, scan_res=av.cellSearchSliceResolution)
            if location is not None:
                av.origin = list(location["origin"])
                av.width = location["width"]
                av.height = location["height"]
                self._updateGeometryPanelFromActiveView()
                self.applyChanges()
                return

        # --- Strategy 3: Slice scan for DAGMC cells ---
        # DAGMC cells often have infinite bounding boxes reported by OpenMC,
        # but they do exist at specific locations in the geometry. Scan slices
        # along the perpendicular axis to find one that intersects the cell.
        location = self._findCellBySliceScan(
            cell_id,
            num_slices=av.cellSearchNumSlices,
            scan_res=av.cellSearchSliceResolution,
            fallback_range_scale=av.cellSearchFallbackRange)
        if location is not None:
            av.origin = list(location["origin"])
            av.width = location["width"]
            av.height = location["height"]
            self._updateGeometryPanelFromActiveView()
            self.applyChanges()
            self.statusBar().showMessage(
                f"Navigated to cell {cell_id} (found on a different slice).",
                5000)
            return

        # --- Strategy 4: Targeted random sampling fallback ---
        point = self._findCellBySampling(
            cell_id,
            num_samples=av.cellSearchNumSamples,
            fallback_extent_scale=av.cellSearchFallbackRange,
            center_bias=av.cellSearchCenterBias,
            center_span=av.cellSearchCenterSpan)
        if point is not None:
            av.origin = list(point)

            # Use a reasonable default zoom (10% of global bbox)
            lower_left, upper_right = openmc.lib.global_bounding_box()
            if not np.any(np.isinf(lower_left)) and not np.any(
                    np.isinf(upper_right)):
                global_width = np.abs(upper_right - lower_left)
                zoom_factor = 0.1
                if av.basis == 'xy':
                    av.width = global_width[0] * zoom_factor
                    av.height = global_width[1] * zoom_factor
                elif av.basis == 'yz':
                    av.width = global_width[1] * zoom_factor
                    av.height = global_width[2] * zoom_factor
                else:  # xz
                    av.width = global_width[0] * zoom_factor
                    av.height = global_width[2] * zoom_factor

            self._updateGeometryPanelFromActiveView()
            self.applyChanges()
            return

        # --- All strategies exhausted ---
        QMessageBox.warning(
            self, "Navigate to Cell",
            f"Cell {cell_id} exists in the model but could not be located "
            f"in the current view or nearby slices.\n\n"
            f"Try increasing the navigate-to-cell search settings, changing "
            f"the view basis, or adjusting the origin manually to a region "
            f"where you expect this cell to appear.")

    def navigateToOverlap(self):
        """Navigate the current view to a nearby overlap region."""
        locations = self._getOverlapCycleLocations(force_refresh=True)
        if not locations:
            self._showOverlapNotFoundMessage()
            return

        av = self.model.activeView
        self.overlap_cycle_index = self._getNearestOverlapIndex(locations, av.origin)
        self._applyOverlapLocation(locations[self.overlap_cycle_index],
                                   'Navigated to overlap region.')

    def nextOverlap(self):
        """Cycle to the next detected overlap region."""
        locations = self._getOverlapCycleLocations()
        if not locations:
            self._showOverlapNotFoundMessage()
            return

        if self.overlap_cycle_index < 0:
            av = self.model.activeView
            self.overlap_cycle_index = self._getNearestOverlapIndex(locations, av.origin)
        else:
            self.overlap_cycle_index = (self.overlap_cycle_index + 1) % len(locations)

        current_num = self.overlap_cycle_index + 1
        total = len(locations)
        self._applyOverlapLocation(
            locations[self.overlap_cycle_index],
            f'Navigated to overlap region {current_num} of {total}.')

    def _applyOverlapLocation(self, location, status_message):
        av = self.model.activeView
        av.origin = list(location["origin"])
        av.width = location["width"]
        av.height = location["height"]
        self._updateGeometryPanelFromActiveView()
        self.applyChanges()
        self.statusBar().showMessage(status_message, 5000)

    def _showOverlapNotFoundMessage(self):
        QMessageBox.warning(
            self, "Navigate to Overlap",
            "No overlap region could be located in the current view or "
            "nearby slices.\n\nTry enabling overlap coloring, changing "
            "the view basis, or increasing the overlap search settings.")

    def _getOverlapCycleLocations(self, force_refresh=False):
        av = self.model.activeView
        apply_cell_search_defaults(av)

        signature = (
            av.basis,
            int(av.cellSearchNumSlices),
            int(av.cellSearchSliceResolution),
            int(av.cellSearchNumSamples),
            round(float(av.cellSearchFallbackRange), 4),
            round(float(av.cellSearchCenterBias), 4),
            round(float(av.cellSearchCenterSpan), 4),
        )

        if force_refresh or self.overlap_cycle_signature != signature:
            self.overlap_cycle_locations = self._collectOverlapLocations()
            self.overlap_cycle_signature = signature
            self.overlap_cycle_index = -1

        return self.overlap_cycle_locations

    def _collectOverlapLocations(self):
        """Collect overlap regions across the current basis and nearby slices."""
        av = self.model.activeView
        av_origin = self._normalizeOrigin(av.origin)
        scan_res = max(10, int(av.cellSearchSliceResolution))
        locations = []

        current_view = copy.deepcopy(av)
        current_view.h_res = scan_res
        current_view.v_res = scan_res
        current_view.color_overlaps = True
        locations.extend(
            self._getOverlapLocationsForView(current_view, margin=2.0, min_fraction=0.02))

        lower_left, upper_right = openmc.lib.global_bounding_box()
        if av.basis == 'xy':
            perp_idx = 2
        elif av.basis == 'yz':
            perp_idx = 0
        else:
            perp_idx = 1

        lo = lower_left[perp_idx]
        hi = upper_right[perp_idx]
        fallback_range_scale = max(float(av.cellSearchFallbackRange), 0.5)
        if np.isinf(lo) or np.isinf(hi):
            current_perp = av_origin[perp_idx]
            fallback_half_range = max(av.width, av.height) * fallback_range_scale
            lo = current_perp - fallback_half_range
            hi = current_perp + fallback_half_range

        scan_view = copy.deepcopy(av)
        scan_view.h_res = scan_res
        scan_view.v_res = scan_res
        scan_view.color_overlaps = True
        num_slices = max(1, int(av.cellSearchNumSlices))

        for pos in np.linspace(lo, hi, num_slices):
            new_origin = list(av_origin)
            new_origin[perp_idx] = pos
            scan_view.origin = new_origin
            locations.extend(
                self._getOverlapLocationsForView(scan_view, margin=2.5, min_fraction=0.05))

        deduped = self._dedupeOverlapLocations(locations, av.basis)
        if deduped:
            return self._sortOverlapLocations(deduped, av.basis)

        sampled = self._findOverlapBySampling(
            num_samples=av.cellSearchNumSamples,
            fallback_extent_scale=av.cellSearchFallbackRange,
            center_bias=av.cellSearchCenterBias,
            center_span=av.cellSearchCenterSpan)
        return [sampled] if sampled is not None else []

    def _getOverlapLocationsForView(self, view, margin, min_fraction):
        try:
            ids_map = openmc.lib.id_map(view.view_params)
        except Exception:
            return []

        return self._getLocationsFromMask(
            ids_map[:, :, 0], _OVERLAP, view, margin=margin,
            min_fraction=min_fraction)

    def _getNearestOverlapIndex(self, locations, origin):
        origin = self._normalizeOrigin(origin)
        distances = [
            np.linalg.norm(self._normalizeOrigin(location["origin"]) - origin)
            for location in locations
        ]
        return int(np.argmin(distances))

    def _sortOverlapLocations(self, locations, basis):
        if basis == 'xy':
            order = (2, 0, 1)
        elif basis == 'yz':
            order = (0, 1, 2)
        else:
            order = (1, 0, 2)

        return sorted(locations,
                      key=lambda loc: tuple(round(loc["origin"][idx], 6)
                                            for idx in order))

    def _dedupeOverlapLocations(self, locations, basis):
        deduped = []
        for location in self._sortOverlapLocations(locations, basis):
            if not any(self._sameOverlapLocation(location, existing, basis)
                       for existing in deduped):
                deduped.append(location)
        return deduped

    def _sameOverlapLocation(self, first, second, basis):
        if basis == 'xy':
            plane_idx = (0, 1)
            perp_idx = 2
        elif basis == 'yz':
            plane_idx = (1, 2)
            perp_idx = 0
        else:
            plane_idx = (0, 2)
            perp_idx = 1

        first_origin = self._normalizeOrigin(first["origin"])
        second_origin = self._normalizeOrigin(second["origin"])
        plane_distance = np.linalg.norm(first_origin[list(plane_idx)] -
                                        second_origin[list(plane_idx)])
        perp_distance = abs(first_origin[perp_idx] - second_origin[perp_idx])
        size_scale = max(first["width"], first["height"],
                         second["width"], second["height"], 1e-9)

        return (plane_distance <= 0.35 * size_scale and
                perp_distance <= 0.60 * size_scale)

    def _findOverlapInCurrentSlice(self):
        """Search the current slice for overlap pixels."""
        av = self.model.activeView
        scan_res = max(10, int(av.cellSearchSliceResolution))
        scan_view = copy.deepcopy(self.model.currentView)
        scan_view.h_res = scan_res
        scan_view.v_res = scan_res
        scan_view.color_overlaps = True
        locations = self._getOverlapLocationsForView(
            scan_view, margin=2.0, min_fraction=0.02)
        return locations[0] if locations else None

    def _findOverlapBySliceScan(self, num_slices=20, scan_res=50,
                                fallback_range_scale=5.0):
        """Scan adjacent slices to find an overlap region."""
        av = self.model.activeView
        lower_left, upper_right = openmc.lib.global_bounding_box()
        num_slices = max(1, int(num_slices))
        scan_res = max(10, int(scan_res))
        fallback_range_scale = max(float(fallback_range_scale), 0.5)

        if av.basis == 'xy':
            perp_idx = 2
        elif av.basis == 'yz':
            perp_idx = 0
        else:
            perp_idx = 1

        lo = lower_left[perp_idx]
        hi = upper_right[perp_idx]
        if np.isinf(lo) or np.isinf(hi):
            current_perp = av.origin[perp_idx]
            fallback_half_range = max(av.width, av.height) * fallback_range_scale
            lo = current_perp - fallback_half_range
            hi = current_perp + fallback_half_range

        scan_view = copy.deepcopy(av)
        scan_view.h_res = scan_res
        scan_view.v_res = scan_res
        scan_view.color_overlaps = True

        for pos in np.linspace(lo, hi, num_slices):
            new_origin = list(av.origin)
            new_origin[perp_idx] = pos
            scan_view.origin = new_origin
            try:
                ids_map = openmc.lib.id_map(scan_view.view_params)
            except Exception:
                continue

            locations = self._getLocationsFromMask(
                ids_map[:, :, 0], _OVERLAP, scan_view, margin=2.5,
                min_fraction=0.05)
            if locations:
                return locations[0]

        return None

    def _findOverlapBySampling(self, num_samples=3000,
                               fallback_extent_scale=5.0, center_bias=0.33,
                               center_span=0.30):
        """Randomly sample the geometry to find an overlap region."""
        lower_left, upper_right = openmc.lib.global_bounding_box()
        num_samples = max(1, int(num_samples))
        fallback_extent_scale = max(float(fallback_extent_scale), 0.5)
        center_bias = min(max(float(center_bias), 0.0), 1.0)
        center_span = min(max(float(center_span), 0.01), 1.0)

        if np.any(np.isinf(lower_left)) or np.any(np.isinf(upper_right)):
            av = self.model.activeView
            center = self._normalizeOrigin(av.origin)
            half_extent = max(av.width, av.height) * fallback_extent_scale
            lower_left = center - half_extent
            upper_right = center + half_extent

        center = (lower_left + upper_right) / 2.0
        extent = upper_right - lower_left
        av = self.model.activeView
        scan_res = max(10, int(av.cellSearchSliceResolution))
        sample_view = copy.deepcopy(av)
        sample_view.h_res = scan_res
        sample_view.v_res = scan_res
        sample_view.color_overlaps = True

        for _ in range(num_samples):
            if np.random.random() < center_bias:
                sample_origin = (
                    center
                    + np.random.uniform(-center_span, center_span, 3) * extent
                )
            else:
                sample_origin = np.random.uniform(lower_left, upper_right)

            sample_view.origin = list(sample_origin)

            try:
                ids_map = openmc.lib.id_map(sample_view.view_params)
            except Exception:
                continue

            locations = self._getLocationsFromMask(
                ids_map[:, :, 0], _OVERLAP, sample_view, margin=2.5,
                min_fraction=0.05)
            if locations:
                return locations[0]

        return None

    def _findCellInCurrentSlice(self, cell_id):
        """Search the current rendered pixel map for a cell.

        This is fast and reliable because id_map already contains the cell IDs
        for every pixel in the current slice — works for both CSG and DAGMC.

        Returns
        -------
        dict or None
            Dict with 'center' (3D origin), 'width', 'height' if found.
        """
        if self.model.ids_map is None:
            return None

        cell_ids = self.model.cell_ids
        mask = (cell_ids == cell_id)
        if not np.any(mask):
            return None

        av = self.model.activeView
        cv = self.model.currentView

        location = self._getLocationFromMask(
            cell_ids, cell_id, cv, margin=2.0, min_fraction=0.02)
        if location is None:
            return None

        return {
            "center": location["origin"],
            "width": location["width"],
            "height": location["height"],
        }

    def _findCellByBoundingBox(self, cell_id, bbox, scan_res=50):
        """Probe a finite cell bounding box and return a slice with cell pixels."""
        av = self.model.activeView
        scan_view = copy.deepcopy(av)
        scan_res = max(10, int(scan_res))
        scan_view.h_res = scan_res
        scan_view.v_res = scan_res
        scan_view.origin = list(bbox.center)

        bbox_width = bbox.width
        margin = 1.2
        min_width = av.width * 0.05
        min_height = av.height * 0.05
        if av.basis == 'xy':
            scan_view.width = max(bbox_width[0] * margin, min_width)
            scan_view.height = max(bbox_width[1] * margin, min_height)
        elif av.basis == 'yz':
            scan_view.width = max(bbox_width[1] * margin, min_width)
            scan_view.height = max(bbox_width[2] * margin, min_height)
        else:  # xz
            scan_view.width = max(bbox_width[0] * margin, min_width)
            scan_view.height = max(bbox_width[2] * margin, min_height)

        try:
            ids_map = openmc.lib.id_map(scan_view.view_params)
        except Exception:
            return None

        return self._getLocationFromMask(
            ids_map[:, :, 0], cell_id, scan_view, margin=1.2, min_fraction=0.05)

    def _findCellBySliceScan(self, cell_id, num_slices=20, scan_res=50,
                             fallback_range_scale=5.0):
        """Scan slices along the perpendicular axis to find a DAGMC cell.

        For DAGMC cells not visible in the current slice, this method generates
        low-resolution id_maps at different positions along the axis
        perpendicular to the current view basis.

        Parameters
        ----------
        cell_id : int
            The cell ID to search for
        num_slices : int
            Number of slices to test along the perpendicular axis
        scan_res : int
            Resolution of the temporary slice scan image
        fallback_range_scale : float
            Multiplier applied to the current view size when the global
            bounding box is infinite

        Returns
        -------
        dict or None
            Dict with 'origin', 'width', 'height' if the cell was found.
        """
        av = self.model.activeView
        lower_left, upper_right = openmc.lib.global_bounding_box()
        num_slices = max(1, int(num_slices))
        scan_res = max(10, int(scan_res))
        fallback_range_scale = max(float(fallback_range_scale), 0.5)

        # Determine the perpendicular axis index and its range
        if av.basis == 'xy':
            perp_idx = 2  # z-axis
        elif av.basis == 'yz':
            perp_idx = 0  # x-axis
        else:  # xz
            perp_idx = 1  # y-axis

        lo = lower_left[perp_idx]
        hi = upper_right[perp_idx]
        if np.isinf(lo) or np.isinf(hi):
            # Fall back to scanning a range proportional to the current view
            current_perp = av.origin[perp_idx]
            fallback_half_range = max(av.width, av.height) * fallback_range_scale
            lo = current_perp - fallback_half_range
            hi = current_perp + fallback_half_range

        # Build a lightweight view copy for scanning
        scan_view = copy.deepcopy(av)
        scan_view.h_res = scan_res
        scan_view.v_res = scan_res

        slice_positions = np.linspace(lo, hi, num_slices)

        for pos in slice_positions:
            new_origin = list(av.origin)
            new_origin[perp_idx] = pos
            scan_view.origin = new_origin
            try:
                ids_map = openmc.lib.id_map(scan_view.view_params)
            except Exception:
                continue

            scan_cell_ids = ids_map[:, :, 0]
            mask = (scan_cell_ids == cell_id)
            if not np.any(mask):
                continue

            location = self._getLocationFromMask(
                scan_cell_ids, cell_id, scan_view, margin=2.5, min_fraction=0.05)
            if location is not None:
                return location

        return None

    def _findCellBySampling(self, cell_id, num_samples=3000,
                            fallback_extent_scale=5.0, center_bias=0.33,
                            center_span=0.30):
        """Find a cell location by sampling random points in the geometry.

        This is the last-resort fallback. It uses more samples than the
        previous implementation and focuses sampling near the geometry center
        (where DAGMC cells are more likely to exist) as well as uniformly.

        Parameters
        ----------
        cell_id : int
            The ID of the cell to find
        num_samples : int
            Total number of random points to sample
        fallback_extent_scale : float
            Multiplier applied to the current view size when the global
            bounding box is infinite
        center_bias : float
            Fraction of samples drawn from the center-biased region
        center_span : float
            Relative width of the center-biased region

        Returns
        -------
        numpy.ndarray or None
            The [x, y, z] coordinates of a point in the cell, or None.
        """
        lower_left, upper_right = openmc.lib.global_bounding_box()
        num_samples = max(1, int(num_samples))
        fallback_extent_scale = max(float(fallback_extent_scale), 0.5)
        center_bias = min(max(float(center_bias), 0.0), 1.0)
        center_span = min(max(float(center_span), 0.01), 1.0)

        if np.any(np.isinf(lower_left)) or np.any(np.isinf(upper_right)):
            # Use current view as reference for bounded sampling
            av = self.model.activeView
            center = np.array(av.origin, dtype=float)
            half_extent = max(av.width, av.height) * fallback_extent_scale
            lower_left = center - half_extent
            upper_right = center + half_extent

        center = (lower_left + upper_right) / 2.0
        extent = upper_right - lower_left
        av = self.model.activeView
        scan_res = max(10, int(av.cellSearchSliceResolution))
        sample_view = copy.deepcopy(av)
        sample_view.h_res = scan_res
        sample_view.v_res = scan_res

        for _ in range(num_samples):
            # Mix uniform and center-biased sampling for better coverage
            # of typical DAGMC geometries (cells clustered near center)
            if np.random.random() < center_bias:
                sample_origin = (
                    center
                    + np.random.uniform(-center_span, center_span, 3) * extent
                )
            else:
                # Uniform across full bbox
                sample_origin = np.random.uniform(lower_left, upper_right)

            sample_view.origin = list(sample_origin)

            try:
                ids_map = openmc.lib.id_map(sample_view.view_params)
            except Exception:
                continue

            location = self._getLocationFromMask(
                ids_map[:, :, 0], cell_id, sample_view, margin=2.5,
                min_fraction=0.05)
            if location is not None:
                return np.array(location["origin"])

        return None

    def _getRepresentativePixel(self, rows, cols):
        row_center = rows.mean()
        col_center = cols.mean()
        offsets = (rows - row_center) ** 2 + (cols - col_center) ** 2
        idx = np.argmin(offsets)
        return rows[idx], cols[idx]

    def _updateGeometryPanelFromActiveView(self):
        self.geometryPanel.updateOrigin()
        self.geometryPanel.updateWidth()
        self.geometryPanel.updateHeight()

    def _normalizeOrigin(self, origin):
        if hasattr(origin, 'dtype') and getattr(origin.dtype, 'names', None):
            names = origin.dtype.names
            if all(name in names for name in ('x', 'y', 'z')):
                return np.array([origin['x'], origin['y'], origin['z']],
                                dtype=float)
            return np.array([origin[name] for name in names[:3]], dtype=float)

        if all(hasattr(origin, axis) for axis in ('x', 'y', 'z')):
            return np.array([origin.x, origin.y, origin.z], dtype=float)

        return np.asarray(origin, dtype=float)

    def _locationFromRowsCols(self, rows, cols, view, h_res, v_res, margin,
                              min_fraction):
        row, col = self._getRepresentativePixel(rows, cols)
        origin = self._pixelToPlotPoint(view, row, col, h_res, v_res)

        col_span = cols.max() - cols.min() + 1
        row_span = rows.max() - rows.min() + 1
        width = (col_span / h_res) * view.width * margin
        height = (row_span / v_res) * view.height * margin
        width = max(width, view.width * min_fraction)
        height = max(height, view.height * min_fraction)

        return {"origin": origin, "width": width, "height": height}

    def _getLocationsFromMask(self, ids, domain_id, view, margin, min_fraction):
        mask = (ids == domain_id)
        if not np.any(mask):
            return []

        h_res = ids.shape[1]
        v_res = ids.shape[0]
        visited = np.zeros(mask.shape, dtype=bool)
        locations = []
        n_rows, n_cols = mask.shape

        for start_row, start_col in np.argwhere(mask):
            if visited[start_row, start_col]:
                continue

            stack = [(int(start_row), int(start_col))]
            visited[start_row, start_col] = True
            component_rows = []
            component_cols = []

            while stack:
                row, col = stack.pop()
                component_rows.append(row)
                component_cols.append(col)

                for next_row, next_col in ((row - 1, col), (row + 1, col),
                                           (row, col - 1), (row, col + 1)):
                    if (0 <= next_row < n_rows and 0 <= next_col < n_cols and
                            mask[next_row, next_col] and
                            not visited[next_row, next_col]):
                        visited[next_row, next_col] = True
                        stack.append((next_row, next_col))

            rows = np.asarray(component_rows)
            cols = np.asarray(component_cols)
            locations.append(
                self._locationFromRowsCols(rows, cols, view, h_res, v_res,
                                           margin, min_fraction))

        return locations

    def _pixelToPlotPoint(self, view, row, col, h_res, v_res):
        x_frac = ((col + 0.5) / h_res) - 0.5
        y_frac = 0.5 - ((row + 0.5) / v_res)

        origin = list(view.origin)
        if view.basis == 'xy':
            origin[0] += x_frac * view.width
            origin[1] += y_frac * view.height
        elif view.basis == 'yz':
            origin[1] += x_frac * view.width
            origin[2] += y_frac * view.height
        else:  # xz
            origin[0] += x_frac * view.width
            origin[2] += y_frac * view.height

        return origin

    def _getLocationFromMask(self, cell_ids, cell_id, view, margin,
                             min_fraction):
        mask = (cell_ids == cell_id)
        if not np.any(mask):
            return None

        rows, cols = np.where(mask)
        h_res = cell_ids.shape[1]
        v_res = cell_ids.shape[0]
        return self._locationFromRowsCols(rows, cols, view, h_res, v_res,
                                          margin, min_fraction)

    def _getValidCellId(self, title):
        """Prompt the user for a cell ID and validate it.

        Shows a custom dialog with option to navigate to the cell.

        Returns tuple (cell_id, should_navigate) or (None, False) if cancelled.
        """
        dialog = CellInputDialog(
            self, title, self.model.modelCells, self._getCellSearchSettings())
        if dialog.exec() == QDialog.Accepted:
            self._setCellSearchSettings(dialog.search_settings)
            return dialog.cell_id, dialog.should_navigate
        return None, False

    def _getCellSearchSettings(self):
        apply_cell_search_defaults(self.model.activeView)
        return {
            name: getattr(self.model.activeView, name)
            for name in CELL_SEARCH_DEFAULTS
        }

    def _setCellSearchSettings(self, search_settings):
        apply_cell_search_defaults(self.model.activeView)
        for name in CELL_SEARCH_DEFAULTS:
            setattr(self.model.activeView, name, search_settings[name])

    def highlightCellDialog(self):
        """Open dialog to highlight a specific cell."""
        cell_id, should_navigate = self._getValidCellId("Highlight Cell")
        if cell_id is None:
            return
        if should_navigate:
            self._navigateToCell(cell_id)
        self._highlightCell(cell_id)

    def isolateCellDialog(self):
        """Open dialog to isolate (show only) a specific cell."""
        cell_id, should_navigate = self._getValidCellId("Isolate Cell")
        if cell_id is None:
            return
        if should_navigate:
            self._navigateToCell(cell_id)
        self._isolateCell(cell_id)

    def _highlightCell(self, cell_id):
        """Highlight the given cell ID in the current view."""
        av = self.model.activeView

        # Switch to cell color mode if not already
        if av.colorby != 'cell':
            self.editColorBy('cell', apply=False)

        # Clear existing highlights on cells
        for cid in av.cells.default_ids():
            av.cells.set_highlight(cid, False)

        # Set the target cell as highlighted
        av.cells.set_highlight(cell_id, True)

        # Ensure highlighting is enabled
        av.highlighting = True
        self.highlightingAct.blockSignals(True)
        self.highlightingAct.setChecked(True)
        self.highlightingAct.blockSignals(False)
        self.colorDialog.updateHighlighting()

        self.applyChanges()
        self.statusBar().showMessage(
            f'Cell {cell_id} highlighted.', 5000)

    def _isolateCell(self, cell_id):
        """Isolate (show only) the given cell ID by masking all others."""
        av = self.model.activeView

        # Switch to cell color mode if not already
        if av.colorby != 'cell':
            self.editColorBy('cell', apply=False)

        # Mask all cells except the target; clear highlights
        for cid in av.cells.default_ids():
            av.cells.set_masked(cid, cid != cell_id)
            av.cells.set_highlight(cid, False)

        # Ensure masking is enabled
        av.masking = True
        self.maskingAction.blockSignals(True)
        self.maskingAction.setChecked(True)
        self.maskingAction.blockSignals(False)
        self.colorDialog.updateMasking()

        self.applyChanges()
        self.statusBar().showMessage(
            f'Cell {cell_id} isolated (all others masked).', 5000)

    def clearCellIsolation(self):
        """Clear all cell masking and highlighting set by isolation."""
        av = self.model.activeView

        # Clear all cell masks and highlights
        for cid in av.cells.default_ids():
            av.cells.set_masked(cid, False)
            av.cells.set_highlight(cid, False)

        self.colorDialog.updateMasking()
        self.colorDialog.updateHighlighting()

        self.applyChanges()
        self.statusBar().showMessage(
            'Cell isolation/highlighting cleared.', 5000)

    def toggleDockView(self):
        if self.dock.isVisible():
            self.dock.hide()
            if not self.isMaximized() and not self.dock.isFloating():
                self.resize(self.width() - self.dock.width(), self.height())
        else:
            self.dock.setVisible(True)
            if not self.isMaximized() and not self.dock.isFloating():
                self.resize(self.width() + self.dock.width(), self.height())
        self.resizePixmap()
        self.showMainWindow()

    def toggle3DView(self, checked=None):
        """Switch between the 2D slice plot and the ray-traced 3D view

        Parameters
        ----------
        checked : bool, optional
            Whether to show the 3D view. The view is toggled if not given.

        Returns
        -------
        bool
            Whether the 3D view is shown
        """
        show3d = (not self.in3D) if checked is None else bool(checked)
        if show3d and not self.viewport3d.available:
            self.statusBar().showMessage(
                capability_message(self.viewport3d.capability), 10000)
            show3d = False

        if show3d != self.in3D:
            # A QStackedWidget only resizes its current page, so the incoming
            # page gets the current size before it is shown
            rect = self.viewStack.contentsRect()
            if show3d:
                self.in3D = True
                self.viewport3d.setGeometry(rect)
                self.viewStack.setCurrentWidget(self.viewport3d)
                self.viewport3d.activate()
                self.viewport3d.setFocus()
            else:
                self.viewport3d.deactivate()
                self.in3D = False
                self.frame.setGeometry(rect)
                self.viewStack.setCurrentWidget(self.frame)
                if self._pixmapDirty:
                    self._pixmapDirty = False
                    self.plotIm.updatePixmap()
                self.resizePixmap()
                QtCore.QTimer.singleShot(0, self.resizePixmap)
            self.geometryPanel.set3DMode(self.in3D)

        self._sync3DControls()
        return self.in3D

    def _sync3DControls(self):
        """Update the menu actions and dock panel of the 3D view"""
        if not hasattr(self, 'toggle3DAction'):
            return
        available = self.viewport3d.available
        self.toggle3DAction.setChecked(self.in3D)
        self.toggle3DAction.setEnabled(available)
        if not available:
            message = capability_message(self.viewport3d.capability)
            self.toggle3DAction.setToolTip(message)
            self.toggle3DAction.setStatusTip(message)
        self.fit3DAction.setEnabled(available)
        self.reset3DCameraAction.setEnabled(available)
        if hasattr(self, 'view3DPanel'):
            self.view3DPanel.updateMode(self.in3D)

    def _run3D(self, operation):
        """Show the 3D view and apply an operation of the viewport"""
        if self.toggle3DView(True):
            operation()

    def showPointIn2D(self, point, width=None):
        """Center the 2D view on a point

        Parameters
        ----------
        point : iterable of float
            Point in [cm] that becomes the origin of the 2D view
        width : float, optional
            Size in [cm] of the shorter side of the view. The aspect ratio of
            the view is kept. The zoom is unchanged if not given.
        """
        self.toggle3DView(False)
        av = self.model.activeView
        av.origin = [float(x) for x in np.reshape(point, -1)[:3]]
        if width is not None and math.isfinite(width) and width > 0.0:
            ratio = av.width / max(av.height, 1e-12)
            if ratio >= 1.0:
                av.height = float(width)
                av.width = float(width) * ratio
            else:
                av.width = float(width)
                av.height = float(width) / ratio
        self._updateGeometryPanelFromActiveView()
        self.applyChanges()

    def editZoomAct(self):
        percent, ok = QInputDialog.getInt(self, "Edit Zoom", "Zoom Percent:",
                                          self.geometryPanel.zoomBox.value(), 25, 2000)
        if ok:
            self.geometryPanel.zoomBox.setValue(percent)

    def editZoom(self, value):
        self.zoom = value
        self.resizePixmap()
        self.geometryPanel.zoomBox.setValue(value)

    def showMainWindow(self):
        self.raise_()
        self.activateWindow()

    def showColorDialog(self):
        self.colorDialog.show()
        self.colorDialog.raise_()
        self.colorDialog.activateWindow()

    def showExportDialog(self):
        self.exportDataDialog.show()
        self.exportDataDialog.raise_()
        self.exportDataDialog.activateWindow()

    # Dock methods:

    def editSingleOrigin(self, value, dimension):
        self.model.activeView.origin[dimension] = value

    def editPlotAlpha(self, value):
        self.model.activeView.domainAlpha = value

    def editPlotVisibility(self, value):
        self.model.activeView.domainVisible = bool(value)

    def toggleOutlinesCell(self, value, apply=False):
        self.model.activeView.outlinesCell = bool(value)
        self.geometryPanel.updateOutlines()

        if apply:
            self.applyChanges()

    def toggleOutlinesMat(self, value, apply=False):
        self.model.activeView.outlinesMat = bool(value)
        self.geometryPanel.updateOutlines()

        if apply:
            self.applyChanges()

    def editWidth(self, value):
        self.model.activeView.width = value
        self.onRatioChange()
        self.geometryPanel.updateWidth()

    def editHeight(self, value):
        self.model.activeView.height = value
        self.onRatioChange()
        self.geometryPanel.updateHeight()

    def toggleAspectLock(self, state):
        self.model.activeView.aspectLock = bool(state)
        self.onRatioChange()
        self.geometryPanel.updateAspectLock()

    def editVRes(self, value):
        self.model.activeView.v_res = value
        self.geometryPanel.updateVRes()

    def editHRes(self, value):
        self.model.activeView.h_res = value
        self.onRatioChange()
        self.geometryPanel.updateHRes()

    # Color dialog methods:

    def editMaskingColor(self):
        current_color = self.model.activeView.maskBackground
        dlg = QColorDialog(self)

        dlg.setCurrentColor(QtGui.QColor.fromRgb(*current_color))
        if dlg.exec():
            new_color = dlg.currentColor().getRgb()[:3]
            self.model.activeView.maskBackground = new_color
            self.colorDialog.updateMaskingColor()

    def editHighlightColor(self):
        current_color = self.model.activeView.highlightBackground
        dlg = QColorDialog(self)

        dlg.setCurrentColor(QtGui.QColor.fromRgb(*current_color))
        if dlg.exec():
            new_color = dlg.currentColor().getRgb()[:3]
            self.model.activeView.highlightBackground = new_color
            self.colorDialog.updateHighlightColor()

    def editAlpha(self, value):
        self.model.activeView.highlightAlpha = value

    def editSeed(self, value):
        self.model.activeView.highlightSeed = value

    def editOverlapColor(self, apply=False):
        current_color = self.model.activeView.overlap_color
        dlg = QColorDialog(self)
        dlg.setCurrentColor(QtGui.QColor.fromRgb(*current_color))
        if dlg.exec():
            new_color = dlg.currentColor().getRgb()[:3]
            self.model.activeView.overlap_color = new_color
            self.colorDialog.updateOverlapColor()

        if apply:
            self.applyChanges()

    def editBackgroundColor(self, apply=False):
        current_color = self.model.activeView.domainBackground
        dlg = QColorDialog(self)

        dlg.setCurrentColor(QtGui.QColor.fromRgb(*current_color))
        if dlg.exec():
            new_color = dlg.currentColor().getRgb()[:3]
            self.model.activeView.domainBackground = new_color
            self.colorDialog.updateBackgroundColor()

        if apply:
            self.applyChanges()

    def resetColors(self):
        self.model.resetColors()
        self.colorDialog.updateDialogValues()
        self.applyChanges()

    # Tally dock methods

    def editSelectedTally(self, event):
        av = self.model.activeView

        if event is None or event == "None" or event == "":
            av.selectedTally = None
        else:
            av.selectedTally = int(event.split()[1])
        self.tallyPanel.selectTally(event)

    def editTallyValue(self, event):
        av = self.model.activeView
        av.tallyValue = event

    def toggleTallyVisibility(self, state, apply=False):
        av = self.model.activeView
        av.tallyDataVisible = bool(state)
        if apply:
            self.applyChanges()

    def toggleTallyLogScale(self, state, apply=False):
        av = self.model.activeView
        av.tallyDataLogScale = bool(state)
        if apply:
            self.applyChanges()

    def toggleTallyMaskZero(self, state):
        av = self.model.activeView
        av.tallyMaskZeroValues = bool(state)

    def toggleTallyVolumeNorm(self, state):
        av = self.model.activeView
        av.tallyVolumeNorm = bool(state)

    def editTallyAlpha(self, value, apply=False):
        av = self.model.activeView
        av.tallyDataAlpha = value
        if apply:
            self.applyChanges()

    def toggleTallyContours(self, state):
        av = self.model.activeView
        av.tallyContours = bool(state)

    def editTallyContourLevels(self, value):
        av = self.model.activeView
        av.tallyContourLevels = value

    def toggleTallyDataIndicator(self, state, apply=False):
        av = self.model.activeView
        av.tallyDataIndicator = bool(state)
        if apply:
            self.applyChanges()

    def toggleTallyDataClip(self, state):
        av = self.model.activeView
        av.clipTallyData = bool(state)

    def setTallyMinMaxType(self, index, apply=False):
        """Set the min/max type for tally data.

        Parameters
        ----------
        index : int
            Index of the selected option: 0='full', 1='visible', 2='custom'
        apply : bool
            Whether to apply changes immediately
        """
        av = self.model.activeView
        type_map = {0: 'full', 1: 'visible', 2: 'custom'}
        new_type = type_map.get(index, 'full')
        av.tallyDataMinMaxType = new_type

        # Immediately update visibility of min/max fields based on selection
        show_custom = (new_type == 'custom')
        form = self.tallyPanel.tallyColorForm
        form.minLabel.setVisible(show_custom)
        form.minBox.setVisible(show_custom)
        form.maxLabel.setVisible(show_custom)
        form.maxBox.setVisible(show_custom)

        if apply:
            self.applyChanges()

    def editTallyDataMin(self, value, apply=False):
        av = self.model.activeView
        av.tallyDataMin = value
        if apply:
            self.applyChanges()

    def editTallyDataMax(self, value, apply=False):
        av = self.model.activeView
        av.tallyDataMax = value
        if apply:
            self.applyChanges()

    def editTallyDataColormap(self, cmap, apply=False):
        av = self.model.activeView
        av.tallyDataColormap = cmap
        if apply:
            self.applyChanges()

    def toggleReverseCmap(self, state):
        av = self.model.activeView
        av.tallyDataReverseCmap = bool(state)

    def updateTallyMinMax(self):
        self.tallyPanel.updateMinMax()

    # Plot image methods
    def editPlotOrigin(self, xOr, yOr, zOr=None, apply=False):
        if zOr is not None:
            self.model.activeView.origin = [xOr, yOr, zOr]
        else:
            origin = [None, None, None]
            origin[self.xBasis] = xOr
            origin[self.yBasis] = yOr
            origin[self.zBasis] = self.model.activeView.origin[self.zBasis]
            self.model.activeView.origin = origin

        self.geometryPanel.updateOrigin()

        if apply:
            self.applyChanges()

    def revertDockControls(self):
        self.geometryPanel.revertToCurrent()

    def editDomainColor(self, kind, id):
        if kind == 'Cell':
            domain = self.model.activeView.cells
        else:
            domain = self.model.activeView.materials

        current_color = domain[id].color
        dlg = QColorDialog(self)

        if isinstance(current_color, tuple):
            dlg.setCurrentColor(QtGui.QColor.fromRgb(*current_color))
        elif isinstance(current_color, str):
            current_color = openmc.plots._SVG_COLORS[current_color]
            dlg.setCurrentColor(QtGui.QColor.fromRgb(*current_color))
        if dlg.exec():
            new_color = dlg.currentColor().getRgb()[:3]
            domain.set_color(id, new_color)

        self.applyChanges()

    def toggleDomainMask(self, state, kind, id):
        if kind == 'Cell':
            domain = self.model.activeView.cells
        else:
            domain = self.model.activeView.materials

        domain.set_masked(id, bool(state))
        self.applyChanges()

    def toggleDomainHighlight(self, state, kind, id):
        if kind == 'Cell':
            domain = self.model.activeView.cells
        else:
            domain = self.model.activeView.materials

        domain.set_highlight(id, bool(state))
        self.applyChanges()

    # Helper methods:

    def restoreWindowSettings(self):
        settings = QtCore.QSettings()

        self.resize(settings.value("mainWindow/Size",
                                   QtCore.QSize(1200, 800)))
        self.move(settings.value("mainWindow/Position",
                                 QtCore.QPoint(100, 100)))
        self.restoreState(settings.value("mainWindow/State"))

        self.colorDialog.resize(settings.value("colorDialog/Size",
                                               QtCore.QSize(400, 500)))
        self.colorDialog.move(settings.value("colorDialog/Position",
                                             QtCore.QPoint(600, 200)))
        is_visible = settings.value("colorDialog/Visible", 0)
        # some versions of PySide will return None rather than the default value
        if is_visible is None:
            is_visible = False
        else:
            is_visible = bool(int(is_visible))

        self.colorDialog.setVisible(is_visible)

    def resetModels(self):
        self.cellsModel = DomainTableModel(self.model.activeView.cells)
        self.materialsModel = DomainTableModel(self.model.activeView.materials)
        self.cellsModel.beginResetModel()
        self.cellsModel.endResetModel()
        self.materialsModel.beginResetModel()
        self.materialsModel.endResetModel()
        self.colorDialog.updateDomainTabs()

    def showCurrentView(self):
        self.updateScale()
        self.updateRelativeBases()
        self.plotIm.updatePixmap()
        self._pixmapDirty = False

        # Colors, opacities and visibility of the domains may have changed
        if hasattr(self, 'viewport3d'):
            self.viewport3d.domainStylesChanged()
            self.view3DPanel.update()

        if self.model.previousViews:
            self.undoAction.setDisabled(False)
        if self.model.subsequentViews:
            self.redoAction.setDisabled(False)
        else:
            self.redoAction.setDisabled(True)

        self.adjustWindow()

    def updateScale(self):
        cv = self.model.currentView
        self.scale = (cv.h_res / cv.width,
                      cv.v_res / cv.height)

    def updateRelativeBases(self):
        cv = self.model.currentView
        self.xBasis = 0 if cv.basis[0] == 'x' else 1
        self.yBasis = 1 if cv.basis[1] == 'y' else 2
        self.zBasis = 3 - (self.xBasis + self.yBasis)

    def adjustWindow(self):
        self.setMaximumSize(self.screen.width(), self.screen.height())

    def onRatioChange(self):
        av = self.model.activeView
        if av.aspectLock:
            ratio = av.width / max(av.height, .001)
            av.v_res = int(av.h_res / ratio)
            self.geometryPanel.updateVRes()

    def showCoords(self, xPlotPos, yPlotPos):
        cv = self.model.currentView
        if cv.basis == 'xy':
            coords = ("({}, {}, {})".format(round(xPlotPos, 2),
                                            round(yPlotPos, 2),
                                            round(cv.origin[2], 2)))
        elif cv.basis == 'xz':
            coords = ("({}, {}, {})".format(round(xPlotPos, 2),
                                            round(cv.origin[1], 2),
                                            round(yPlotPos, 2)))
        else:
            coords = ("({}, {}, {})".format(round(cv.origin[0], 2),
                                            round(xPlotPos, 2),
                                            round(yPlotPos, 2)))
        self.coord_label.setText('{}'.format(coords))

    def resizePixmap(self):
        self.plotIm._resize()
        self.plotIm.adjustSize()

    def moveEvent(self, event):
        self.adjustWindow()

    def resizeEvent(self, event):
        self.plotIm._resize()
        self.adjustWindow()
        self.updateScale()
        if self.shortcutOverlay.isVisible():
            self.shortcutOverlay.resize(self.width(), self.height())

    def closeEvent(self, event):
        if self.plot_manager is not None:
            self.plot_manager.wait_for_idle(timeout_ms=250)
            self.plot_manager.shutdown()
        settings = QtCore.QSettings()
        settings.setValue("mainWindow/Size", self.size())
        settings.setValue("mainWindow/Position", self.pos())
        settings.setValue("mainWindow/State", self.saveState())

        settings.setValue("colorDialog/Size", self.colorDialog.size())
        settings.setValue("colorDialog/Position", self.colorDialog.pos())
        visible = int(self.colorDialog.isVisible())
        settings.setValue("colorDialog/Visible", visible)

        # Stop the background threads that use openmc.lib before finalizing
        if hasattr(self, 'particlePanel'):
            self.particlePanel.shutdown()
        if hasattr(self, 'viewport3d'):
            self.viewport3d.shutdown()

        with OPENMC_LIB_LOCK:
            openmc.lib.finalize()
            bump_lib_generation()

        self.saveSettings()

    def requestPlotUpdate(self, view=None):
        if self.model is None:
            return
        if view is None:
            view = self.model.activeView
        view_snapshot = copy.deepcopy(view)
        if self.model.can_reuse_maps(view_snapshot):
            view_params = self.model.view_params_payload(view_snapshot)
            self.plot_manager.set_latest_view_params(view_params)
            self.plot_manager.clear_pending()
            self.model.makePlot(view_snapshot, self.model.ids_map, self.model.properties)
            self.resetModels()
            self.showCurrentView()
            if not self.plot_manager.is_busy:
                self._on_plot_idle()
            return
        view_params = self.model.view_params_payload(view_snapshot)
        self.plot_manager.enqueue(view_snapshot, view_params)

    def waitForPlotIdle(self, timeout_ms=None):
        if self.plot_manager is not None:
            return self.plot_manager.wait_for_idle(timeout_ms)
        return True

    def _on_plot_started(self):
        self.plotIm.showUpdatingOverlay("Generating Plot...")

    def _on_plot_queued(self):
        self.plotIm.showUpdatingOverlay("Generating Plot... (update queued)")

    def _on_plot_finished(self, view_snapshot, view_params, ids_map, properties):
        if view_params != self.plot_manager.latest_view_params:
            return
        self.model.makePlot(view_snapshot, ids_map, properties)
        self.resetModels()
        self.showCurrentView()

    def _on_plot_error(self, error_msg):
        msg_box = QMessageBox()
        msg_box.setText(f"Failed to generate plot:\n\n{error_msg}")
        msg_box.setIcon(QMessageBox.Warning)
        msg_box.setStandardButtons(QMessageBox.Ok)
        msg_box.exec()

    def _on_plot_idle(self):
        self.plotIm.hideUpdatingOverlay()

    def saveSettings(self):
        if self.model.statepoint:
            self.model.statepoint.close()

        # get hashes for material.xml and geometry.xml at close
        mat_xml_hash, geom_xml_hash = hash_model(self.model_path)

        pickle_data = {
            'version': self.model.version,
            'currentView': self.model.currentView,
            'statepoint': self.model.statepoint,
            'mat_xml_hash': mat_xml_hash,
            'geom_xml_hash': geom_xml_hash,
            'view3d': self.model.view3d.to_dict(),
            'particles': dict(self.model.particleOptions)
        }
        if self.model_path.is_file():
            settings_pkl = self.model_path.with_name('plot_settings.pkl')
        else:
            settings_pkl = self.model_path / 'plot_settings.pkl'
        with settings_pkl.open('wb') as file:
            pickle.dump(pickle_data, file)

    def exportTallyData(self):
        # show export tool dialog
        self.showExportDialog()

    def viewMaterialProps(self, id):
        """Display material properties in a scrollable dialog."""
        mat = openmc.lib.materials[id]
        if mat.name:
            title = f"Material {id} ({mat.name}) Properties"
        else:
            title = f"Material {id} Properties"

        msg_str = f"{title}\n\n"

        # get density and temperature
        dens_g = mat.get_density(units='g/cm3')
        dens_a = mat.get_density(units='atom/b-cm')
        msg_str += f"Density: {dens_g:.3f} g/cm3 ({dens_a:.3e} atom/b-cm)\n"
        msg_str += f"Temperature: {mat.temperature} K\n\n"

        # get nuclides and their densities
        msg_str += "Nuclide densities [atom/b-cm]:\n"
        for nuc, dens in zip(mat.nuclides, mat.densities):
            msg_str += f'{nuc}: {dens:5.3e}\n'

        if self.materialPropsDialog is None:
            dialog = QDialog(self)
            dialog.setModal(False)
            dialog.setMinimumSize(560, 420)

            layout = QVBoxLayout(dialog)
            text = QPlainTextEdit(dialog)
            text.setReadOnly(True)
            text.setLineWrapMode(QPlainTextEdit.NoWrap)
            layout.addWidget(text)

            buttons = QDialogButtonBox(QDialogButtonBox.Close, parent=dialog)
            buttons.rejected.connect(dialog.close)
            buttons.accepted.connect(dialog.close)
            layout.addWidget(buttons)

            self.materialPropsDialog = dialog
            self.materialPropsText = text

        self.materialPropsDialog.setWindowTitle(title)
        self.materialPropsText.setPlainText(msg_str)
        self.materialPropsText.moveCursor(QtGui.QTextCursor.Start)
        self.materialPropsDialog.show()
        self.materialPropsDialog.raise_()
        self.materialPropsDialog.activateWindow()
