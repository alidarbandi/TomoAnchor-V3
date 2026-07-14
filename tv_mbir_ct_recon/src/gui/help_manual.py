from __future__ import annotations

from .qt_compat import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextBrowser,
    QTextCursor,
    QVBoxLayout,
    QWidget,
)


class HelpManualWidget(QWidget):
    """Searchable in-app user manual."""

    def __init__(self) -> None:
        super().__init__()
        self._last_query = ""

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search help")
        self.search_button = QPushButton("Search")
        self.search_status = QLabel("Type a keyword and press Search. Press Search again for the next match.")
        self.search_status.setWordWrap(True)

        search_row = QHBoxLayout()
        search_row.addWidget(QLabel("Keyword"))
        search_row.addWidget(self.search_edit, 1)
        search_row.addWidget(self.search_button)

        self.manual = QTextBrowser()
        self.manual.setReadOnly(True)
        self.manual.setOpenExternalLinks(False)
        self.manual.setHtml(HELP_HTML)

        layout = QVBoxLayout(self)
        layout.addLayout(search_row)
        layout.addWidget(self.search_status)
        layout.addWidget(self.manual, 1)

        self.search_button.clicked.connect(self.search_next)
        self.search_edit.returnPressed.connect(self.search_next)

    def search_next(self) -> None:
        query = self.search_edit.text().strip()
        if not query:
            self.search_status.setText("Enter a keyword to search the manual.")
            return
        if query != self._last_query:
            self.manual.moveCursor(QTextCursor.Start)
            self._last_query = query
        if self.manual.find(query):
            self.search_status.setText(f"Showing next match for: {query}")
            return
        self.manual.moveCursor(QTextCursor.Start)
        if self.manual.find(query):
            self.search_status.setText(f"Wrapped to first match for: {query}")
        else:
            self.search_status.setText(f"No matches found for: {query}")


HELP_HTML = r"""
<!DOCTYPE html>
<html>
<head>
<style>
body {
  color: #F4F8FF;
  background-color: #273A59;
  font-family: Segoe UI, Arial, sans-serif;
  font-size: 10pt;
  line-height: 1.45;
}
h1 {
  font-size: 23pt;
  margin: 0 0 8px 0;
  color: #FFFFFF;
}
h2 {
  font-size: 17pt;
  margin-top: 28px;
  padding-bottom: 4px;
  border-bottom: 1px solid #8EAEE0;
  color: #FFFFFF;
}
h3 {
  font-size: 13pt;
  margin-top: 20px;
  color: #DDE8F7;
}
h4 {
  font-size: 11pt;
  margin-top: 14px;
  color: #FFFFFF;
}
p, li {
  margin-top: 5px;
  margin-bottom: 5px;
}
a {
  color: #A8C7F7;
}
table {
  border-collapse: collapse;
  margin: 8px 0 16px 0;
  width: 100%;
}
th {
  background-color: #354F75;
  color: #FFFFFF;
  border: 1px solid #8EAEE0;
  padding: 6px;
}
td {
  background-color: #1F2F49;
  color: #F4F8FF;
  border: 1px solid #5F78A0;
  padding: 6px;
  vertical-align: top;
}
.note {
  background-color: #1F2F49;
  border: 1px solid #8EAEE0;
  padding: 9px;
  margin: 10px 0;
}
.warn {
  background-color: #3A3148;
  border: 1px solid #FFCC80;
  padding: 9px;
  margin: 10px 0;
}
pre {
  background-color: #1F2F49;
  color: #DDE8F7;
  border: 1px solid #5F78A0;
  padding: 9px;
  white-space: pre-wrap;
}
code {
  color: #DDE8F7;
}
</style>
</head>
<body>
<h1 id="top">TomoAnchor User Manual</h1>
<p>
This help tab is the working manual for TomoAnchor, a Zeiss Versa cone-beam CT reconstruction application.
It explains the full workflow, every selectable GUI field and button, the right-side tabs, the solver and memory choices,
the new fast anchor-guided workflow, the warning dialogs, convergence graphs, troubleshooting, and frequently asked questions.
</p>

<div class="note">
Suggested starting point for most data: use flat correction, use dark correction if you have dark images, keep Negative log on,
keep Clip transmission on, keep Set negative attenuation to zero on, validate metadata before changing geometry, run FDK first,
then run MBIR with Solver set to <code>pdhg_gpu_resident</code> for the default resident workflow. If you need exact TIGRE
<code>Ax</code> plus matched <code>Atb</code> physics with explicit z-sharding, select <code>tigre_zsharded_admm_gmres</code>,
keep the V3 controls on <code>auto</code> first, and read the V3 preflight report before starting. Use <code>auto</code> when you
want the original memory-adaptive single-volume solver stack instead of the dedicated V3 path.
For sparse or low-exposure scans with a separate high-exposure anchor set, use the Fast anchor-guided reconstruction panel:
start with Run Fast, 5 MBIR-lite sweeps, lowres FDK factor 2, tune anchors 6, QC anchors 6, and keep QC anchors held out.
</div>

<h2 id="contents">Contents</h2>
<ul>
  <li><a href="#workflow">Recommended workflow</a></li>
  <li><a href="#left-panel">Left-side control panel</a></li>
  <li><a href="#fast-recon">Fast anchor-guided reconstruction</a></li>
  <li><a href="#make-prior-guide">Make Prior guide</a></li>
  <li><a href="#tabs">Right-side tabs</a></li>
  <li><a href="#solvers">Solver selection guide</a></li>
  <li><a href="#tigre-zsharded-admm-gmres">TIGRE z-sharded ADMM-GMRES workflow</a></li>
  <li><a href="#gpu-resident-pdhg">GPU-resident PDHG workflow</a></li>
  <li><a href="#memory">Memory mode guide</a></li>
  <li><a href="#warnings">Run warnings and how to respond</a></li>
  <li><a href="#convergence">Metrics and convergence</a></li>
  <li><a href="#tutorial">Full tutorial</a></li>
  <li><a href="#fast-tutorial">Fast anchor-guided tutorial</a></li>
  <li><a href="#yaml">Advanced YAML-only options</a></li>
  <li><a href="#troubleshooting">Troubleshooting</a></li>
  <li><a href="#faq">FAQ</a></li>
</ul>

<h2 id="workflow">Recommended Workflow</h2>
<pre>
Load folders and metadata
        |
        v
Load Metadata CSV -> Validate Metadata -> inspect Validation tab
        |
        v
Preview raw projection -> preprocess preview -> inspect corrected images
        |
        v
Check geometry, flips, transpose, center and drift alignment
        |
        v
Run FDK -> inspect Tomogram View
        |
        v
Run MBIR -> watch Progress, Metrics, Device Monitor, MBIR Preview
        |
        v
Inspect final volume, saved outputs, diagnostics, config, and plots
</pre>
<p>
FDK is the practical first reconstruction: it confirms metadata, geometry, center alignment, orientation, and GPU availability.
MBIR should be run after FDK looks physically plausible.
</p>
<h3 id="fast-workflow-summary">Fast Workflow for Anchor Data</h3>
<pre>
Main sparse/low-exposure dataset
        +
Separate high-exposure anchor dataset
        |
        v
Run Fast
        |
        v
Main preprocessing + anchor preprocessing
        |
        v
Anchor split: recon anchors + tune anchors + held-out QC anchors
        |
        v
FDK filter sweep scored on tune anchors
        |
        v
Training-free weak TV prior and confidence map
        |
        v
Prior-anchored MBIR-lite using main data and allowed anchors
        |
        v
QC report with held-out anchor residuals
</pre>
<p>
Use the fast workflow when the main scan is sparse, noisy, or low exposure, and you also acquired a smaller number of
high-SNR anchor projections. The anchor projections are not treated as training data. They are measured views used for
filter selection, prior sanity checks, statistical weighting, and independent QC.
</p>

<h2 id="left-panel">Left-Side Control Panel</h2>
<p>The left panel contains all inputs that control loading, preprocessing, geometry, alignment, initialization, MBIR, GPU use, and run control.</p>

<h3 id="dataset-input">Dataset Input</h3>
<table>
<tr><th>Field or button</th><th>What it does</th><th>Typical use</th></tr>
<tr>
<td>Projection folder</td>
<td>Folder containing the raw projection TIFF images. Filenames are matched against the metadata CSV filename column.</td>
<td>Required. Choose the folder with the scan projections.</td>
</tr>
<tr>
<td>Flat/reference folder</td>
<td>Folder containing flat-field/reference images. The app averages them and uses them as the incident-beam reference.</td>
<td>Required when Use flat correction is on. Recommended on by default for normal CT.</td>
</tr>
<tr>
<td>Dark folder</td>
<td>Folder containing dark-current images. If provided and Use dark correction is on, the average dark image is subtracted from projections and flats.</td>
<td>Use when your acquisition includes dark images. If the folder is blank, the app logs that no dark field is used.</td>
</tr>
<tr>
<td>Metadata CSV</td>
<td>Path to the metadata CSV, or a folder containing one. If a folder is selected, the app prefers projection_geometry.csv, then the first CSV it finds.</td>
<td>Required. This CSV supplies filenames, angles, and optionally drift shifts.</td>
</tr>
<tr>
<td>Output folder</td>
<td>Parent folder for reconstruction run folders. Each run writes a timestamped output folder with config, logs, diagnostics, FDK and/or MBIR outputs.</td>
<td>Required before running preprocessing, FDK, or MBIR from the pipeline.</td>
</tr>
<tr>
<td>Browse buttons</td>
<td>Open a folder or file chooser for the adjacent path field.</td>
<td>Use these to avoid path typos.</td>
</tr>
</table>

<h3 id="metadata">Metadata</h3>
<table>
<tr><th>Field or button</th><th>What it does</th><th>Guidance</th></tr>
<tr>
<td>Filename column</td>
<td>CSV column that contains projection TIFF filenames. The app auto-guesses common names such as tiff_file, filename, file, image, projection, or output_name.</td>
<td>Must point to the actual projection filename column. Relative filenames are resolved under Projection folder.</td>
</tr>
<tr>
<td>Angle column deg</td>
<td>CSV column containing projection angle values in degrees.</td>
<td>Required unless a valid radian column is selected. The degree column is also used for display and validation.</td>
</tr>
<tr>
<td>Angle column rad</td>
<td>Optional CSV column containing projection angles in radians. If selected and valid, it is used as the actual reconstruction angle source.</td>
<td>Use if your metadata has trusted radian angles. Otherwise leave at "No radian column / use degrees".</td>
</tr>
<tr>
<td>X shift column</td>
<td>Optional per-projection horizontal drift shift in pixels.</td>
<td>Select if the metadata contains measured x drift. Required for drift correction/export.</td>
</tr>
<tr>
<td>Y shift column</td>
<td>Optional per-projection vertical drift shift in pixels.</td>
<td>Select if the metadata contains measured y drift. Required for drift correction/export.</td>
</tr>
<tr>
<td>Remove duplicate 0/360 endpoint</td>
<td>When the first and last angles are the same physical view, this removes the final row after validation.</td>
<td>Recommended on by default. Many CT scans include both 0 and 360 degrees; keeping both overweights one view.</td>
</tr>
<tr>
<td>Reverse angle order</td>
<td>Reverses the validated filename/angle pairs.</td>
<td>Use only when the scan order is physically reversed relative to what TIGRE expects. If FDK looks mirrored or inconsistent, test this along with angle sign.</td>
</tr>
<tr>
<td>Load Metadata CSV</td>
<td>Reads the CSV, fills the column selectors, and logs row/column information.</td>
<td>First metadata action after selecting paths.</td>
</tr>
<tr>
<td>Choose Metadata Folder</td>
<td>Lets you select a folder and then loads a CSV from that folder.</td>
<td>Useful for Zeiss metadata folders where projection_geometry.csv is inside a metadata directory.</td>
</tr>
<tr>
<td>Projection preview index</td>
<td>Selects which projection is displayed when previewing raw or preprocessed images.</td>
<td>After validation the range is set to the number of validated projections.</td>
</tr>
<tr>
<td>Validate Metadata</td>
<td>Checks required columns, converts angles, verifies projection files exist, detects duplicate endpoints, fills detector rows/columns from the first image, and populates the Validation tab.</td>
<td>Run this before preprocessing, alignment, FDK, or MBIR. If validation fails, fix paths or column selections first.</td>
</tr>
<tr>
<td>Preview Raw Projection</td>
<td>Loads the selected projection with current binning/crop and displays it in the Preview tab.</td>
<td>Use before preprocessing to check that the image loads and orientation/crop choices make sense.</td>
</tr>
</table>

<h3 id="preprocessing">Preprocessing</h3>
<p>
Preprocessing converts raw intensity images into attenuation line integrals suitable for FDK and MBIR.
</p>
<pre>
Raw I, flat F, dark D
        |
        v
Transmission = (I - D) / max(F - D, epsilon)
        |
        v
Attenuation b = -log(Transmission)
</pre>
<table>
<tr><th>Field or button</th><th>What it does</th><th>Guidance</th></tr>
<tr>
<td>Use flat correction</td>
<td>Divides each projection by the averaged flat/reference image. With dark correction, it uses (I-D)/(F-D).</td>
<td>Recommended on by default. Turn off only for already corrected projection data.</td>
</tr>
<tr>
<td>Use dark correction if folder exists</td>
<td>Subtracts the averaged dark image from raw and flat images if a dark folder is supplied.</td>
<td>Recommended on when dark images exist. Leaving it on with a blank dark folder is safe; the app logs that no dark field was used.</td>
</tr>
<tr>
<td>Negative log</td>
<td>Converts transmission to attenuation using b = -log(transmission). This creates line-integral data for CT reconstruction.</td>
<td>It should be on by default for normal absorption CT. Turn it off only if the input stack is already attenuation/log data; the current GUI workflow expects attenuation for FDK/MBIR.</td>
</tr>
<tr>
<td>Epsilon</td>
<td>Small positive floor used to avoid division by zero and log(0).</td>
<td>Default 1e-6 is a good start. Increase only if dead pixels or zero flats cause extreme values; too large can bias attenuation low.</td>
</tr>
<tr>
<td>Clip transmission</td>
<td>Limits corrected transmission to the min/max range before the log transform.</td>
<td>Recommended on. It prevents zeros, hot pixels, or noisy flat correction from creating huge attenuation spikes.</td>
</tr>
<tr>
<td>Transmission min</td>
<td>Lower transmission bound used when Clip transmission is on.</td>
<td>Default 1e-6. Higher values reduce extreme attenuation but can suppress real high-absorption features.</td>
</tr>
<tr>
<td>Transmission max</td>
<td>Upper transmission bound used when Clip transmission is on and as the max log input in the config.</td>
<td>Default 2.0 allows mild transmission greater than 1 from noise or flat mismatch. Lower it if negative attenuation artifacts dominate.</td>
</tr>
<tr>
<td>Set negative attenuation to zero</td>
<td>After -log, any attenuation below zero is clamped to zero.</td>
<td>Recommended on for standard absorption CT. Negative values usually mean noise, overcorrection, or bright-field mismatch.</td>
</tr>
<tr>
<td>Binning Y</td>
<td>Detector-row binning during image loading. A value of 2 averages 2 rows into 1.</td>
<td>Use for faster tests or lower-memory reconstructions. It reduces detector resolution before crop and reconstruction.</td>
</tr>
<tr>
<td>Binning X</td>
<td>Detector-column binning during image loading.</td>
<td>Same guidance as Binning Y. Keep X and Y equal unless you intentionally want anisotropic detector sampling.</td>
</tr>
<tr>
<td>Crop top, bottom, left, right</td>
<td>Pixels removed after binning from each projection edge.</td>
<td>Use to remove borders, detector artifacts, or reduce field of view. Remember that cropping changes detector rows/columns after validation.</td>
</tr>
<tr>
<td>Flip horizontal</td>
<td>Mirrors projections left-right before flat correction output is used.</td>
<td>Use when FDK orientation is horizontally mirrored or the center/drift sign appears reversed.</td>
</tr>
<tr>
<td>Flip vertical</td>
<td>Mirrors projections top-bottom.</td>
<td>Use when reconstructed z orientation or projection view is vertically flipped.</td>
</tr>
<tr>
<td>Transpose attenuation for TIGRE</td>
<td>Sends TIGRE projection input as [angles, columns, rows] instead of [angles, rows, columns].</td>
<td>Use only if FDK geometry appears transposed or rows/columns are swapped. Validate with a small FDK first.</td>
</tr>
<tr>
<td>Preview image</td>
<td>Selects what image type Preview Selected Image will show: Raw projection, Averaged flat field, Flat-field corrected projection, or Attenuation projection.</td>
<td>Use these views to diagnose flat-field correction and log conversion before reconstructing.</td>
</tr>
<tr>
<td>Compute Preprocessed Preview Stack</td>
<td>Runs preprocessing for the validated scan and stores raw, flat, transmission, and attenuation previews in memory.</td>
<td>Do this before center search or detailed preview checks. It is also a good low-risk test of data loading.</td>
</tr>
<tr>
<td>Preview Selected Image</td>
<td>Displays the selected Preview image type at the Projection preview index.</td>
<td>Use repeatedly while changing preview index, levels, flips, crop, or binning.</td>
</tr>
</table>

<h3 id="image-display">Image Display</h3>
<table>
<tr><th>Control</th><th>What it does</th><th>Guidance</th></tr>
<tr>
<td>Histogram level widget</td>
<td>Shows the intensity histogram for the active image. Drag the low and high markers to change display contrast. Turn on Log histogram when you want to inspect low-count tails more clearly.</td>
<td>This affects viewing only; it does not change reconstruction data. The log/linear histogram choice stays active until you change it back.</td>
</tr>
<tr>
<td>Auto 1-99%</td>
<td>Sets display limits to the 1st and 99th percentile of the active image or volume.</td>
<td>Best default for inspecting projections and volumes without being dominated by outliers.</td>
</tr>
<tr>
<td>Full Range</td>
<td>Sets display limits to the full finite min/max range.</td>
<td>Use to check if extreme outliers are present.</td>
</tr>
<tr>
<td>Zoom In, Zoom Out, Fit</td>
<td>Changes the displayed image zoom. Fit resets to the full image.</td>
<td>Viewing only. The zoom label reports the active image zoom percentage.</td>
</tr>
</table>

<h3 id="geometry">Geometry</h3>
<p>
Geometry tells TIGRE how the cone-beam scan was acquired. Incorrect geometry is the most common cause of blurry,
stretched, doubled, or displaced reconstructions.
</p>
<table>
<tr><th>Field</th><th>What it does</th><th>Guidance</th></tr>
<tr>
<td>DSD mm</td>
<td>Source-to-detector distance in millimeters.</td>
<td>Required. Must be larger than DSO.</td>
</tr>
<tr>
<td>DSO mm</td>
<td>Source-to-object/rotation-center distance in millimeters.</td>
<td>Required. Used with DSD and effective pixel size to compute detector pixel size at the detector.</td>
</tr>
<tr>
<td>Effective pixel um</td>
<td>Effective object-space pixel size in micrometers. The app converts it to detector pixel size using DSD/DSO.</td>
<td>Use the Zeiss effective pixel size for the scan. It should match the voxel size if reconstructing at native sampling.</td>
</tr>
<tr>
<td>Voxel z mm, Voxel y mm, Voxel x mm</td>
<td>Voxel spacing of the reconstruction grid in millimeters.</td>
<td>Often set to effective_pixel_um / 1000 for isotropic voxels. Larger values reduce resolution and memory.</td>
</tr>
<tr>
<td>Detector rows, Detector columns</td>
<td>Projection image shape after binning/crop. These fields are read-only and filled during validation.</td>
<td>If these are zero, validate metadata. If they look swapped, inspect Transpose attenuation for TIGRE.</td>
</tr>
<tr>
<td>Nz, Ny, Nx</td>
<td>Reconstruction volume voxel counts in z, y, and x.</td>
<td>Required for FDK/MBIR. Full detector-sized runs can be very large; use smaller grids for debug runs.</td>
</tr>
<tr>
<td>Detector offset v px</td>
<td>Vertical detector offset in detector pixels.</td>
<td>Use if scanner metadata gives detector vertical offset. Usually 0 unless known.</td>
</tr>
<tr>
<td>Detector offset u px</td>
<td>Horizontal detector offset in detector pixels.</td>
<td>Use if scanner metadata gives detector horizontal offset. Center correction adds to this in detector-offset mode.</td>
</tr>
<tr>
<td>Invert angle sign for TIGRE</td>
<td>Multiplies reconstruction angles by -1 before passing them to TIGRE.</td>
<td>Recommended on by default for this workflow. If FDK looks mirrored or rotates the wrong way, compare on/off with a small FDK.</td>
</tr>
</table>

<h3 id="alignment">Alignment</h3>
<table>
<tr><th>Field or button</th><th>What it does</th><th>Guidance</th></tr>
<tr>
<td>Use center correction</td>
<td>Applies Center offset px as a horizontal detector-center correction.</td>
<td>Recommended on after choosing a center offset. Turn off only for diagnosis.</td>
</tr>
<tr>
<td>Center offset px</td>
<td>Horizontal center-of-rotation offset in detector pixels.</td>
<td>Small errors blur FDK and MBIR. Use the center search tools, then inspect FDK.</td>
</tr>
<tr>
<td>Center sign</td>
<td>Sign convention for converting center offset pixels into detector offset direction.</td>
<td>Usually +1. If changing center offset improves in the opposite direction, try -1.</td>
</tr>
<tr>
<td>Search start px, Search end px, Search step px</td>
<td>Defines candidate center shifts for center search.</td>
<td>Start coarse, for example -10 to 10 px by 1 px, then use fine search around the best shift.</td>
</tr>
<tr>
<td>Automatic metric</td>
<td>Chooses which image sharpness metric is used to recommend a center shift.</td>
<td>Combined score is the default recommendation. Always inspect the preview images; metrics are a guide, not an absolute truth.</td>
</tr>
<tr>
<td>Combined score</td>
<td>Weighted score using gradient energy, laplacian variance, and entropy.</td>
<td>Default. It favors sharp, structured reconstructions without excessive disorder.</td>
</tr>
<tr>
<td>Gradient energy</td>
<td>Measures edge strength in the center-search preview.</td>
<td>Higher can mean sharper edges, but it can also favor noise.</td>
</tr>
<tr>
<td>Laplacian variance</td>
<td>Measures high-frequency sharpness.</td>
<td>Higher often means better focus. Be cautious if noise dominates.</td>
</tr>
<tr>
<td>Entropy</td>
<td>Measures image disorder. For recommendation, lower entropy is preferred.</td>
<td>Useful when the correct center produces a cleaner, less smeared slice.</td>
</tr>
<tr>
<td>Run Manual Preview Search</td>
<td>Reconstructs one-slice FDK previews for each shift but does not compute automatic metric recommendation.</td>
<td>Use when you want visual comparison only.</td>
</tr>
<tr>
<td>Run Automatic Search</td>
<td>Reconstructs preview shifts, computes metrics, updates the Metrics tab, and recommends a best shift.</td>
<td>Recommended starting method for center correction.</td>
</tr>
<tr>
<td>Run Fine Search Around Selected Shift</td>
<td>Creates a narrower search range around the currently selected shift with a smaller step and runs it.</td>
<td>Use after a coarse search to refine the center.</td>
</tr>
<tr>
<td>Preview selector</td>
<td>Slider through center-shift preview reconstructions.</td>
<td>Move through previews and inspect sharpness and symmetry.</td>
</tr>
<tr>
<td>Apply Selected Shift</td>
<td>Copies the currently selected preview shift into Center offset px.</td>
<td>Use after visual inspection.</td>
</tr>
<tr>
<td>Use Automatic Best Shift</td>
<td>Copies the automatic metric recommendation into Center offset px.</td>
<td>Use when the metric recommendation matches the visual best preview.</td>
</tr>
<tr>
<td>Use drift correction</td>
<td>Applies per-projection x/y shifts from metadata if valid shift columns exist.</td>
<td>Use when stage/sample drift has been measured. If shift columns are missing, the app logs that drift correction could not be applied.</td>
</tr>
<tr>
<td>Drift stage</td>
<td>Chooses whether drift shifts are applied to transmission images before -log or to attenuation images after -log.</td>
<td>transmission is often safer for physical intensity correction. attenuation can be useful if shifts were derived after log conversion.</td>
</tr>
<tr>
<td>Save Drift-Corrected Transmission TIFFs</td>
<td>Exports flat-field corrected, drift-corrected transmission TIFFs and a manifest CSV.</td>
<td>Use to inspect or archive drift correction. Requires flat folder and valid X/Y shift columns.</td>
</tr>
<tr>
<td>X shift sign, Y shift sign</td>
<td>Choose +1 or -1 sign convention for metadata drift shifts.</td>
<td>If drift correction worsens motion, try reversing the relevant sign and preview again.</td>
</tr>
</table>

<h3 id="fdk-init">FDK Initialization</h3>
<table>
<tr><th>Field</th><th>What it does</th><th>Guidance</th></tr>
<tr>
<td>Mode: fdk</td>
<td>Runs TIGRE FDK and uses the resulting volume as the MBIR starting point.</td>
<td>Best quality starting point when memory allows. For large streaming MBIR, implicit FDK may be skipped if unsafe.</td>
</tr>
<tr>
<td>Mode: existing_fdk</td>
<td>Loads an existing .npy FDK volume and resizes it if the MBIR debug grid differs.</td>
<td>Recommended for large full-resolution MBIR after you have already saved an FDK initialization. You can also use a checkpointed standard MBIR <code>mbir_final_volume.npy</code> here to continue from the latest saved state.</td>
</tr>
<tr>
<td>Mode: zeros</td>
<td>Starts MBIR from an all-zero volume.</td>
<td>Memory robust but may need more iterations and can converge slower.</td>
</tr>
<tr>
<td>Mode: constant</td>
<td>Starts MBIR from a uniform volume equal to Constant value.</td>
<td>Use only for controlled experiments or if a known background value helps.</td>
</tr>
<tr>
<td>Existing FDK volume .npy</td>
<td>Path to an existing FDK numpy volume for existing_fdk mode.</td>
<td>Use the saved fdk_initial_volume.npy from a previous run, or point it to a checkpointed standard MBIR <code>mbir_final_volume.npy</code>.</td>
</tr>
<tr>
<td>Constant value</td>
<td>Uniform starting value for constant mode.</td>
<td>Usually 0.0 unless you have a reason to initialize differently.</td>
</tr>
</table>

<h3 id="mbir-controls">MBIR Solver Controls</h3>
<table>
<tr><th>Field</th><th>What it does</th><th>Guidance</th></tr>
<tr>
<td>Solver</td>
<td>Selects the MBIR algorithm. The GUI now defaults to <code>pdhg_gpu_resident</code>.</td>
<td>The solver choice controls which settings are visible. GPU-resident PDHG, TIGRE z-sharded ADMM-GMRES, and the original single-volume solvers each expose different memory and inner-solver controls.</td>
</tr>
<tr>
<td>lambda TV</td>
<td>TV regularization weight. Larger values enforce smoother volumes and stronger edge-preserving denoising.</td>
<td>Default 0.001. Increase if noisy or streaky; decrease if edges are oversmoothed or fine features disappear.</td>
</tr>
<tr>
<td>rho</td>
<td>ADMM penalty parameter coupling the image gradient and TV shrinkage variables.</td>
<td>Used by legacy ADMM and TIGRE z-sharded ADMM-GMRES. Hidden for GPU-resident PDHG. Default 0.05. If primal residual is much larger than dual, increase slightly; if dual dominates, decrease slightly.</td>
</tr>
<tr>
<td>ADMM iterations</td>
<td>Maximum outer iterations for ADMM and legacy low-memory solvers. The label changes to PDHG or Subset-TV iterations when those solvers are selected.</td>
<td>Hidden for GPU-resident PDHG, which uses GPU PDHG iterations instead. For TIGRE z-sharded ADMM-GMRES, 5-10 is a good trial range and 12-20 is a common production starting range; go higher only if objective, residual, and preview still improve.</td>
</tr>
<tr>
<td>Inner CG iterations</td>
<td>Maximum conjugate-gradient iterations inside each ADMM iteration.</td>
<td>Original single-volume ADMM only. Hidden for GPU-resident PDHG, TIGRE z-sharded ADMM-GMRES, pdhg_low_memory, and streaming_subset_tv.</td>
</tr>
<tr>
<td>Primal tolerance</td>
<td>ADMM stopping threshold for the gradient-splitting consistency residual.</td>
<td>Original single-volume ADMM GUI only. Hidden for GPU-resident PDHG and V3. Default 1e-4 in config. Lower is stricter and slower.</td>
</tr>
<tr>
<td>Dual tolerance</td>
<td>ADMM stopping threshold for dual residual.</td>
<td>Original single-volume ADMM GUI only. Hidden for GPU-resident PDHG and V3. Default 1e-4 in config. Use together with primal tolerance.</td>
</tr>
<tr>
<td>Relative x-change tol.</td>
<td>Stopping threshold for relative change in the reconstruction volume between iterations.</td>
<td>Applies to all solvers. If the volume no longer changes meaningfully, the run can stop.</td>
</tr>
<tr>
<td>CG tolerance</td>
<td>Relative residual target for inner CG solves.</td>
<td>Original single-volume ADMM only. Hidden for GPU-resident PDHG and V3. Lower values solve each ADMM subproblem more accurately but take longer.</td>
</tr>
<tr>
<td>Positivity</td>
<td>Clamps reconstructed attenuation values to be nonnegative after solver updates.</td>
<td>Recommended on for absorption CT. Turn off only for special signed reconstruction experiments.</td>
</tr>
<tr>
<td>TV epsilon</td>
<td>Small smoothing value inside isotropic TV norm.</td>
<td>Default 1e-8. Increase only if numerical instability appears in TV updates.</td>
</tr>
<tr>
<td>MBIR extra binning Y, MBIR extra binning X</td>
<td>Extra MBIR-only detector/volume downsampling beyond preprocessing binning.</td>
<td>Use for debug MBIR runs. Existing FDK .npy initialization is resized to the effective MBIR grid if needed.</td>
</tr>
<tr>
<td>Use every Nth projection</td>
<td>Uses a projection stride for MBIR debug runs.</td>
<td>1 uses all views. 2 uses every other view. Larger stride is faster but less complete and can create angular undersampling artifacts.</td>
</tr>
<tr>
<td>Memory mode</td>
<td>Chooses how TIGRE projection/backprojection operations are scheduled.</td>
<td>Original single-volume TIGRE solvers only. Hidden for GPU-resident PDHG, which always writes <code>memory_mode=auto</code> and uses GPU PDHG batch views instead. TIGRE z-sharded ADMM-GMRES uses the separate V3 residency controls instead.</td>
</tr>
<tr>
<td>Projection batch size</td>
<td>Number of projection views processed per TIGRE batch in projection_streaming and ordered_subsets modes.</td>
<td>Used by the original TIGRE solvers and by TIGRE z-sharded ADMM-GMRES. Hidden for GPU-resident PDHG. Default 64. In V3 this is the number of views per TIGRE call inside a projection window; on 24 GB GPUs, 16-64 is a practical starting range.</td>
</tr>
<tr>
<td>V3 TIGRE controls</td>
<td>When Solver is <code>tigre_zsharded_admm_gmres</code>, the GUI exposes z-shards, V3 residency, VRAM safety, projection residency, vector cache, GMRES settings, and V3 checkpoint/preview cadence.</td>
<td>Use the dedicated TIGRE z-sharded ADMM-GMRES chapter below. Start with the auto defaults first, then tune only the few parameters that the preflight or metrics indicate are limiting.</td>
</tr>
<tr>
<td>Ordered subsets</td>
<td>Number of interleaved projection subsets used by ordered_subsets memory mode.</td>
<td>ADMM ordered_subsets mode only. Hidden for GPU-resident PDHG and hidden unless Memory mode is ordered_subsets.</td>
</tr>
<tr>
<td>PDHG TV dual dtype</td>
<td>Storage dtype for PDHG TV dual arrays: float16 or float32.</td>
<td>Visible for GPU-resident PDHG, legacy pdhg_low_memory, and auto. float16 saves memory and is the default.</td>
</tr>
<tr>
<td>Subset-TV step safety</td>
<td>Safety multiplier for streaming_subset_tv step size.</td>
<td>Default 0.7. Lower it if objective or previews oscillate; raise only cautiously if convergence is very slow and stable.</td>
</tr>
<tr>
<td>GPU PDHG iterations</td>
<td>Maximum iterations for the GPU-resident PDHG solver.</td>
<td>GPU-resident PDHG only. Start with 50 for a first run, 80-150 if metrics and previews still improve.</td>
</tr>
<tr>
<td>GPU PDHG batch views</td>
<td>Number of projection views processed per resident GPU batch.</td>
<td>GPU-resident PDHG only. Use auto first. For 24 GB GPUs, 16 or 32 are common manual starting values.</td>
</tr>
<tr>
<td>GPU PDHG step safety</td>
<td>Multiplier applied to the estimated PDHG primal and dual step sizes.</td>
<td>GPU-resident PDHG only. Default 0.95. Lower to 0.7-0.9 if objective, TV, or relative change oscillate.</td>
</tr>
<tr>
<td>GPU PDHG power iterations</td>
<td>Startup iterations used to estimate the operator norm for stable PDHG steps.</td>
<td>GPU-resident PDHG only. Default 5. Increase to 8-10 if the step estimate seems unstable.</td>
</tr>
<tr>
<td>GPU PDHG checkpoint every</td>
<td>Iteration interval for saving the current resident PDHG volume checkpoint.</td>
<td>GPU-resident PDHG only. Default 25 in config; the GUI value can be lowered for long risky runs.</td>
</tr>
<tr>
<td>GPU PDHG preview every</td>
<td>Iteration interval for copying only the requested preview slice back to the GUI.</td>
<td>GPU-resident PDHG only. Default 10 in config. Use 3-10 while tuning; larger values reduce display overhead.</td>
</tr>
<tr>
<td>GPU PDHG memory safety</td>
<td>Fraction of free VRAM the memory planner is allowed to budget.</td>
<td>GPU-resident PDHG only. Default 0.70. Lower is safer; raise only on a dedicated GPU with known headroom.</td>
</tr>
<tr>
<td>Require true GPU residency</td>
<td>Rejects projector backends that would stage full solver arrays through CPU memory.</td>
<td>GPU-resident PDHG only. Keep on for production so the solver does not silently become a host-staged path.</td>
</tr>
<tr>
<td>Use NCCL for multi-GPU</td>
<td>Uses GPU-side collectives for multi-GPU resident gradient reduction.</td>
<td>GPU-resident PDHG only. Keep on for Linux multi-GPU runs with NCCL. Single-GPU Windows runs do not need NCCL.</td>
</tr>
<tr>
<td>Use TIGRE GPU acceleration</td>
<td>Enables TIGRE GPU projection/backprojection and FDK.</td>
<td>Recommended on for FDK and required for the TIGRE z-sharded ADMM-GMRES solver. GPU-resident PDHG uses its selected resident projector backend for the solve, while FDK initialization may still use TIGRE.</td>
</tr>
<tr>
<td>GPU selection</td>
<td>Controls selected GPU IDs. Use auto, all, single, or a comma-separated list such as 0,1.</td>
<td>auto is recommended for one-GPU runs. Use all or 0,1 only when the selected solver supports the multi-GPU mode you want. Use a specific list to avoid a busy GPU.</td>
</tr>
<tr>
<td>Primary GPU ID</td>
<td>GPU ID used when GPU selection resolves to a single GPU.</td>
<td>Usually 0 on a one-GPU workstation.</td>
</tr>
</table>

<h2 id="fast-recon">Fast Anchor-Guided Reconstruction</h2>
<p>
The Fast anchor-guided reconstruction panel adds a training-free workflow for difficult samples where the main dataset is
sparse or low exposure, and a separate high-exposure anchor dataset is available. The workflow keeps the current FDK/MBIR
pipeline intact and writes new outputs under a separate fast_recon folder inside each run.
</p>
<div class="note">
Key idea: the prior is not the final reconstruction. The app creates a conservative denoising prior from the best FDK,
then MBIR-lite pulls the final volume back toward measured projection consistency.
</div>

<h3 id="make-prior-guide">Make Prior: What It Does</h3>
<p>
Make Prior is a training-free prior-building stage between the FDK sweep and MBIR-lite. It does not create the final
reconstruction. It starts from the selected full-resolution FDK volume, builds a support mask, robustly normalizes the
volume, generates one denoised candidate for each configured TV weight, scores those candidates against tune-anchor
projection agreement and image-preservation checks, then saves one selected prior plus a voxelwise confidence map.
MBIR-lite uses that saved prior as a soft guide while still fitting measured projection data.
</p>
<pre>
best FDK from fast_recon/fdk_sweep/fdk_best.npy
        |
        v
robust normalization + support mask + FDK noise estimate
        |
        v
TV-denoise each Prior TV weight candidate
        |
        v
score each candidate with tune anchors, edge retention, and correction size
        |
        v
select accepted candidate with lowest background noise
        |
        v
save prior_selected, prior_confidence, prior_difference, prior_metrics.csv
</pre>
<p>
Default behavior is one denoising run per entry in <code>prior.tv_weights</code>. With the default list
<code>[0.005, 0.01, 0.02, 0.04]</code> and <code>prior.tv_iterations: 50</code>, Make Prior performs
4 denoising candidate runs, each with 50 TV iterations, then chooses the safest acceptable result. If no candidate
passes the conservative acceptance checks, the weakest TV candidate is used as a fallback.
</p>
<p>
The prior is intentionally conservative. A good prior removes obvious FDK noise and streak texture but should not erase
small real features. If the prior image looks cleaner but visibly loses fine structure, remove stronger TV weights or
lower the later MBIR-lite rho prior.
</p>
<div class="note">
Prior tuning parameters are stored in YAML under the <code>prior</code>, <code>prior_scoring</code>,
<code>confidence</code>, and sometimes <code>mbir_lite</code> sections. In this project you can edit
<code>config.mbir.yaml</code> in the project root, or start from the example templates
<code>tv_mbir_ct_recon/examples/fast_recon_config.yaml</code> and
<code>tv_mbir_ct_recon/examples/sample_config.yaml</code>. Every run also saves the exact active settings to
<code>output/run_YYYYMMDD_HHMMSS/config_used.yaml</code>, and Make Prior writes a stage-specific copy to
<code>output/run_YYYYMMDD_HHMMSS/fast_recon/prior/prior_config_used.yaml</code>.
</div>

<h3 id="make-prior-parameters">Make Prior Parameters</h3>
<table>
<tr><th>Parameter</th><th>What it does</th><th>How to adjust it</th></tr>
<tr>
<td>Prior TV weights</td>
<td>List of TV denoising strengths tested as separate prior candidates.</td>
<td>Default 0.005, 0.01, 0.02, 0.04. Add or keep smaller values when fine detail is at risk. Add larger values only when FDK is visibly noisy or streaky. If strong candidates keep winning but erase features, remove the largest weights first.</td>
</tr>
<tr>
<td>prior.tv_iterations</td>
<td>Number of iterations used by the TV denoiser for each candidate.</td>
<td>Default 50. Increase only if a chosen TV weight is not converging enough to clean the prior. Reduce if runtime is too long or if the same TV weights look stronger than expected. Usually tune TV weights before tuning iterations.</td>
</tr>
<tr>
<td>prior.tv_epsilon</td>
<td>Small smoothing constant used in TV gradient calculations.</td>
<td>Default 1.0e-4. Usually leave unchanged. Change only for solver experimentation or numerical stability issues.</td>
</tr>
<tr>
<td>prior.slab_depth and prior.slab_overlap</td>
<td>Process large volumes in overlapping z slabs during TV denoising.</td>
<td>Default slab depth 96 and overlap 12. Lower slab depth to reduce RAM use. Increase overlap if you suspect slab boundary artifacts. If memory allows, prefer enough overlap to blend boundaries smoothly.</td>
</tr>
<tr>
<td>prior.normalize_low_percentile and normalize_high_percentile</td>
<td>Robust intensity percentiles used to normalize the FDK before candidate scoring.</td>
<td>Defaults 0.5 and 99.5. Usually leave unchanged. Adjust only if outliers or clipping make the normalized prior scale unstable across datasets.</td>
</tr>
<tr>
<td>prior.clip_min and clip_max</td>
<td>Intensity bounds applied after normalization.</td>
<td>Defaults -0.1 and 1.2. Tighten only if extreme outliers dominate denoising or confidence estimation. Widen only if true sample intensities are being clipped.</td>
</tr>
<tr>
<td>prior.support_gaussian_sigma_voxels and support_dilation_voxels</td>
<td>Build the object support mask used for background-noise and correction measurements.</td>
<td>Increase dilation if outer sample edges are being treated as background. Reduce dilation if too much empty area is included as sample. Keep support broad enough to cover the object but not so broad that background dominates scoring.</td>
</tr>
<tr>
<td>prior.noise_highpass_sigma_voxels</td>
<td>Gaussian scale used to estimate normalized FDK noise by high-pass MAD.</td>
<td>Default 1.5 voxels. Usually leave unchanged. Adjust only if the noise diagnostic is clearly measuring structure instead of noise.</td>
</tr>
<tr>
<td>prior_scoring.max_anchor_residual_ratio</td>
<td>Maximum allowed tune-anchor projection residual relative to baseline FDK.</td>
<td>Default 1.10. Lower it to be stricter and reject candidates that drift away from measured anchor data. Raise it slightly only if all reasonable candidates are failing and the prior is still too noisy.</td>
</tr>
<tr>
<td>prior_scoring.min_edge_retention</td>
<td>Minimum allowed edge-gradient retention on the strongest FDK edges.</td>
<td>Default 0.85. Raise it to protect fine edges more strongly. Lower it only when anchors support more smoothing and you accept some edge softening.</td>
</tr>
<tr>
<td>prior_scoring.max_correction_fraction</td>
<td>Maximum allowed total change from FDK inside the support mask.</td>
<td>Default 0.15. Lower it to keep the prior closer to FDK. Raise it only when the FDK is poor enough that a larger cleanup is genuinely needed.</td>
</tr>
<tr>
<td>prior_scoring.choose_lowest_background_noise_among_valid</td>
<td>Chooses the lowest background-noise candidate among candidates that pass all conservative checks.</td>
<td>Default true. Usually leave enabled. It helps choose the cleanest acceptable candidate after the safety checks have already filtered the risky ones.</td>
</tr>
<tr>
<td>confidence.C_min and C_max</td>
<td>Clamp the confidence map used by MBIR-lite.</td>
<td>Defaults 0.05 and 1.0. Raise C_min only if MBIR-lite is ignoring a good prior too much. Lower C_min if you want more freedom to move away from the prior. Reduce C_max if the prior is too dominant in confident regions.</td>
</tr>
<tr>
<td>confidence.tau_gradient_loss and blur_sigma_voxels</td>
<td>Control how confidence drops near places where the prior removed edges, and how smoothly confidence changes spatially.</td>
<td>Defaults 0.35 and 1.5. Lower tau_gradient_loss to be more suspicious of lost edges and reduce prior trust near them. Raise it if confidence is being reduced too aggressively. Increase blur to smooth the confidence map; decrease it if confidence needs to stay more local.</td>
</tr>
<tr>
<td>MBIR-lite rho prior</td>
<td>Not part of Make Prior itself, but controls how strongly MBIR-lite follows the saved confidence-weighted prior.</td>
<td>Default 0.05. Lower it if the final reconstruction follows an oversmoothed prior too closely. Raise it only when the prior is trustworthy and the projection data are too sparse or noisy to stabilize the result on their own.</td>
</tr>
</table>

<h3 id="make-prior-outputs">Make Prior Outputs</h3>
<table>
<tr><th>Output</th><th>Meaning</th><th>How to inspect it</th></tr>
<tr>
<td>prior_selected.npy / .tif / prior_preview.png</td>
<td>The selected prior in original FDK intensity units.</td>
<td>Compare with FDK and final MBIR-lite. It should be cleaner than FDK but not considered final truth.</td>
</tr>
<tr>
<td>prior_confidence.npy / .tif / prior_confidence_preview.png</td>
<td>Voxelwise confidence from 0 to 1, based on how much the prior changed the FDK and whether it reduced edge gradients.</td>
<td>Bright/high confidence means the prior is trusted more. Dark/low confidence means MBIR-lite relies more on measured data.</td>
</tr>
<tr>
<td>prior_difference.npy / .tif / prior_difference_preview.png</td>
<td>Selected prior minus original FDK.</td>
<td>Use this to see where the prior changed the volume. Large structured differences at real features are a warning sign.</td>
</tr>
<tr>
<td>support_mask.npy</td>
<td>Mask of voxels treated as sample/support for scoring.</td>
<td>Useful when diagnosing background-noise or correction-fraction behavior.</td>
</tr>
<tr>
<td>prior_metrics.csv</td>
<td>One row per TV candidate, written live as candidates finish.</td>
<td>The Metrics tab reads this file continuously while Make Prior runs.</td>
</tr>
</table>

<h3 id="fast-panel-fields">Fast Panel Fields</h3>
<table>
<tr><th>Field or option</th><th>What it controls</th><th>Default and guidance</th></tr>
<tr>
<td>Enable fast anchor workflow</td>
<td>Marks the config as using the fast reconstruction workflow.</td>
<td>Turn on when using the Fast panel or saving a fast YAML config.</td>
</tr>
<tr>
<td>Use high-exposure anchor dataset</td>
<td>Enables the separate anchor dataset input. Anchor projections have their own folders, metadata, references, and drift correction.</td>
<td>On for normal fast workflow. Leave off only for internal tests or when running a prior from an existing FDK without anchors.</td>
</tr>
<tr>
<td>Anchor projections</td>
<td>Folder containing high-exposure anchor projection TIFF images.</td>
<td>Required when anchors are enabled. Do not point this to the main projection folder unless the anchor dataset is intentionally identical.</td>
</tr>
<tr>
<td>Anchor flat/reference</td>
<td>Folder containing flats/references for the anchor projections.</td>
<td>Use the anchor acquisition references. The app preprocesses anchors separately and does not reuse main flats.</td>
</tr>
<tr>
<td>Anchor dark</td>
<td>Optional folder containing dark images for the anchor dataset.</td>
<td>Use if the anchor acquisition has dark images. Blank is allowed.</td>
</tr>
<tr>
<td>Anchor metadata CSV</td>
<td>Metadata CSV for anchor filenames, angles, and optional drift shifts.</td>
<td>Required when anchors are enabled. It can use the same filename/angle/shift column conventions as the main metadata.</td>
</tr>
<tr>
<td>Anchor drift file</td>
<td>Optional CSV containing anchor drift shifts. Accepted X columns include x_shift_px, shift_x_px, x_shift, shift_x, u_shift_px, col_shift_px. Accepted Y columns include y_shift_px, shift_y_px, y_shift, shift_y, v_shift_px, row_shift_px.</td>
<td>If both metadata shift columns and this file exist, the drift file wins and the log says so.</td>
</tr>
<tr>
<td>Inherit main preprocessing</td>
<td>Uses the main preprocessing settings for anchors: flat/dark/log, epsilon, clipping, crop, binning, flips, transpose, and truncation settings.</td>
<td>Default on. Keep on unless the anchor data needs different crop/binning/orientation.</td>
</tr>
<tr>
<td>Inherit main alignment</td>
<td>Uses the main center and drift alignment conventions for anchors, while still allowing an anchor drift file override.</td>
<td>Default on. Keep on when both acquisitions share the same scanner orientation and shift convention.</td>
</tr>
<tr>
<td>Main exposure s</td>
<td>Optional exposure time for the main projections. Used to estimate scalar projection weights.</td>
<td>Blank by default. If known, enter seconds. Weight scales approximately with sqrt(exposure).</td>
</tr>
<tr>
<td>Anchor exposure s</td>
<td>Optional exposure time for anchor projections. Used to estimate scalar anchor weights.</td>
<td>Blank by default. If known, enter seconds. Anchor weights are still capped by Max weight ratio.</td>
</tr>
<tr>
<td>Anchor weight multiplier</td>
<td>Extra multiplier applied to anchor weights when exposure/count data are not enough or not supplied.</td>
<td>Default 1.0. Try 1.0 first. Increase cautiously only if anchor views should carry more statistical confidence.</td>
</tr>
<tr>
<td>Max weight ratio</td>
<td>Caps projection weights after normalizing median main weight to 1.0.</td>
<td>Default 10.0. This prevents anchors from numerically dominating MBIR-lite.</td>
</tr>
<tr>
<td>Recon anchor count (0 auto)</td>
<td>Number of anchor views used as reconstruction data. Zero means use all anchors not assigned to tune or QC.</td>
<td>Default 0 auto. Use explicit counts when you want a fixed reconstruction/tune/QC split.</td>
</tr>
<tr>
<td>Tune anchor count</td>
<td>Number of anchor views held out for FDK filter scoring and prior scoring.</td>
<td>Default 6. Increase if you have many anchors and want more robust filter/prior selection.</td>
</tr>
<tr>
<td>QC anchor count</td>
<td>Number of anchor views held out for independent QC residuals.</td>
<td>Default 6. Keep at least a few QC anchors when possible. QC anchors are not used for selection or final reconstruction by default.</td>
</tr>
<tr>
<td>Use tune anchors in MBIR-lite</td>
<td>Includes tune anchors in the final MBIR-lite data fidelity after they have been used for filter/prior selection.</td>
<td>Default on. Turn off only if you want tuning anchors to remain fully excluded from the final fit.</td>
</tr>
<tr>
<td>Use QC anchors in MBIR-lite</td>
<td>Includes QC anchors in the final MBIR-lite data fidelity.</td>
<td>Default off. Leave off for independent QC. Turn on only for a final production run after QC has been evaluated.</td>
</tr>
<tr>
<td>FDK lowres factor</td>
<td>Downsampling factor for the FDK filter sweep. The best filter is then rerun at full resolution.</td>
<td>Default 2. If detector or volume dimensions are not divisible, the app logs a fallback to factor 1.</td>
</tr>
<tr>
<td>FDK filters</td>
<td>Multi-select TIGRE filter list tested in the sweep.</td>
<td>Default ram_lak, shepp_logan, cosine, hann, hamming. Use the checkboxes to include or exclude filters. TIGRE cutoff sweep is not available in this environment, so cutoff remains 1.0.</td>
</tr>
<tr>
<td>FDK filter choice</td>
<td>Chooses whether the full-resolution FDK and later prior/MBIR-lite stages use the automatic score winner or a specific user-selected filter.</td>
<td>Use Auto for the lower-is-better score winner. Select a named filter if visual inspection shows that the score winner oversmooths or misses important detail.</td>
</tr>
<tr>
<td>Prior TV weights</td>
<td>Comma-separated weak TV denoising strengths tested for the training-free prior.</td>
<td>Default 0.005, 0.01, 0.02, 0.04. Start here. If the prior is too smooth, remove larger values.</td>
</tr>
<tr>
<td>MBIR-lite sweeps</td>
<td>Number of fast prior-anchored ordered-subset sweeps.</td>
<td>Default 5. This is intentionally much smaller than full MBIR. Try 3 for quick tests, 5 for default, 8-10 if residuals still improve.</td>
</tr>
<tr>
<td>MBIR-lite batch size</td>
<td>Projection batch size for MBIR-lite forward/backprojection operations.</td>
<td>Default 32. Lower to 16 or 8 if VRAM is tight. Raise only if memory is comfortable.</td>
</tr>
<tr>
<td>MBIR-lite subsets</td>
<td>Number of ordered subsets used by MBIR-lite.</td>
<td>Default 8. Try 4 for more stable but slower updates; 8 is the default speed/stability balance.</td>
</tr>
<tr>
<td>MBIR-lite start volume</td>
<td>Chooses whether MBIR-lite starts fresh from the saved best FDK or warm-starts from an existing MBIR-lite final volume in the Resume run folder.</td>
<td>Use Fresh from FDK when comparing parameters reproducibly. Use Resume previous MBIR-lite final when continuing refinement in the same run. Warm-start requires an existing fast_recon/mbir_lite/mbir_lite_final.npy.</td>
</tr>
</table>

<h3 id="mbir-lite-batch-vs-subsets">MBIR-lite Batch Size vs Subsets</h3>
<p>
MBIR-lite batch size and MBIR-lite subsets control different layers of the same projection update.
Subsets decide which projection views are active in a solver sweep. Batch size decides how many of those active
views are sent through TIGRE at one time.
</p>
<pre>
Subsets = how many projection views are used for this solver sweep
Batch size = how many active views are processed on the GPU at once
</pre>
<table>
<tr><th>Setting</th><th>What it changes</th><th>Main tradeoff</th></tr>
<tr>
<td>MBIR-lite subsets</td>
<td>Splits the full projection set into ordered groups. With 8 subsets, sweep 1 uses roughly every 8th view, sweep 2 uses the next interleaved group, and so on.</td>
<td>More subsets make each sweep faster but noisier and less exact. Fewer subsets use more views per sweep and are usually more stable, but slower.</td>
</tr>
<tr>
<td>MBIR-lite batch size</td>
<td>Splits the currently active subset into smaller TIGRE forward/backprojection chunks.</td>
<td>Smaller batches use less GPU memory and are safer. Larger batches can be faster if VRAM is comfortable.</td>
</tr>
</table>
<p>
Example for 200 projections with MBIR-lite subsets 8 and batch size 16:
</p>
<pre>
200 total projections / 8 subsets = about 25 active views per sweep

Each sweep processes about 25 active views:
  batch 1: 16 views
  batch 2:  9 views

So each MBIR-lite sweep uses about 2 TIGRE projection/backprojection batches.

Across 8 sweeps, the solver cycles through all 8 subsets once,
so all 200 projections have been touched once in subset form.
</pre>
<table>
<tr><th>Symptom or goal</th><th>First adjustment</th><th>Why</th></tr>
<tr>
<td>GPU memory runs out or TIGRE fails during projection/backprojection</td>
<td>Lower batch size: 32 -> 16 -> 8 -> 4.</td>
<td>This reduces how many views are held in GPU working memory at once.</td>
</tr>
<tr>
<td>Metrics bounce strongly or the reconstruction looks unstable</td>
<td>Lower subsets: 8 -> 4.</td>
<td>Each sweep uses more projection views, giving a steadier update.</td>
</tr>
<tr>
<td>Run is stable but slow and GPU memory is available</td>
<td>Increase batch size cautiously.</td>
<td>This can reduce overhead by processing more active views per TIGRE call.</td>
</tr>
</table>

<table>
<tr><th>Field or option</th><th>What it controls</th><th>Default and guidance</th></tr>
<tr>
<td>MBIR-lite lambda TV</td>
<td>TV regularization weight used during MBIR-lite.</td>
<td>Default 1.0e-4, lower than full MBIR. Increase if final output is noisy; decrease if edges are oversmoothed.</td>
</tr>
<tr>
<td>MBIR-lite rho prior</td>
<td>Strength of the confidence-weighted pull toward the prior.</td>
<td>Default 0.05. Increase if the final result ignores a trustworthy prior; decrease if it follows the prior too strongly.</td>
</tr>
<tr>
<td>MBIR-lite start volume</td>
<td>Controls whether MBIR-lite starts from the saved best FDK or from an existing MBIR-lite final volume in the selected Resume run folder.</td>
<td>Fresh from FDK is best for reproducible reruns. Resume previous MBIR-lite final is best for continued refinement after a prior run already looks good.</td>
</tr>
<tr>
<td>Resume run folder</td>
<td>Existing timestamped run folder for stage-only commands such as Make Prior, Run MBIR-lite, or QC Report.</td>
<td>Required for stage-only fast runs unless all prerequisites are being created in the same run.</td>
</tr>
<tr>
<td>Save reusable fast intermediates</td>
<td>Saves preprocessed main/anchor arrays, angles, and weights for stage resume.</td>
<td>Default on. Turn off only if disk space is a bigger concern than rerun speed.</td>
</tr>
<tr>
<td>Make QC report after Run Fast</td>
<td>Runs the QC report automatically at the end of Run Fast.</td>
<td>Default on. Recommended because the held-out residuals are the main sanity check.</td>
</tr>
</table>

<h3 id="fast-buttons">Fast Buttons</h3>
<table>
<tr><th>Button</th><th>What it runs</th><th>When to use it</th></tr>
<tr>
<td>Run Fast</td>
<td>Runs the complete workflow: main preprocessing, anchor preprocessing, split, FDK sweep, prior, MBIR-lite, and QC report.</td>
<td>Use for the normal fast workflow after main/anchor paths and geometry are set.</td>
</tr>
<tr>
<td>FDK Sweep</td>
<td>Runs preprocessing, anchor splitting, low-resolution FDK filter sweep, and full-resolution best FDK output.</td>
<td>Use when you want to inspect FDK filter scores before making the prior or final reconstruction.</td>
</tr>
<tr>
<td>Make Prior</td>
<td>Creates the training-free TV prior, confidence map, prior difference maps, and prior metrics from an existing best FDK.</td>
<td>Use after FDK Sweep. Set Resume run folder to the run containing fast_recon/fdk_sweep/fdk_best.npy.</td>
</tr>
<tr>
<td>Run MBIR-lite</td>
<td>Runs the fast prior-anchored solver using main projections, recon anchors, tune anchors if enabled, and not QC anchors by default.</td>
<td>Use after Make Prior. Set Resume run folder if running this as a separate stage. Choose MBIR-lite start volume first: Fresh from FDK for reproducible reruns, or Resume previous MBIR-lite final to continue refining an existing run.</td>
</tr>
<tr>
<td>QC Report</td>
<td>Creates Markdown, CSV, PNG preview panel, and held-out anchor residual TIFFs from existing fast outputs.</td>
<td>Use after MBIR-lite, or rerun when you want to regenerate QC after changing report-related outputs.</td>
</tr>
</table>

<h3 id="fast-data-flow">What the Fast Workflow Saves</h3>
<pre>
output/run_YYYYMMDD_HHMMSS/fast_recon/
  anchors/
    anchor_split.csv
    anchor_split_report.txt
  fdk_sweep/
    fdk_best.npy
    fdk_best.tif
    fdk_best_preview.png
    scores.csv
    best_filter.yaml
    candidate_previews/
  prior/
    prior_selected.npy
    prior_selected.tif
    prior_confidence.npy
    prior_confidence.tif
    prior_difference.npy
    prior_metrics.csv
    prior_preview.png
  mbir_lite/
    mbir_lite_final.npy
    mbir_lite_final.tif
    mbir_lite_preview.png
    final_minus_fdk.npy
    final_minus_prior.npy
    metrics.csv
  qc/
    report.md
    qc_metrics.csv
    preview_panel.png
    residuals/
</pre>

<h3 id="fast-suggestions">Suggested Fast Starting Values</h3>
<table>
<tr><th>Situation</th><th>Suggested values</th><th>What to inspect</th></tr>
<tr>
<td>First test on a new sample</td>
<td>FDK lowres factor 2, tune anchors 6, QC anchors 6, MBIR-lite sweeps 3-5, batch size 16 or 32, subsets 8.</td>
<td>scores.csv, best_filter.yaml, prior_difference_preview.png, qc/report.md.</td>
</tr>
<tr>
<td>Prior looks too smooth</td>
<td>Remove larger Prior TV weights, lower MBIR-lite rho prior, or lower MBIR-lite lambda TV.</td>
<td>prior_difference_preview.png, final_minus_prior.npy, edge visibility in Tomogram View.</td>
</tr>
<tr>
<td>Final remains noisy</td>
<td>Increase MBIR-lite sweeps to 8-10, increase lambda TV slightly, or increase rho prior slightly.</td>
<td>MBIR-lite metrics.csv and QC residuals. Avoid improving appearance while worsening QC residuals sharply.</td>
</tr>
<tr>
<td>GPU memory is tight</td>
<td>Lower MBIR-lite batch size to 16, 8, or 4. Keep FDK lowres factor 2 if divisible.</td>
<td>Progress / Log and Device Monitor VRAM occupancy.</td>
</tr>
<tr>
<td>Many anchors are available</td>
<td>Increase tune and QC counts, keep QC held out, use auto recon count for the remainder.</td>
<td>Stable FDK scores and meaningful held-out QC residuals.</td>
</tr>
</table>

<h3 id="run-controls">Run Controls</h3>
<table>
<tr><th>Button</th><th>What it does</th><th>Guidance</th></tr>
<tr>
<td>Preprocess Only</td>
<td>Runs metadata validation and preprocessing, writes run outputs, and stops before FDK/MBIR.</td>
<td>Use to validate data loading, flat/dark/log conversion, crop, flips, and drift correction.</td>
</tr>
<tr>
<td>Run FDK</td>
<td>Runs the full preprocessing and FDK reconstruction pipeline.</td>
<td>Run before MBIR. FDK is the best quick diagnostic for geometry and alignment.</td>
</tr>
<tr>
<td>Run MBIR</td>
<td>Runs preprocessing, initialization, and TV-MBIR with the selected solver. The original single-volume TIGRE solvers use Memory mode, TIGRE z-sharded ADMM-GMRES uses the V3 residency planner, and GPU-resident PDHG uses the resident preflight.</td>
<td>Use after FDK looks good. Read the memory preflight dialog carefully before continuing, especially for GPU-resident PDHG and TIGRE z-sharded ADMM-GMRES.</td>
</tr>
<tr>
<td>Cancel</td>
<td>Requests cancellation. The current operation stops at the next safe cancellation checkpoint.</td>
<td>Cancellation is cooperative; a TIGRE call, CUDA projector call, or solver batch may need to finish first.</td>
</tr>
<tr>
<td>Estimate Memory</td>
<td>Calculates a fresh memory overview for standard MBIR and MBIR-lite. For <code>pdhg_gpu_resident</code>, the standard MBIR section includes the resident PDHG memory plan. For <code>tigre_zsharded_admm_gmres</code>, it includes the V3 z-sharded memory and residency plan.</td>
<td>Use before Run MBIR, Run Fast, or Run MBIR-lite. Adjust GPU PDHG batch views, V3 z-shards or residency settings, legacy projection batch size, MBIR-lite batch/subsets, volume size, or GPU selection, then press it again.</td>
</tr>
<tr>
<td>Preload Existing Results</td>
<td>Scans Resume run folder and recent run folders under Output folder, then loads any saved Metrics, Tomogram View sources, and MBIR Preview slice without starting a reconstruction.</td>
<td>Use after loading a config or browsing to an existing output folder. It is display-only and does not change saved data or interrupt live updates from a future run.</td>
</tr>
<tr>
<td>Save Config</td>
<td>Saves all current GUI settings to a YAML config.</td>
<td>Use before production runs and when sharing reproducible settings.</td>
</tr>
<tr>
<td>Load Config</td>
<td>Loads a YAML config into the GUI.</td>
<td>Use to restore previous runs or load config-47.yaml/config.mbir.yaml templates.</td>
</tr>
</table>

<h2 id="tabs">Right-Side Tabs</h2>
<table>
<tr><th>Tab</th><th>What it shows</th><th>How to use it</th></tr>
<tr>
<td>Help</td>
<td>This searchable manual.</td>
<td>Use the Keyword box and Search button. Repeated Search presses jump to the next match and wrap back to the top.</td>
</tr>
<tr>
<td>Progress / Log</td>
<td>Live MBIR progress labels, a progress bar, and detailed text log.</td>
<td>Watch current iteration, solver status, elapsed/ETA, objective, data residual, relative change, and detailed pipeline messages. Legacy ADMM reports CG progress; TIGRE z-sharded ADMM-GMRES reports GMRES progress.</td>
</tr>
<tr>
<td>Device Monitor</td>
<td>NVIDIA GPU table plus live compute utilization and VRAM occupancy plots.</td>
<td>Use during FDK/MBIR to see whether the selected GPU is active and whether VRAM is near full.</td>
</tr>
<tr>
<td>Validation</td>
<td>Preview table of validated metadata rows: index, filename, angle deg, angle rad, x shift, y shift, file exists.</td>
<td>Check that filenames exist and angles/shifts look sane. It shows edge rows when the dataset is large.</td>
</tr>
<tr>
<td>Metrics</td>
<td>MBIR convergence graphs or center-search metric graph.</td>
<td>Use after automatic center search or during/after MBIR to evaluate convergence and performance. TIGRE z-sharded ADMM-GMRES adds GMRES plus transfer/cache/timing plots when those metrics are available.</td>
</tr>
<tr>
<td>Preview</td>
<td>Raw, flat, transmission, attenuation, or center-search preview images.</td>
<td>Use with Image display controls to inspect preprocessing and center alignment.</td>
</tr>
<tr>
<td>Tomogram View</td>
<td>Final or intermediate reconstructed 3-D volume browser with Axial, Coronal, Sagittal views and slice controls.</td>
<td>Use after FDK or final MBIR to inspect slices through the volume.</td>
</tr>
<tr>
<td>MBIR Preview</td>
<td>Requested full-resolution MBIR slice during reconstruction and final MBIR result.</td>
<td>Select view and slice before or during the run. The displayed slice updates on the next MBIR progress event.</td>
</tr>
<tr>
<td>Fast outputs in existing tabs</td>
<td>Fast FDK, selected prior, and final MBIR-lite volumes are shown in the same Preview, Tomogram View, Metrics, and MBIR Preview tabs.</td>
<td>After Run Fast, the final MBIR-lite volume appears like a normal reconstruction. The log also prints the QC report path.</td>
</tr>
</table>

<h3 id="progress-log">Progress / Log Fields</h3>
<table>
<tr><th>Field</th><th>Meaning</th></tr>
<tr><td>Iteration</td><td>Current solver iteration and maximum iteration count.</td></tr>
<tr><td>Solver</td><td>Legacy ADMM CG status, TIGRE z-sharded ADMM-GMRES inner GMRES status, or PDHG/Subset-TV update description.</td></tr>
<tr><td>Time</td><td>Elapsed runtime and estimated time remaining when enough iteration data exists.</td></tr>
<tr><td>Objective</td><td>Current MBIR objective: data fidelity plus TV penalty.</td></tr>
<tr><td>Data residual</td><td>Square root of 2 times data fidelity, equivalent to ||Ax-b||.</td></tr>
<tr><td>Relative change</td><td>Relative change in the volume from the previous iteration.</td></tr>
</table>

<h2 id="solvers">Solver Selection Guide</h2>
<table>
<tr><th>Solver</th><th>What it does</th><th>When to choose it</th><th>Parameters to tune</th></tr>
<tr>
<td>pdhg_gpu_resident</td>
<td>Runs exact full-data PDHG while keeping the volume, dual variables, projection data duals, gradients, and projection buffers on the GPU during the solver loop.</td>
<td>Current default for new GUI configs. Choose it when CuPy/CUDA and the resident matched voxel projector are available and you want the new GPU-resident pathway.</td>
<td>lambda TV, GPU PDHG iterations, batch views, TV dual dtype, step safety, power iterations, checkpoint/preview intervals, memory safety, GPU selection.</td>
</tr>
<tr>
<td>tigre_zsharded_admm_gmres</td>
<td>Runs TV-MBIR with ADMM outer iterations and GMRES x-updates over a globally coupled TIGRE z-sharded operator. It preserves TIGRE <code>Ax</code> plus matched <code>Atb</code> physics while splitting the volume across z-shards.</td>
<td>Choose it when you want the dedicated V3 exact full-data TIGRE path, explicit z-sharding, or the V3 multi-GPU/hybrid workflow and you have enough host RAM for GMRES basis storage.</td>
<td>lambda TV, rho, V3 ADMM iterations, z-shards, V3 residency, projection batch size, GMRES restart/max iter./tolerance, V3 checkpoint/preview cadence, GPU selection.</td>
</tr>
<tr>
<td>auto</td>
<td>Starts from ADMM/CG when memory is safe. If ADMM arrays exceed RAM budget or available RAM is too low, it selects pdhg_low_memory. If PDHG is still too large, it selects streaming_subset_tv.</td>
<td>Original single-volume memory-adaptive solver selector. Use it when you want the app to choose among the original ADMM, low-memory PDHG, and streaming subset-TV solvers. It does not auto-select V3.</td>
<td>lambda TV, ADMM iterations, relative x-change tolerance, memory mode, projection batch size, and PDHG dual dtype. The app reports the effective solver in warnings and logs.</td>
</tr>
<tr>
<td>admm</td>
<td>Solves TV-MBIR with ADMM outer iterations and CG inner solves. It uses full-volume x/d/u variables and can be memory heavy.</td>
<td>Best for smaller or moderate data where RAM is sufficient and you want the original single-volume ADMM/CG behavior.</td>
<td>lambda TV, rho, ADMM iterations, inner CG iterations, primal tolerance, dual tolerance, CG tolerance, memory mode.</td>
</tr>
<tr>
<td>pdhg_low_memory</td>
<td>Uses primal-dual hybrid gradient updates. It avoids the ADMM/CG volume pile-up and keeps fewer large arrays in RAM.</td>
<td>Large volumes where ADMM is too memory heavy, but you still want full-data objective evaluations.</td>
<td>lambda TV, max iterations, relative x-change tolerance, PDHG TV dual dtype, YAML-only pdhg_step_safety and pdhg_power_iterations.</td>
</tr>
<tr>
<td>streaming_subset_tv</td>
<td>Streams one projection batch, applies an immediate TV-regularized image update, and discards the batch gradient.</td>
<td>Very large data or memory-constrained machines. Use when ADMM and PDHG are too large or unstable in memory.</td>
<td>lambda TV, max iterations, relative x-change tolerance, projection batch size, Subset-TV step safety, YAML-only subset_tv_power_iterations.</td>
</tr>
<tr>
<td>anchored_streaming_subset_tv / MBIR-lite</td>
<td>Fast workflow solver that adds a confidence-weighted prior term to the streaming subset TV update.</td>
<td>Used by Run Fast and Run MBIR-lite. It is designed for quick refinement after the FDK sweep and training-free prior.</td>
<td>MBIR-lite sweeps, batch size, subsets, lambda TV, rho prior, projection weights, and QC anchor residuals.</td>
</tr>
</table>

<h3 id="choosing-solver">How to Choose a Solver for Your Dataset</h3>
<ol>
<li>Run FDK first. If FDK is wrong, MBIR will refine the wrong geometry.</li>
<li>For the default resident pathway, start with Solver <code>pdhg_gpu_resident</code> and GPU PDHG batch views <code>auto</code>. Read the resident preflight dialog.</li>
<li>Choose <code>tigre_zsharded_admm_gmres</code> when you want the explicit V3 TIGRE path: exact full-data TIGRE physics, z-sharding, and the dedicated hybrid or multi-GPU workflow. Keep the V3 residency controls on <code>auto</code> first.</li>
<li><code>auto</code> does not select V3. Pick <code>tigre_zsharded_admm_gmres</code> explicitly when you want the z-sharded solver.</li>
<li>If the resident projector or CuPy/CUDA is unavailable, use <code>auto</code> or <code>admm</code> for the original solver stack, or use V3 only if TIGRE and the required bridge or fallback mode are available.</li>
<li>If the original ADMM fits comfortably, <code>admm</code> remains usable and safe for smaller or moderate datasets.</li>
<li>If the original ADMM is too large, use <code>auto</code> or <code>pdhg_low_memory</code>. Keep PDHG dual dtype at <code>float16</code> for large volumes.</li>
<li>If the original PDHG is still too large or available RAM is low, use <code>streaming_subset_tv</code> and reduce projection batch size.</li>
<li>For quick parameter tuning, use MBIR extra binning or Use every Nth projection before committing to full resolution.</li>
</ol>

<h2 id="tigre-zsharded-admm-gmres">TIGRE Z-Sharded ADMM-GMRES Workflow</h2>
<p>
<code>tigre_zsharded_admm_gmres</code> is the dedicated V3 TIGRE solver. It keeps TomoAnchor preprocessing, geometry construction,
drift correction, FDK initialization, previews, outputs, and metrics, but replaces the original single-volume MBIR operator with a
globally coupled z-sharded TIGRE operator. The goal is to preserve TIGRE <code>Ax</code> plus matched <code>Atb</code> physics for
large volumes while spreading the volume state across z-shards, one or more GPUs, and host memory.
</p>
<p>
V3 does <em>not</em> reconstruct each slab independently. For every normal or data-gradient call it forward-projects each z-shard,
sums those shard projections into one global projection-space residual, then backprojects that shared residual into every shard.
The z-shards are therefore coupled through the full projection data at every iteration.
</p>
<p>
The outer loop is ADMM. The x-update inside each ADMM iteration is solved with GMRES instead of CG because TIGRE <code>Ax</code>
and matched <code>Atb</code> may not be numerically adjoint enough for a standard CG-based update. V3 still reports the familiar
objective, data residual, primal residual, dual residual, and relative-change curves, plus GMRES and hybrid residency diagnostics.
</p>
<pre>
x volume -> split into z-shards
        |
        v
forward project each shard with TIGRE Ax
        |
        v
sum shard projections into one global residual
        |
        v
backproject shared residual into each shard with matched Atb
        |
        v
ADMM outer step + GMRES x-update + TV shrinkage + dual update
</pre>
<div class="note">
Use V3 when you want an exact full-data TIGRE-based solver, explicit z-sharding, and the dedicated hybrid or multi-GPU workflow.
Keep <code>V3 residency</code>, <code>V3 projection residency</code>, and <code>V3 vector cache</code> on <code>auto</code> for the
first run. On most workstation-class GPUs the planner prefers <code>device_tigre_hybrid</code>, not full resident solver state.
</div>
<div class="warn">
V3 often shifts the bottleneck from pure VRAM capacity to host RAM, GMRES basis storage, and host-to-device transfers. If the
preflight warns that host ADMM-GMRES state is large, lower <code>V3 GMRES restart</code>, shorten trial iteration counts, reduce the
volume grid or ROI, or use the default GPU-resident PDHG path instead of forcing V3 onto hardware that is RAM-limited.
</div>

<h3 id="tigre-zsharded-parameters">TIGRE Z-Sharded ADMM-GMRES Parameters</h3>
<table>
<tr><th>Parameter</th><th>What it controls</th><th>Range or valid values</th><th>Suggested starting value</th></tr>
<tr>
<td>Solver</td>
<td>Selects the dedicated V3 TIGRE z-sharded ADMM-GMRES path.</td>
<td><code>tigre_zsharded_admm_gmres</code>, <code>pdhg_gpu_resident</code>, <code>auto</code>, <code>admm</code>, <code>pdhg_low_memory</code>, <code>streaming_subset_tv</code>.</td>
<td>Choose <code>tigre_zsharded_admm_gmres</code> when you explicitly want the V3 solver. <code>auto</code> does not choose V3 for you.</td>
</tr>
<tr>
<td>lambda TV</td>
<td>TV regularization strength. Higher values suppress noise and streaks more aggressively but also smooth fine structure.</td>
<td>Positive float. Practical first sweep: about <code>1e-5</code> to <code>2e-3</code>, depending on voxel size and noise level.</td>
<td>Start at 0.001 for a generic first pass. If edges oversmooth, try 5e-4, 2e-4, or 1e-4. If the result is still noisy or streaky, try 0.002.</td>
</tr>
<tr>
<td>rho</td>
<td>ADMM penalty parameter linking the image gradient to the TV shrinkage variable.</td>
<td>Positive float.</td>
<td>Start at 0.05. If primal residual stays much larger than dual, try 0.07 to 0.1. If dual dominates or GMRES fights the TV penalty, try 0.02 to 0.04.</td>
</tr>
<tr>
<td>V3 ADMM iterations</td>
<td>Maximum number of outer ADMM iterations for the V3 solve.</td>
<td>1 to 100000 in the GUI.</td>
<td>Use 5 to 10 for a tuning run, 12 to 20 for a first serious production run, and go higher only when objective, residuals, and preview still improve.</td>
</tr>
<tr>
<td>Relative x-change tol.</td>
<td>Early stopping threshold based on relative change in the volume between iterations.</td>
<td>1e-12 to 1.0 in the GUI.</td>
<td>1e-5 is a good general starting value. Use 1e-4 for quick tests; use lower values only when you intentionally want a stricter stop rule.</td>
</tr>
<tr>
<td>Positivity</td>
<td>Clamps attenuation values to nonnegative after the x-update.</td>
<td>On or off.</td>
<td>On for normal absorption CT.</td>
</tr>
<tr>
<td>TV epsilon</td>
<td>Small smoothing term inside the isotropic TV norm.</td>
<td>Very small positive float.</td>
<td>1e-8. Change only for numerical experiments.</td>
</tr>
<tr>
<td>Projection batch size</td>
<td>Number of views processed per TIGRE call inside a projection window.</td>
<td>Positive integer.</td>
<td>On 24 GB GPUs, 16 to 64 is a conservative starting range. Increase only when VRAM headroom is clearly available and the preflight remains safe.</td>
</tr>
<tr>
<td>V3 z-shards</td>
<td>How many z-direction volume shards V3 splits the volume into.</td>
<td><code>auto</code>, 1, 2, 4, 8 in the GUI.</td>
<td><code>auto</code> first. On two GPUs, <code>auto</code> or 2 is a sensible first setting. Increase only when you need a smaller active shard working set and accept more overhead.</td>
</tr>
<tr>
<td>V3 residency</td>
<td>Which V3 residency family the planner should target: staged, streamed, hybrid, or full resident.</td>
<td><code>auto</code>, <code>staged_tigre</code>, <code>device_tigre</code>, <code>device_tigre_hybrid</code>, <code>device_tigre_streamed</code>, <code>device_tigre_resident</code>.</td>
<td><code>auto</code> first. Use <code>device_tigre_hybrid</code> only when you deliberately want the production hybrid path. Do not force <code>device_tigre_resident</code> unless the preflight proves it fits safely.</td>
</tr>
<tr>
<td>Require strict GPU residency</td>
<td>Rejects staged fallback when the native bridge is unavailable or unsafe.</td>
<td>On or off.</td>
<td>Leave off on a workstation if you want staged fallback to remain available. Turn it on only when you explicitly require the native V3 bridge behavior and prefer a hard failure over a staged fallback.</td>
</tr>
<tr>
<td>V3 VRAM safety</td>
<td>Fraction of currently free VRAM that the V3 planner is allowed to budget.</td>
<td>0.01 to 1.0 in the GUI.</td>
<td>0.80 is the default. Use about 0.75 on shared GPUs or fragmented desktops. Raise only on a dedicated GPU with well-understood headroom.</td>
</tr>
<tr>
<td>V3 min free VRAM GB</td>
<td>Minimum free VRAM reserve that the V3 planner insists on keeping per selected GPU.</td>
<td>0.0 and above in the GUI.</td>
<td>2.0 GB on a normal workstation. Use 3 to 4 GB when the GPU is shared or when long runs need extra safety.</td>
</tr>
<tr>
<td>V3 projection residency</td>
<td>Where measured projections and projection-space residuals live during V3 operator calls.</td>
<td><code>auto</code>, <code>full_stack_gpu</code>, <code>windowed_gpu</code>, <code>host_pinned</code>.</td>
<td><code>auto</code> first. Use <code>full_stack_gpu</code> only when the preflight says the full stack fits safely. Use <code>windowed_gpu</code> when full-stack projection residency does not fit. Reserve <code>host_pinned</code> for constrained or experimental cases.</td>
</tr>
<tr>
<td>V3 vector cache</td>
<td>Which hybrid volume-cache strategy V3 should prefer.</td>
<td><code>auto</code>, <code>off</code>, <code>full_current_vector</code>, <code>shard_group</code>, <code>lru</code>.</td>
<td><code>auto</code> first. <code>full_current_vector</code> is the preferred fast hybrid mode when it fits. <code>shard_group</code> is the tighter-memory fallback. Use <code>off</code> only when you intentionally want the streamed-style lowest-cache behavior.</td>
</tr>
<tr>
<td>V3 projection window</td>
<td>How many views are kept together in one V3 projection window when the planner cannot or should not keep the full stack on GPU.</td>
<td><code>auto</code> or a positive integer.</td>
<td><code>auto</code>. Override it only after the preflight shows that windowing is the limiting factor and you have a clear reason to force a smaller window.</td>
</tr>
<tr>
<td>V3 shard group slices</td>
<td>Advanced override for how many z slices are active in one hybrid shard-group cache block.</td>
<td><code>auto</code> or a positive integer.</td>
<td><code>auto</code>. Lower it only when the preflight or V3 cache metrics show that the automatic shard-group working set is still too large.</td>
</tr>
<tr>
<td>Require full V3 solver residency</td>
<td>Forbids hybrid or streamed fallback and insists that the complete V3 solver state fit on GPU.</td>
<td>On or off.</td>
<td>Leave off. Turn it on only when you are validating a fully resident V3 configuration and you are willing to let the run block if it does not fit.</td>
</tr>
<tr>
<td>V3 GMRES restart</td>
<td>Size of the GMRES Krylov basis before restart. Larger values can reduce stagnation but increase host RAM.</td>
<td>1 to 1000 in the GUI.</td>
<td>Use 6 to 12 on 24 GB workstation GPUs. Lower it if host RAM is the main limiter. Increase it if GMRES residuals stagnate and host RAM is still comfortable.</td>
</tr>
<tr>
<td>V3 GMRES max iter.</td>
<td>Maximum GMRES inner iterations allowed inside one ADMM x-update.</td>
<td>1 to 10000 in the GUI.</td>
<td>12 to 20 is a practical first range for tuning; 20 to 30 is reasonable for stricter runs. Raise it only if GMRES repeatedly hits the ceiling while residual remains high.</td>
</tr>
<tr>
<td>V3 GMRES tolerance</td>
<td>Relative residual target for the GMRES x-update.</td>
<td>1e-12 to 1.0 in the GUI.</td>
<td>Use 1e-4 for strict runs. For quick exploratory tuning, 1e-3 to 5e-3 is often enough because the outer ADMM loop is still far from finished.</td>
</tr>
<tr>
<td>V3 checkpoint every</td>
<td>How often the current V3 volume is saved as a checkpoint.</td>
<td>1 to 100000 in the GUI.</td>
<td>Use 1 to 3 when a run is risky or you are debugging. Use 3 to 5 or higher to reduce overhead on stable production runs.</td>
</tr>
<tr>
<td>V3 preview every</td>
<td>How often the requested MBIR preview slice is refreshed during the V3 run.</td>
<td>1 to 100000 in the GUI.</td>
<td>Use 1 to 3 while tuning. Use 5 to 10 to reduce GUI overhead on long runs.</td>
</tr>
<tr>
<td>GPU selection</td>
<td>Selects which CUDA device IDs V3 can use.</td>
<td><code>auto</code>, <code>all</code>, <code>single</code>, or comma-separated IDs such as <code>0,1</code>.</td>
<td><code>auto</code> for one GPU. Use <code>0,1</code> or <code>all</code> only when you intentionally want multi-GPU V3 and the selected devices are truly available.</td>
</tr>
<tr>
<td>Use TIGRE GPU acceleration</td>
<td>Enables TIGRE GPU forward/backprojection and FDK support.</td>
<td>On or off.</td>
<td>On. V3 is a TIGRE-based solver and this should remain enabled for normal operation.</td>
</tr>
</table>

<h3 id="tigre-zsharded-metrics">TIGRE Z-Sharded ADMM-GMRES Metrics and Graphs</h3>
<p>
V3 writes the standard <code>metrics/metrics.csv</code> file plus V3-specific counters and diagnostics such as
<code>v3_memory_plan.json</code>, <code>v3_operator_report.txt</code>, and the extra V3 metric plots. Core convergence plots should
trend downward or flatten. The transfer, operator-timing, cache, and buffer-pool plots are cumulative counters, so they normally
rise; judge their slope per iteration instead of expecting them to decrease.
</p>
<table>
<tr><th>Graph or metric</th><th>What it means</th><th>What healthy behavior looks like</th><th>What to change if it looks bad</th></tr>
<tr>
<td>Objective</td>
<td>Total MBIR objective: data fidelity plus the TV penalty term.</td>
<td>It should usually decrease quickly at first, then flatten into a slower tail.</td>
<td>If it rises strongly or oscillates, first re-check geometry and center. Then check lambda TV, rho, and whether the GMRES solve is too loose.</td>
</tr>
<tr>
<td>Full-data residual ||Ax-b||</td>
<td>Mismatch between the forward projection of the current volume and the measured attenuation data.</td>
<td>It should decrease or flatten. A slow tail is normal near the end of a stable run.</td>
<td>If it stays high or rises, check geometry, angle sign, center, preprocessing, and lambda TV before blaming the solver.</td>
</tr>
<tr>
<td>Data term</td>
<td>Half the squared full-data residual.</td>
<td>Should broadly follow the same trend as the full-data residual.</td>
<td>If it improves while the image looks over-smoothed, lower lambda TV. If it barely improves, re-check geometry or solver settings.</td>
</tr>
<tr>
<td>TV term</td>
<td><code>lambda_tv * TV(x)</code>.</td>
<td>It may go up or down; the key is whether the final balance with the data term gives a physically useful image.</td>
<td>If it dominates and the image looks too smooth, lower lambda TV. If it is tiny and the image is noisy, raise lambda TV modestly.</td>
</tr>
<tr>
<td>Relative change</td>
<td>Relative change in the volume between successive ADMM iterations.</td>
<td>It should fall and eventually stay small. A long shallow tail is common in V3.</td>
<td>If the image already looks stable and this is low, stop sooner next time. If it stays high, you likely need more ADMM iterations or a corrected geometry.</td>
</tr>
<tr>
<td>Primal residual</td>
<td>ADMM consistency between the gradient of the current image and the TV shrinkage variable.</td>
<td>It should trend downward toward the primal tolerance.</td>
<td>If primal remains much larger than dual, increase rho slightly or allow more ADMM iterations.</td>
</tr>
<tr>
<td>Dual residual</td>
<td>ADMM dual-variable change scaled by rho.</td>
<td>It should trend downward toward the dual tolerance.</td>
<td>If dual remains much larger than primal, decrease rho slightly or check whether lambda TV is too strong.</td>
</tr>
<tr>
<td>GMRES residual</td>
<td>Relative residual of the inner GMRES x-update.</td>
<td>It should fall inside each x-update and usually become easier or more stable as ADMM progresses.</td>
<td>If it stalls high, increase GMRES restart or max iterations, inspect the adjointness report, and consider lowering rho if the TV penalty is dominating the linear solve.</td>
</tr>
<tr>
<td>GMRES iterations</td>
<td>How many GMRES iterations were used in the current ADMM step.</td>
<td>Low counts are fine when residual is already low. Hitting the ceiling every time is a sign that the inner solve is being clipped.</td>
<td>If this keeps hitting the limit and GMRES residual stays high, raise GMRES max iter. or restart. If residual is already low, no change is needed.</td>
</tr>
<tr>
<td>Elapsed seconds</td>
<td>Cumulative wall-clock runtime of the solve.</td>
<td>Use it together with objective improvement to judge diminishing returns.</td>
<td>If runtime keeps growing while the image barely changes, shorten ADMM iteration count or relax preview/checkpoint cadence.</td>
</tr>
<tr>
<td>TIGRE operator seconds</td>
<td>Cumulative forward and backprojection kernel time inside the V3 operator.</td>
<td>It should increase roughly steadily. Compare the slope between runs, not the absolute direction.</td>
<td>If wall time is much larger than operator time, the run is transfer- or host-overhead-bound rather than pure projector-compute-bound.</td>
</tr>
<tr>
<td>Device transfer GiB</td>
<td>Cumulative host-to-device and device-to-host traffic, including projection traffic.</td>
<td>This always rises. Lower slope per iteration is better.</td>
<td>If the slope is very high, keep V3 residency and vector cache on auto, avoid forcing streamed behavior, consider more z-shards, or use a resident path only if the planner proves it fits.</td>
</tr>
<tr>
<td>Device shard cache</td>
<td>Cumulative cache hits and misses for the hybrid shard cache.</td>
<td>Hits growing relative to misses means cached shard reuse is helping.</td>
<td>If misses dominate badly, stay with auto or full-current-vector caching, or revisit shard count and VRAM headroom.</td>
</tr>
<tr>
<td>Device buffer pool</td>
<td>Cumulative device buffer reuses, allocations, and pool trims.</td>
<td>More reuses is better. Allocations and trims are expected, but extreme churn indicates little reusable headroom.</td>
<td>If trims and allocations dominate, reduce preview/checkpoint frequency first. Advanced users can compare against the YAML-only V3 buffer-pool knobs, but leave them at defaults unless profiling proves a benefit.</td>
</tr>
</table>

<h3 id="tigre-zsharded-tutorial">TIGRE Z-Sharded ADMM-GMRES Tutorial</h3>
<ol>
<li>Run FDK first and confirm orientation, center, geometry, and preprocessing look physically correct. V3 refines a reconstruction; it should not be your first geometry debugger.</li>
<li>Select Solver <code>tigre_zsharded_admm_gmres</code>. Remember that <code>auto</code> does not switch into V3 by itself.</li>
<li>Keep Use TIGRE GPU acceleration on and choose the GPUs you actually want V3 to use. On a dedicated two-GPU workstation, <code>0,1</code> or <code>all</code> is appropriate.</li>
<li>For a first V3 trial, keep <code>V3 z-shards</code>, <code>V3 residency</code>, <code>V3 projection residency</code>, and <code>V3 vector cache</code> on <code>auto</code>. Leave strict and full-residency checkboxes off unless you explicitly require those guarantees.</li>
<li>Use a conservative first tuning set: lambda TV around 0.001, rho 0.05, V3 ADMM iterations 5 to 10, GMRES restart 8 to 12, GMRES max iter. 12 to 20, and GMRES tolerance 1e-3 to 1e-4 depending on whether the run is exploratory or strict.</li>
<li>Set Projection batch size conservatively. On 24 GB GPUs, 16 to 64 is a safer first range than forcing very large batches.</li>
<li>Click Estimate Memory and read the V3 preflight. Accept <code>device_tigre_hybrid</code> or <code>device_tigre_resident</code> if the planner chooses them. Do not force resident mode when the preflight says it does not fit.</li>
<li>If the preflight warns that host ADMM-GMRES state is large, lower GMRES restart before touching exotic residency overrides. If the run is still too large, reduce the reconstruction grid or ROI.</li>
<li>Run a short MBIR test. Watch Objective, Data residual, Relative change, Primal residual, Dual residual, GMRES residual, and the MBIR Preview slice. V3 often improves quickly at first and then enters a long diminishing-return tail.</li>
<li>If GMRES residual stalls high, increase GMRES restart or max iter. If primal and dual residuals are strongly unbalanced, tune rho. If the image is too smooth, lower lambda TV before simply adding more iterations.</li>
<li>If V3 transfer or cache plots show heavy staging overhead, keep the residency settings on auto, avoid forcing streamed behavior, and compare different shard counts or projection batch sizes instead of assuming more iterations will help.</li>
<li>For a production run, increase ADMM iterations only while objective, residual, and preview still improve. Use V3 checkpoint every 3 to 5 and preview every 5 to 10 when you want less overhead than per-iteration saves.</li>
<li>After the run, inspect <code>metrics/metrics.csv</code>, <code>metrics/live_status.json</code>, <code>v3_memory_plan.json</code>, <code>v3_operator_report.txt</code>, and the saved plots to decide whether the run was convergence-limited, RAM-limited, or transfer-limited.</li>
</ol>

<h3 id="tigre-zsharded-faq">TIGRE Z-Sharded ADMM-GMRES FAQ</h3>
<h4>When should I use V3 instead of GPU-resident PDHG?</h4>
<p>Use V3 when exact TIGRE <code>Ax</code> plus matched <code>Atb</code> physics, explicit z-sharding, or the dedicated multi-GPU hybrid path matters more than keeping the whole solve resident on GPU. For most routine runs, <code>pdhg_gpu_resident</code> remains the default starting point.</p>

<h4>Does auto ever choose V3 for me?</h4>
<p>No. <code>auto</code> only switches among the original single-volume ADMM, low-memory PDHG, and streaming subset-TV solvers. Choose <code>tigre_zsharded_admm_gmres</code> explicitly when you want V3.</p>

<h4>Why does V3 use GMRES instead of CG?</h4>
<p>Because TIGRE <code>Ax</code> and matched <code>Atb</code> may not be numerically adjoint enough for the standard CG-style update used by the original single-volume ADMM solver. GMRES is more appropriate for that unmatched linear pair.</p>

<h4>Why did the planner choose device_tigre_hybrid instead of device_tigre_resident?</h4>
<p>That is the normal outcome on many workstation GPUs. Full resident V3 solver state includes the GMRES basis and can be much larger than the transient projector working set. Hybrid mode keeps solver vectors host-canonical while caching the currently active TIGRE data on GPU.</p>

<h4>What should I change first if host RAM pressure is high?</h4>
<p>Lower <code>V3 GMRES restart</code> first, run fewer trial ADMM iterations, and reduce the reconstruction grid or ROI if needed. Host GMRES basis storage is often the main RAM cost in V3.</p>

<h4>What should I change first if GMRES stagnates?</h4>
<p>Increase <code>V3 GMRES restart</code> or <code>V3 GMRES max iter.</code>, inspect geometry and the V3 adjointness report, and consider lowering <code>rho</code> if the TV penalty seems to dominate the x-update.</p>

<h4>Why do the transfer, cache, and buffer plots go up instead of down?</h4>
<p>Those are cumulative counters, not convergence residuals. They are supposed to increase. Compare the slope per iteration or compare one run against another; do not interpret them like the objective plot.</p>

<h4>Should I force device_tigre_resident?</h4>
<p>Usually no. Let the planner choose <code>auto</code> or accept <code>device_tigre_hybrid</code>. Force full resident mode only when the preflight proves that the complete solver state fits safely and you specifically need that guarantee.</p>

<h4>Why are the z-shards not independent slabs?</h4>
<p>Because every view sees all z-shards at once in cone-beam geometry. V3 therefore sums the shard forward projections into one global projection-space residual and sends that shared residual back into every shard. Independent slab solves would change the reconstruction physics.</p>

<h2 id="gpu-resident-pdhg">GPU-Resident PDHG Workflow</h2>
<p>
<code>pdhg_gpu_resident</code> is the second-generation TomoAnchor MBIR path. It is designed to keep the main solver state on
the selected NVIDIA GPU instead of repeatedly staging full solver arrays through CPU memory. The solver uses exact full-data
batching: each iteration processes all projection views in batches, accumulates the full data gradient, updates the TV duals,
then updates the volume. It does not update the volume inside individual projection batches.
</p>
<p>
In this mode, the legacy ADMM/CG controls, legacy Memory mode, Projection batch size, and Ordered subsets controls are hidden
because they do not drive the resident solver loop. The GUI writes <code>mbir.solver=pdhg_gpu_resident</code>,
<code>gpu_pdhg.enabled=true</code>, and <code>mbir.memory_mode=auto</code>. GPU-resident memory is controlled by GPU PDHG batch
views and GPU PDHG memory safety.
</p>
<div class="note">
Production default: use <code>gpu_pdhg.projector_backend=matched_voxel</code>. ASTRA was removed from the production
resident backend list after failing strict matched-adjoint checks. LEAP can remain available for experiments, but final
scientific runs should use only a backend that passes the adjointness guard.
</div>
<div class="warn">
True resident mode is intentionally strict. If a projector backend would copy full solver arrays to NumPy on the CPU,
TomoAnchor refuses to call it under the <code>pdhg_gpu_resident</code> name instead of pretending the run is resident.
</div>

<h3 id="gpu-resident-parameters">GPU-Resident PDHG Parameters</h3>
<table>
<tr><th>Parameter</th><th>What it controls</th><th>Range or valid values</th><th>Suggested initial value</th></tr>
<tr>
<td>Solver</td>
<td>Selects the GPU-resident PDHG solver path.</td>
<td><code>pdhg_gpu_resident</code>, <code>auto</code>, <code>admm</code>, <code>pdhg_low_memory</code>, <code>streaming_subset_tv</code>.</td>
<td><code>pdhg_gpu_resident</code> for the V2 resident workflow.</td>
</tr>
<tr>
<td>lambda TV</td>
<td>Regularization strength. Higher values reduce noise and streaks but can smooth edges and small structures.</td>
<td>Positive float. Practical first sweep: 1e-4 to 5e-3.</td>
<td>Start at 0.001. If the result is too smooth, try 5e-4 or 2e-4. If noisy, try 0.002.</td>
</tr>
<tr>
<td>Relative x-change tol.</td>
<td>Early stopping threshold based on relative volume change between iterations.</td>
<td>1e-12 to 1.0 in the GUI.</td>
<td>1e-5. Lower if you want more iterations before early stop; higher for quick tests.</td>
</tr>
<tr>
<td>Positivity</td>
<td>Clamps attenuation values to nonnegative after each primal update.</td>
<td>On or off.</td>
<td>On for normal absorption CT.</td>
</tr>
<tr>
<td>TV epsilon</td>
<td>Small smoothing value used in the isotropic TV norm.</td>
<td>0.0 to 1.0 in the GUI. Practical values are usually tiny.</td>
<td>1e-8. Change only for numerical experiments.</td>
</tr>
<tr>
<td>PDHG TV dual dtype</td>
<td>Storage type for the three resident TV dual arrays.</td>
<td><code>float16</code> or <code>float32</code>.</td>
<td><code>float16</code> for 24 GB GPUs and large volumes. Use <code>float32</code> when VRAM is ample or precision is suspect.</td>
</tr>
<tr>
<td>GPU PDHG iterations</td>
<td>Maximum number of resident PDHG iterations.</td>
<td>1 to 100000 in the GUI.</td>
<td>50 for a first production-style run. Use 80-150 if metrics and previews still improve.</td>
</tr>
<tr>
<td>GPU PDHG batch views</td>
<td>Projection views processed per GPU batch during exact full-data iterations.</td>
<td><code>auto</code> or a positive integer.</td>
<td><code>auto</code> first. On 24 GB RTX A5000-class GPUs, manual 16 or 32 is a conservative starting range.</td>
</tr>
<tr>
<td>GPU PDHG step safety</td>
<td>Safety multiplier for automatically estimated primal and dual step sizes.</td>
<td>1e-6 to 1.0 in the GUI.</td>
<td>0.95 if stable. Use 0.7-0.9 if objective, TV term, or relative change oscillates.</td>
</tr>
<tr>
<td>GPU PDHG power iterations</td>
<td>Number of startup power iterations used to estimate the operator norm.</td>
<td>1 to 1000 in the GUI.</td>
<td>5. Increase to 8-10 if the first iterations look unstable; reduce only for quick debug runs.</td>
</tr>
<tr>
<td>GPU PDHG checkpoint every</td>
<td>How often the current resident volume is copied out and saved as a checkpoint.</td>
<td>1 to 100000 in the GUI.</td>
<td>25 for normal runs. Use 5-10 while tuning or when long runs are at risk of interruption.</td>
</tr>
<tr>
<td>GPU PDHG preview every</td>
<td>How often the requested MBIR preview slice is copied from GPU to the GUI.</td>
<td>1 to 100000 in the GUI.</td>
<td>10 for normal runs. Use 3-5 while tuning; use larger values to reduce UI overhead.</td>
</tr>
<tr>
<td>GPU PDHG memory safety</td>
<td>Fraction of currently free VRAM allowed in the resident memory plan.</td>
<td>0.05 to 0.95 in the GUI.</td>
<td>0.70. Lower to 0.60 on shared or fragmented GPUs. Raise only on a dedicated GPU with headroom.</td>
</tr>
<tr>
<td>Require true GPU residency</td>
<td>Prevents full-volume CPU-staged projector paths from running under the resident solver name.</td>
<td>On or off.</td>
<td>On. Turn off only for explicit developer experiments, not production reconstruction.</td>
</tr>
<tr>
<td>Use NCCL for multi-GPU</td>
<td>Enables GPU-side collective reduction for multi-GPU resident gradients.</td>
<td>On or off.</td>
<td>On for Linux multi-GPU runs with NCCL available. Single-GPU Windows runs can leave it on harmlessly.</td>
</tr>
<tr>
<td>GPU selection</td>
<td>Selects which CUDA device IDs are visible to the run.</td>
<td><code>auto</code>, <code>all</code>, <code>single</code>, or comma-separated IDs such as <code>0,1</code>.</td>
<td><code>auto</code> for one GPU. Use <code>0,1</code> or <code>all</code> only when multi-GPU resident support and NCCL are available.</td>
</tr>
<tr>
<td>Primary GPU ID</td>
<td>Fallback single GPU ID used by the GUI selection helpers.</td>
<td>0 to 32 in the GUI.</td>
<td>0 unless you need to avoid a busy GPU.</td>
</tr>
</table>

<h3 id="gpu-resident-runbook">Recommended GPU-Resident Runbook</h3>
<ol>
<li>Run FDK first and confirm orientation, center, detector flips, and geometry look correct.</li>
<li>Open MBIR solver, choose <code>pdhg_gpu_resident</code>, keep batch views <code>auto</code>, TV dual dtype <code>float16</code>, and memory safety 0.70.</li>
<li>For a quick check, use MBIR extra binning or projection stride, 20-50 GPU PDHG iterations, and preview every 3-10 iterations.</li>
<li>If the image is too smooth, lower lambda TV before increasing iterations. If it is noisy, raise lambda TV or run more iterations.</li>
<li>If CUDA allocation fails, reduce GPU PDHG batch views first: try auto, 32, 16, 8, then 4. Also reduce volume size or close other GPU applications.</li>
<li>For final runs, save the config and inspect Metrics, MBIR Preview, Device Monitor, and the memory report written in the run folder.</li>
</ol>

<h2 id="memory">Memory Mode Guide</h2>
<table>
<tr><th>Memory mode</th><th>What it does</th><th>Recommended use</th></tr>
<tr>
<td>auto</td>
<td>Uses projection_streaming internally. The app also caps/reduces projection batch size when estimates indicate risk.</td>
<td>Recommended default. It is usually safer than a monolithic full-stack TIGRE call.</td>
</tr>
<tr>
<td>full_gpu</td>
<td>Calls TIGRE with the full projection stack for forward/backprojection.</td>
<td>Use for small or moderate reconstructions that clearly fit in GPU and system memory. Fastest simple path when it fits.</td>
</tr>
<tr>
<td>distributed_full_data</td>
<td>Splits exact full-data TIGRE operations across multiple selected GPUs using shared CPU buffers.</td>
<td>Legacy TIGRE mode. Use on multi-GPU workstations when you want exact full-data legacy ADMM/PDHG operations and have enough host RAM. Falls back when fewer than two GPUs or not enough RAM are available.</td>
</tr>
<tr>
<td>projection_streaming</td>
<td>Processes projection views in batches and accumulates backprojections or residuals.</td>
<td>Best general large-data mode. Tune Projection batch size to the largest value that fits VRAM.</td>
</tr>
<tr>
<td>ordered_subsets</td>
<td>Uses one interleaved subset of projections per ADMM iteration and scales the subset contribution toward the full data term.</td>
<td>Experimental acceleration/memory option for ADMM. It can be noisier per iteration. Legacy pdhg_low_memory and streaming_subset_tv use projection_streaming internally instead.</td>
</tr>
</table>
<p>
For legacy TIGRE solvers, Projection batch size is the most practical memory knob. If a CUDA allocation fails, reduce it.
If GPU utilization is low and VRAM has headroom, increase it. Batch size 1 is safest but can be slow.
</p>
<div class="note">
For <code>pdhg_gpu_resident</code>, the legacy Memory mode menu is hidden and left at <code>auto</code> in the saved config.
Resident memory is estimated from GPU PDHG batch views, TV dual dtype, volume size, projection shape, selected GPUs, and GPU PDHG memory safety.
Use the Memory Estimate button before Run MBIR to see the resident memory plan.
For <code>tigre_zsharded_admm_gmres</code>, the legacy Memory mode menu is also not the controlling knob. Use <code>V3 residency</code>,
<code>V3 projection residency</code>, <code>V3 vector cache</code>, <code>V3 z-shards</code>, and <code>Projection batch size</code>
instead, and read the V3 preflight before running.
</div>

<h2 id="warnings">Run Warnings and How to Respond</h2>
<p>When Run MBIR is pressed, the app estimates projection memory, volume memory, CPU working arrays, GPU working set, selected GPUs, and effective solver/memory mode.</p>
<table>
<tr><th>Warning or dialog</th><th>Meaning</th><th>Recommended response</th></tr>
<tr>
<td>Memory estimate unavailable: Validate metadata/geometry before running MBIR.</td>
<td>The app does not know detector shape or projection count yet.</td>
<td>Run Validate Metadata first.</td>
</tr>
<tr>
<td>Memory estimate unavailable: Set positive Nz, Ny, and Nx before running MBIR.</td>
<td>The volume grid is incomplete.</td>
<td>Set all reconstruction voxel counts to positive values.</td>
</tr>
<tr>
<td>GPU-resident PDHG preflight</td>
<td>The selected solver is <code>pdhg_gpu_resident</code>, so the dialog shows the resident memory plan instead of legacy ADMM/CG memory arrays.</td>
<td>Review per-GPU resident requirement, batch views, TV dual dtype, and memory safety budget. Continue if the estimate is within limits.</td>
</tr>
<tr>
<td>TIGRE z-sharded ADMM-GMRES preflight</td>
<td>The selected solver is <code>tigre_zsharded_admm_gmres</code>, so the dialog shows the V3 z-sharded memory and residency plan instead of the legacy single-volume estimate.</td>
<td>Review the chosen residency mode, host solver-state estimate, per-GPU working-set estimate, projection residency, vector cache policy, and the planner recommendations before continuing.</td>
</tr>
<tr>
<td>Resident PDHG estimate is within the configured memory limits</td>
<td>The memory planner did not find a critical VRAM problem, but Run MBIR still asks for confirmation.</td>
<td>Continue if the selected GPU is dedicated enough for the run. If other GPU apps are active, cancel and free VRAM first.</td>
</tr>
<tr>
<td>Estimated host V3 ADMM-GMRES state is large</td>
<td>GMRES basis storage and other V3 state will consume a large amount of system RAM even if VRAM looks acceptable.</td>
<td>Lower <code>V3 GMRES restart</code> first, shorten trial iteration counts, reduce the volume grid or ROI, or switch to GPU-resident PDHG if host RAM is the real limiter.</td>
</tr>
<tr>
<td>V3 strict GPU residency was requested, but the native device_tigre bridge is unavailable</td>
<td>The run was told not to fall back to staged TIGRE, but the native V3 bridge required for hybrid or resident mode is not available.</td>
<td>Build or install the native bridge, or clear <code>Require strict GPU residency</code> so staged fallback is allowed.</td>
</tr>
<tr>
<td>Requested device_tigre_resident does not fit safely</td>
<td>The planner estimates that full V3 solver residency exceeds usable per-GPU VRAM.</td>
<td>Do not force resident mode. Use <code>auto</code> or <code>device_tigre_hybrid</code>, increase z-shards only if the preflight suggests it helps, or move to GPUs with more VRAM.</td>
</tr>
<tr>
<td>Hybrid residency does not fit safely; falling back to streamed native mode</td>
<td>The preferred hybrid cache strategy could not fit within the configured V3 safety limits.</td>
<td>Leave residency on <code>auto</code>, consider more z-shards, smaller projection batches, or larger GPUs, and treat <code>device_tigre_streamed</code> as a lowest-VRAM fallback rather than the preferred production mode.</td>
</tr>
<tr>
<td>Estimated GPU-resident PDHG arrays exceed this GPU's total VRAM</td>
<td>The persistent resident arrays and transient batch buffers cannot fit on the selected GPU.</td>
<td>The run is blocked. Reduce volume size, crop, lower GPU PDHG batch views, or use a larger GPU.</td>
</tr>
<tr>
<td>Estimated GPU-resident PDHG arrays exceed the configured memory safety budget</td>
<td>The run may fit physically, but it exceeds the safety fraction of currently free VRAM.</td>
<td>Lower GPU PDHG batch views, keep TV dual dtype float16, free VRAM, or reduce GPU PDHG memory safety only if you accept less headroom.</td>
</tr>
<tr>
<td>Estimated GPU-resident PDHG arrays are close to currently free VRAM</td>
<td>The run is near the free-memory limit and may fail if another process allocates GPU memory.</td>
<td>Close other GPU applications or lower GPU PDHG batch views before starting.</td>
</tr>
<tr>
<td>Large MBIR memory request</td>
<td>The requested run is risky but not automatically blocked.</td>
<td>Read the estimates. For resident PDHG, first reduce GPU PDHG batch views or volume size. For TIGRE z-sharded ADMM-GMRES, first reduce GMRES restart, V3 ADMM test iterations, volume size, or z-shard working-set pressure. For the original single-volume TIGRE solvers, first fixes are Solver auto, projection_streaming, smaller batch, fewer voxels, crop, debug binning, projection stride, or existing_fdk.</td>
</tr>
<tr>
<td>MBIR memory request cannot run safely</td>
<td>A critical memory estimate says the run is likely to exceed safe RAM/GPU limits.</td>
<td>The run is blocked. For resident PDHG, reduce volume size, lower GPU PDHG batch views, or use a larger GPU. For TIGRE z-sharded ADMM-GMRES, reduce GMRES restart, reduce the reconstruction grid or ROI, use fewer GPUs only if a busy device is the problem, or accept hybrid instead of forced resident mode. For the original single-volume solvers, reduce volume/projection count, use streaming_subset_tv, close memory-heavy applications, or use a larger machine.</td>
</tr>
<tr>
<td>Auto solver will use low-memory PDHG</td>
<td>ADMM/CG is estimated too large for RAM, so auto selected PDHG.</td>
<td>Usually OK. Expect ADMM primal/dual residual graphs to be replaced by PDHG data/TV graphs.</td>
</tr>
<tr>
<td>Auto solver will use streaming subset-TV</td>
<td>ADMM and PDHG are estimated too large, so auto selected the smallest-footprint solver.</td>
<td>Usually OK for huge data. Expect more approximate/noisy iteration behavior. Use more iterations and inspect previews.</td>
</tr>
<tr>
<td>ADMM/CG CPU working arrays exceed safe physical RAM budget</td>
<td>ADMM needs too many full-volume arrays for installed RAM.</td>
<td>Use Solver auto or pdhg_low_memory, or reduce volume voxels.</td>
</tr>
<tr>
<td>Currently available system RAM is too low for TIGRE Atb transient allocation</td>
<td>Even if VRAM looks available, TIGRE also needs host RAM and page-locked buffers.</td>
<td>Close other applications, reduce volume, reduce projection count, or use a lower-memory solver.</td>
</tr>
<tr>
<td>Estimated TIGRE GPU working set is close to or above available free GPU memory</td>
<td>The selected batch/full call may not fit in VRAM.</td>
<td>Close GPU applications, reduce projection batch size, reduce volume, or choose a GPU with more free VRAM.</td>
</tr>
<tr>
<td>Even one projection per TIGRE batch is estimated to exceed this GPU's total memory</td>
<td>The requested volume is too large for that GPU even with maximum streaming.</td>
<td>Reduce volume dimensions or crop the reconstruction region.</td>
</tr>
<tr>
<td>Projection streaming batch size will be capped or reduced automatically</td>
<td>The app will lower batch size to avoid accidentally making a full-stack call or exceeding estimates.</td>
<td>Accept it unless you have measured that a larger batch is safe.</td>
</tr>
<tr>
<td>Projection batch size 1 is memory-safe but can underutilize the GPU</td>
<td>You are using the safest but slowest batch size.</td>
<td>Increase batch size if VRAM has room and you want better throughput.</td>
</tr>
<tr>
<td>FDK initialization requires a monolithic TIGRE allocation</td>
<td>FDK init may not fit even though MBIR projection streaming would.</td>
<td>Use existing_fdk from a saved .npy file, or zeros initialization for a memory-robust run.</td>
</tr>
<tr>
<td>Selected GPU memory could not be queried with nvidia-smi</td>
<td>The app cannot estimate current VRAM availability.</td>
<td>Install/repair NVIDIA driver tools or proceed conservatively with smaller batches.</td>
</tr>
<tr>
<td>Distributed full-data mode requested, but fewer than two GPUs are selected</td>
<td>distributed_full_data needs multiple GPUs.</td>
<td>Use GPU selection all or 0,1 on a multi-GPU machine; otherwise use full_gpu or projection_streaming.</td>
</tr>
<tr>
<td>Large center-offset search</td>
<td>The center search will reconstruct many preview slices.</td>
<td>Use a coarser step first, then fine search around the best shift.</td>
</tr>
<tr>
<td>Folder contains TIFFs when exporting drift-corrected transmission</td>
<td>The selected output folder already has TIFF files.</td>
<td>Continue only if overwriting files with the export prefix is acceptable.</td>
</tr>
<tr>
<td>Busy</td>
<td>A processing or reconstruction task is already running.</td>
<td>Wait or press Cancel and let the current safe checkpoint finish.</td>
</tr>
</table>

<h2 id="convergence">Metrics and Convergence</h2>
<h3 id="metric-graphs">MBIR Metrics Graphs</h3>
<p>The Metrics tab shows core MBIR graphs plus optional solver-specific graphs when those values exist, including V3 GMRES and hybrid transfer/cache/timing diagnostics. Log-scaled plots are expected to trend downward or flatten.</p>
<p>
For <code>pdhg_gpu_resident</code>, CG is not used, so CG residual and ADMM residual curves are not the main diagnostics.
Use Objective, Full-data residual, Data fidelity, TV penalty, Relative volume change, iteration time, and MBIR Preview.
Some TV-term movement is normal because PDHG balances data fit and TV regularization rather than minimizing each term separately.
</p>
<p>
For <code>tigre_zsharded_admm_gmres</code>, the main convergence signals are Objective, Full-data residual, Relative change, Primal
residual, Dual residual, and GMRES residual. The V3 operator-seconds, transfer, cache, and buffer-pool graphs are cumulative
performance counters; they should usually rise, and the meaningful quantity is their slope per iteration rather than their direction.
</p>
<table>
<tr><th>Graph</th><th>Meaning</th><th>How to evaluate it</th></tr>
<tr>
<td>Objective</td>
<td>Data fidelity plus lambda TV penalty.</td>
<td>Should generally decrease or stabilize. Ordered subsets and streaming updates can be noisier; look at the trend.</td>
</tr>
<tr>
<td>Full-data residual ||Ax-b||</td>
<td>Mismatch between forward projection of current volume and measured attenuation data.</td>
<td>Should decrease or flatten. If it increases strongly, check geometry, center, angle sign, lambda TV, and step safety.</td>
</tr>
<tr>
<td>Relative volume change</td>
<td>How much x changes from one iteration to the next.</td>
<td>Convergence is indicated when this becomes small and stays small, especially below Relative x-change tol.</td>
</tr>
<tr>
<td>ADMM primal residual</td>
<td>ADMM consistency between image gradient and TV shrinkage variable.</td>
<td>Used by legacy ADMM and V3. It should move toward Primal tolerance.</td>
</tr>
<tr>
<td>ADMM dual residual</td>
<td>ADMM dual-variable change scaled by rho.</td>
<td>Used by legacy ADMM and V3. It should move toward Dual tolerance. If primal and dual are very unbalanced, rho may need tuning.</td>
</tr>
<tr>
<td>CG residual</td>
<td>Relative residual of the inner conjugate-gradient solve.</td>
<td>Legacy single-volume ADMM only. If high at every iteration, increase Inner CG iterations or use a stricter CG tolerance.</td>
</tr>
<tr>
<td>GMRES residual</td>
<td>Relative residual of the inner GMRES solve used by TIGRE z-sharded ADMM-GMRES.</td>
<td>V3 only. If it stalls high, increase V3 GMRES restart or max iter., inspect geometry and adjointness diagnostics, and consider lowering rho if the TV penalty dominates.</td>
</tr>
<tr>
<td>GMRES iterations</td>
<td>Inner GMRES iteration count used in the current V3 ADMM step.</td>
<td>V3 only. If this repeatedly hits the configured ceiling and GMRES residual is still high, raise the GMRES limit or restart size.</td>
</tr>
<tr>
<td>Data fidelity term</td>
<td>0.5 ||Ax-b||^2 for PDHG/Subset-TV display.</td>
<td>Should decrease or stabilize. If it fights the TV term, tune lambda TV.</td>
</tr>
<tr>
<td>TV penalty term</td>
<td>lambda times total variation of the volume.</td>
<td>Can increase or decrease depending on the update. Too high lambda may oversmooth; too low lambda may leave streaks/noise.</td>
</tr>
<tr>
<td>Iteration time</td>
<td>Seconds spent per iteration.</td>
<td>Use to compare memory modes, batch sizes, and GPU selection.</td>
</tr>
<tr>
<td>V3 operator seconds</td>
<td>Cumulative V3 forward and backprojection kernel time.</td>
<td>V3 only. Compare the slope between runs. If wall time is much larger than operator time, staging and host overhead dominate.</td>
</tr>
<tr>
<td>V3 device transfer GiB</td>
<td>Cumulative host/device transfer volume, including projection traffic.</td>
<td>V3 only. This should rise. A lower slope per iteration is better.</td>
</tr>
<tr>
<td>V3 device shard cache</td>
<td>Cumulative hybrid shard-cache hits and misses.</td>
<td>V3 only. Hits should grow relative to misses when the cache policy is helping.</td>
</tr>
<tr>
<td>V3 device buffer pool</td>
<td>Cumulative device buffer reuses, allocations, and pool trims.</td>
<td>V3 only. Reuse is good; heavy allocation and trim churn suggests limited reusable headroom.</td>
</tr>
</table>
<pre>
Good convergence pattern:
Objective          \________
Data residual      \_______
Relative change       \____
Preview slices: visible changes early, then subtle refinement

Warning pattern:
Objective          /\/\/\/\
Residual           rising
Preview slices: strong oscillation or growing artifacts
</pre>

<h3 id="fast-metrics">Fast Workflow Metrics Tab</h3>
<p>
For the fast workflow, the Metrics tab has a category menu. It updates from files while the run progresses, so a table or
plot can appear as soon as its CSV or preview image is written. Image displays in this tab use the same left-panel histogram,
zoom, and pan controls as the other image tabs.
</p>
<table>
<tr><th>Metrics category</th><th>What is displayed</th><th>How to read it</th></tr>
<tr>
<td>FDK sweep</td>
<td>A filter selector, candidate preview images for that filter, and the scores.csv table.</td>
<td>The highlighted row is the filter used for full-resolution FDK. score_total is a cost, so lower is better, but visual sharpness and feature preservation should still be inspected.</td>
</tr>
<tr>
<td>Make prior</td>
<td>A display selector for Selected prior, Confidence, Difference, Support mask, Selected prior normalized, and FDK normalized; a candidate-metrics graph; and prior_metrics.csv table.</td>
<td>The highlighted table row is the selected candidate. The graph helps show which TV strength reduced background noise while preserving edges and anchor consistency.</td>
</tr>
<tr>
<td>MBIR</td>
<td>Live iteration graphs and a metrics table from the current run or metrics/metrics.csv for standard full MBIR.</td>
<td>Use this for standard MBIR objective, residual, TV, relative-change, and solver-specific plots such as ADMM residuals, CG behavior, V3 GMRES, and V3 hybrid device activity when available.</td>
</tr>
<tr>
<td>MBIR-lite</td>
<td>Live iteration graphs and a metrics table from the current run or fast_recon/mbir_lite/metrics.csv.</td>
<td>Look for objective/data terms and relative_change to decrease or flatten. QC residual should not worsen sharply if QC anchors are available.</td>
</tr>
<tr>
<td>QC report</td>
<td>QC preview panel, residual bar plot, and qc_metrics.csv table.</td>
<td>Held-out QC anchors are the independent check. Lower residual is better. A visually nicer image is suspect if held-out residuals become much worse.</td>
</tr>
</table>

<h3 id="qc-report-reading">How to Read QC Report</h3>
<p>
The QC report compares three volumes on anchor projections: the selected FDK, the selected Prior, and the final MBIR-lite
result. The table and bar graph report normalized projection residuals, so lower values are better.
</p>
<table>
<tr><th>What to compare</th><th>What it means</th><th>How to interpret it</th></tr>
<tr>
<td>Final vs FDK on tune anchors</td>
<td>Shows whether MBIR-lite improved projection consistency on the anchor views used for tuning.</td>
<td>If Final is clearly lower than FDK, the fast workflow is improving data fit rather than just changing appearance.</td>
</tr>
<tr>
<td>Final vs FDK on QC anchors</td>
<td>Shows whether the improvement also holds on independent held-out anchor views.</td>
<td>This is the most important comparison. If Final improves on tune anchors but becomes much worse on QC anchors, treat the run as suspicious or over-tuned.</td>
</tr>
<tr>
<td>Prior vs FDK</td>
<td>Shows how much the conservative prior alone helped before MBIR-lite refinement.</td>
<td>A small improvement is normal. The prior is meant to be cautious, not the final answer.</td>
</tr>
<tr>
<td>QC bar annotation</td>
<td>Percent change of the QC residual relative to the matching tune residual for the same volume.</td>
<td>Values near 0 percent mean held-out QC behaves similarly to tune. Positive values mean QC residual is lower than tune. Negative values mean QC is worse than tune.</td>
</tr>
<tr>
<td>Preview panel difference images</td>
<td>Prior - FDK, Final - Prior, and Final - FDK show where each stage changed the reconstruction.</td>
<td>Sparse or structure-following differences are expected. Large broad changes with worse QC residuals can indicate oversmoothing, bias, or geometry problems.</td>
</tr>
</table>
<p>
The preview panel tiles are auto-scaled individually for readability, so compare patterns and structure more than raw
brightness between tiles.
</p>

<h3 id="make-prior-metrics">Make Prior Metrics Graph and Table</h3>
<p>
The Make Prior graph plots candidate metrics versus TV strength. Each point is one candidate from Prior TV weights.
The table shows the same values and is updated live after each candidate finishes. Candidate scoring can take time because
the app forward-projects the candidate onto tune anchors and compares it with measured anchor projections.
</p>
<table>
<tr><th>Graph or table field</th><th>How it is evaluated</th><th>What to prefer</th></tr>
<tr>
<td>background_noise</td>
<td>MAD-based noise estimate measured in background voxels outside the support mask. If no outside support exists, a high-pass residual is used.</td>
<td>Lower is cleaner, but only after the candidate passes edge, correction, and anchor-residual checks. Very low noise with poor edges can mean oversmoothing.</td>
</tr>
<tr>
<td>edge_retention</td>
<td>Median gradient magnitude in the candidate divided by the FDK gradient magnitude on the strongest FDK edges.</td>
<td>Closer to 1 means edges are preserved. Values below min_edge_retention fail the conservative check.</td>
</tr>
<tr>
<td>correction_fraction</td>
<td>Total absolute change from FDK inside the support mask, divided by total absolute FDK signal inside the support mask.</td>
<td>Lower means the prior changed the FDK conservatively. Values above max_correction_fraction fail.</td>
</tr>
<tr>
<td>anchor_residual_ratio</td>
<td>Tune-anchor projection residual for the candidate divided by the baseline FDK tune-anchor residual.</td>
<td>Values near or below 1 mean the prior remains at least as projection-consistent as FDK on tune anchors. Values above max_anchor_residual_ratio fail.</td>
</tr>
<tr>
<td>accepted</td>
<td>True only if anchor_residual_ratio, edge_retention, and correction_fraction all pass their thresholds.</td>
<td>The selected candidate normally comes from accepted rows. If no row is accepted, the weakest TV strength is selected as a fallback.</td>
</tr>
<tr>
<td>strength</td>
<td>The TV weight that generated the candidate.</td>
<td>Use the weakest value that removes enough noise without losing fine structure. A single value such as 0.005 is valid when prior experience supports it.</td>
</tr>
<tr>
<td>chosen_by_fallback</td>
<td>Appears when no candidate passed all conservative checks and the app chose the weakest TV candidate.</td>
<td>Treat this as a warning to inspect images and thresholds before trusting MBIR-lite strongly.</td>
</tr>
</table>

<h3 id="mbir-lite-metrics">MBIR-lite Metrics Graphs</h3>
<table>
<tr><th>Graph</th><th>Meaning</th><th>How to evaluate it</th></tr>
<tr>
<td>objective_total</td>
<td>Total fast objective, including weighted data fit, TV term, and prior-anchor term.</td>
<td>Should generally decrease or stabilize. Ordered subsets can make it bumpy.</td>
</tr>
<tr>
<td>data_weighted</td>
<td>Weighted projection-data mismatch for the current MBIR-lite volume.</td>
<td>Should trend down or flatten. If it rises strongly, check geometry, weights, batch/subset settings, and prior strength.</td>
</tr>
<tr>
<td>tv_term</td>
<td>TV regularization contribution during MBIR-lite.</td>
<td>Higher values indicate more texture/edge variation. If the final is noisy, lambda TV may be too low; if it is smooth, lambda TV may be too high.</td>
</tr>
<tr>
<td>prior_anchor_term</td>
<td>Confidence-weighted penalty pulling the volume toward the selected prior.</td>
<td>Should not dominate the reconstruction. If the final looks too much like an oversmoothed prior, reduce rho prior.</td>
</tr>
<tr>
<td>qc_anchor_residual</td>
<td>Residual on held-out QC anchors when available.</td>
<td>This is the independent check. It should decrease or at least not worsen sharply compared with FDK/prior QC residuals.</td>
</tr>
<tr>
<td>relative_change</td>
<td>How much the volume changes from one sweep to the next.</td>
<td>Smaller values mean the run is settling. If it remains large, use more sweeps or safer step settings.</td>
</tr>
<tr>
<td>elapsed_s</td>
<td>Elapsed runtime in seconds.</td>
<td>Use it to compare batch size, subsets, and GPU settings.</td>
</tr>
</table>

<h3 id="center-metrics">Center-Search Metrics Graph</h3>
<p>
After Run Automatic Search, the Metrics tab plots selected center-shift metric versus shift. A vertical line marks the currently selected preview,
and a highlighted point marks the automatic recommendation. The best shift should also look sharp and symmetric in the Preview tab.
</p>

<h2 id="tutorial">Full Tutorial</h2>
<ol>
<li>Select Projection folder, Flat/reference folder, optional Dark folder, Metadata CSV or folder, and Output folder.</li>
<li>Click Load Metadata CSV. Confirm the filename, angle, optional radian, and shift columns.</li>
<li>Click Validate Metadata. Check the Validation tab for missing files, angle range, and shift values. Detector rows/columns should fill automatically.</li>
<li>Click Preview Raw Projection. Use Projection preview index to inspect early, middle, and late views.</li>
<li>Keep Use flat correction on. Keep Negative log on for raw intensity data. Keep Clip transmission and Set negative attenuation to zero on for a first pass.</li>
<li>Set binning/crop if needed. For first production geometry, keep binning 1 and crop only obvious bad borders. For fast tests, use binning 2 or 4.</li>
<li>Click Compute Preprocessed Preview Stack. Inspect Raw, Averaged flat field, Flat-field corrected projection, and Attenuation projection.</li>
<li>Adjust Image display levels with Auto 1-99%, Full Range, histogram handles, and zoom. These are display-only.</li>
<li>Enter geometry: DSD, DSO, effective pixel size, voxel sizes, and Nz/Ny/Nx. Start with native isotropic voxel size if memory allows.</li>
<li>Run Automatic Search for center offset with a coarse range. Inspect previews and the metric curve. Apply the automatic or selected best shift.</li>
<li>If needed, run Fine Search Around Selected Shift and apply the refined center.</li>
<li>If metadata has drift shifts, enable Use drift correction, choose drift stage, and confirm X/Y shift signs with preprocessing preview or exported drift-corrected transmission TIFFs.</li>
<li>Run FDK. Inspect Tomogram View in axial, coronal, and sagittal orientations. If the volume is mirrored, transposed, blurred, or doubled, fix geometry/alignment before MBIR.</li>
<li>For the default resident workflow, start with Solver <code>pdhg_gpu_resident</code>, lambda TV 0.001, Positivity on, GPU PDHG batch views auto, and a modest GPU PDHG iteration count such as 20-50 for a trial.</li>
<li>For the dedicated TIGRE V3 workflow, choose Solver <code>tigre_zsharded_admm_gmres</code>, keep V3 residency, projection residency, vector cache, and z-shards on <code>auto</code>, and start with 5-10 V3 ADMM iterations plus moderate GMRES settings such as restart 8-12 and max iter. 12-20.</li>
<li>For a large full-resolution run, use existing_fdk if you already have a saved FDK .npy. This avoids rerunning monolithic FDK inside MBIR.</li>
<li>Click Run MBIR. Read the memory preflight dialog. For GPU-resident PDHG, check the per-GPU resident memory requirement, batch views, and memory safety budget. For TIGRE z-sharded ADMM-GMRES, check the chosen residency mode, host solver-state estimate, per-GPU working set, projection residency, and planner recommendations.</li>
<li>During MBIR, watch Progress / Log, Metrics, Device Monitor, and MBIR Preview. Use MBIR Preview view/slice controls to request the slice you care about.</li>
<li>Evaluate convergence with Objective, Data residual, Relative volume change, solver-specific residuals, and visual preview stability. For V3, treat GMRES residual as a first-class metric and treat transfer/cache plots as cumulative performance counters.</li>
<li>Inspect the final Tomogram View and MBIR Preview. The output run folder contains saved config, diagnostics, logs, FDK/MBIR volumes, metrics, and plots according to logging settings.</li>
</ol>

<h2 id="fast-tutorial">Fast Anchor-Guided Tutorial</h2>
<ol>
<li>Load the main sparse or low-exposure dataset in Dataset input, Metadata, Preprocessing, Geometry, and Alignment exactly as you would for a normal FDK/MBIR run.</li>
<li>Run Validate Metadata for the main dataset. Confirm detector rows/columns, filename matching, angle range, and optional drift columns.</li>
<li>Use Preview Raw Projection and Compute Preprocessed Preview Stack to confirm the main projections, flats, darks, negative log, crop, flips, and drift settings.</li>
<li>Enter geometry and center alignment. For a new sample, run a normal FDK first if practical. The fast workflow assumes the geometry conventions are already plausible.</li>
<li>Open Fast anchor-guided reconstruction. Turn on Enable fast anchor workflow and Use high-exposure anchor dataset.</li>
<li>Select Anchor projections, Anchor flat/reference, optional Anchor dark, and Anchor metadata CSV. Use Anchor drift file only if you have a separate drift CSV for anchors.</li>
<li>Keep Inherit main preprocessing and Inherit main alignment on for the first attempt. This keeps binning, crop, orientation, center, and drift conventions consistent.</li>
<li>If exposure times are known, enter Main exposure s and Anchor exposure s. Otherwise keep them blank and leave Anchor weight multiplier at 1.0.</li>
<li>Use default split values first: Recon anchor count 0 auto, Tune anchor count 6, QC anchor count 6, Use tune anchors in MBIR-lite on, Use QC anchors in MBIR-lite off.</li>
<li>Use default FDK sweep values first: lowres factor 2 and filters ram_lak, shepp_logan, cosine, hann, hamming.</li>
<li>Use default prior values first: Prior TV weights 0.005, 0.01, 0.02, 0.04. These are intentionally weak because the prior should not erase real structure.</li>
<li>Use default MBIR-lite values first: 5 sweeps, batch size 32, subsets 8, lambda TV 1.0e-4, rho prior 0.05.</li>
<li>Click Run Fast. Watch Progress / Log. Long TIGRE FDK or forward projection calls may not update the GUI until the current call returns.</li>
<li>After the run, inspect fast_recon/fdk_sweep/scores.csv and best_filter.yaml. The selected filter should make physical sense and should not be chosen only because it over-smoothed the volume.</li>
<li>Inspect fast_recon/prior/prior_preview.png, prior_difference_preview.png, and prior_confidence_preview.png. The prior should remove noise conservatively while keeping edges.</li>
<li>Inspect fast_recon/mbir_lite/mbir_lite_preview.png and the final volume in Tomogram View. Compare final_minus_fdk.npy and final_minus_prior.npy when diagnosing changes.</li>
<li>Open fast_recon/qc/report.md. Compare FDK, prior, and final residuals on tune anchors and QC anchors. The QC anchors are the independent held-out check.</li>
<li>If the final looks too prior-like, reduce rho prior or remove stronger Prior TV weights. If it remains noisy, increase sweeps or lambda TV slightly. Change one thing at a time.</li>
<li>For stage-by-stage work, run FDK Sweep first, then set Resume run folder to that run and click Make Prior, Run MBIR-lite, or QC Report.</li>
</ol>

<h2 id="yaml">Advanced YAML-Only Options</h2>
<p>
Some config fields are not exposed in the left-side GUI but can be saved, loaded, and edited in YAML. Most users do not need these for routine operation.
</p>
<table>
<tr><th>Config key</th><th>Meaning</th><th>Guidance</th></tr>
<tr><td>preprocessing.max_transmission_for_log</td><td>Upper clip used before -log.</td><td>Usually match Transmission max.</td></tr>
<tr><td>preprocessing.truncation_correction</td><td>Enables symmetric detector extension for truncated projections.</td><td>Experimental. Use only when object extends beyond detector horizontally.</td></tr>
<tr><td>preprocessing.truncation_extension_fraction</td><td>Fraction of detector columns added to each side for truncation correction.</td><td>Default 0.1. Larger values add more padding.</td></tr>
<tr><td>geometry.detector_pixel_size_mm</td><td>Explicit detector pixel size vertical/horizontal in mm.</td><td>If both are set, this overrides effective pixel derived from DSD/DSO.</td></tr>
<tr><td>geometry.origin_offset_mm</td><td>Volume origin offset z/y/x in mm.</td><td>Use only with known scanner geometry offsets.</td></tr>
<tr><td>geometry.angle_units, angle_start, angle_end, endpoint_included, angle_direction, angle_file</td><td>Generate angles from config instead of metadata in lower-level workflows.</td><td>The GUI pipeline normally uses validated metadata angles.</td></tr>
<tr><td>geometry.fdk_filter</td><td>TIGRE FDK filter name.</td><td>Default ram_lak. Change only for deliberate FDK experiments.</td></tr>
<tr><td>alignment.center_offset_method</td><td>detector_offset or image_shift.</td><td>GUI center correction uses detector_offset.</td></tr>
<tr><td>alignment.shift_interpretation_sign</td><td>Global sign multiplier for drift shifts.</td><td>Advanced sign-convention correction.</td></tr>
<tr><td>alignment.shift_interpolation_order</td><td>Spline interpolation order for drift shifting.</td><td>Default 1 is linear and robust.</td></tr>
<tr><td>alignment.shift_boundary_mode</td><td>Boundary fill mode for drift shifting.</td><td>Default nearest avoids introducing zeros at edges.</td></tr>
<tr><td>mbir.tv_type</td><td>TV model label.</td><td>Currently isotropic_3d is the implemented mode.</td></tr>
<tr><td>mbir.save_every</td><td>Iteration interval for standard MBIR checkpoint saves and live preview refresh.</td><td>Default 5. Every save updates mbir/mbir_final_volume.npy and the current MBIR metrics/preview files so the run can be monitored and restarted from the latest checkpoint if needed.</td></tr>
<tr><td>mbir.pdhg_power_iterations</td><td>Power iterations used to estimate PDHG operator norm.</td><td>More iterations improve step estimate but add startup time.</td></tr>
<tr><td>mbir.pdhg_step_safety</td><td>PDHG step-size safety factor.</td><td>Default 0.95. Lower if PDHG oscillates.</td></tr>
<tr><td>mbir.pdhg_theta</td><td>PDHG extrapolation parameter.</td><td>Default 1.0. Change only for solver experiments.</td></tr>
<tr><td>mbir.pdhg_chunk_slices</td><td>Number of z slices processed per TV chunk.</td><td>Lower reduces temporary RAM; higher may be faster.</td></tr>
<tr><td>mbir.subset_tv_power_iterations</td><td>Power iterations for Subset-TV data step estimate.</td><td>More iterations improve estimate but add startup time.</td></tr>
<tr><td>mbir.use_weights, weight_mode, weight_file, photon_count_based_weights, flat_intensity_based_weights</td><td>Future or experimental weighting controls.</td><td>Leave off unless the implementation you are using explicitly supports your weighting path.</td></tr>
<tr><td>zsharded_admm.shards_per_gpu, reserve_vram_gb</td><td>Advanced V3 planner knobs for shard placement and extra VRAM headroom.</td><td>Leave at defaults unless you are tuning cluster hardware or debugging an edge memory case.</td></tr>
<tr><td>zsharded_admm.max_cached_volume_vectors, projection_window_views, shard_group_slices</td><td>Advanced V3 cache and window sizing overrides beyond the GUI auto settings.</td><td>Use <code>auto</code> first. Override only after reading <code>v3_memory_plan.json</code> and confirming a specific bottleneck.</td></tr>
<tr><td>zsharded_admm.reuse_device_buffers, trim_memory_pool_at_phase_boundaries, free_memory_pool_each_shard</td><td>Controls CuPy/native-bridge buffer reuse and pool flushing for V3.</td><td>Defaults favor safety. Change only for deliberate performance experiments and compare the V3 buffer-pool plots before keeping the change.</td></tr>
<tr><td>zsharded_admm.prefer_full_projection_stack_on_gpu, prefer_full_current_vector_cache, allow_hybrid_solver_state</td><td>Planner preferences for projection residency and hybrid cache strategy.</td><td>Leave the defaults unless the V3 preflight and metrics show a specific reason to force a different behavior.</td></tr>
<tr><td>zsharded_admm.pinned_host_staging, overlap_staging_and_tigre, metrics_every</td><td>Advanced V3 staging/performance knobs and metric cadence.</td><td>Defaults are good for production. Increase <code>metrics_every</code> only to reduce overhead on very long runs.</td></tr>
<tr><td>zsharded_admm.max_adjointness_warning, run_operator_parity_tests, fail_on_operator_parity_error, max_forward_parity_error, max_backprojection_parity_error</td><td>V3 operator-diagnostic and developer safety controls.</td><td>Keep defaults for production. Enable parity tests only when validating backend changes, new hardware, or a new build of the native bridge.</td></tr>
<tr><td>gpu_pdhg.projector_backend</td><td>Resident projector backend used by <code>pdhg_gpu_resident</code>.</td><td>Default <code>matched_voxel</code>. Use this for production. <code>leap_torch</code> is experimental and guarded. <code>astra</code> is rejected for production resident PDHG.</td></tr>
<tr><td>gpu_pdhg.exact_full_data, ordered_subset_mode</td><td>Controls whether resident PDHG uses exact full-data batching or an approximate subset mode.</td><td>Defaults true and false. Keep these defaults; ordered-subset resident PDHG is intentionally not enabled for production.</td></tr>
<tr><td>gpu_pdhg.primal_dtype, projection_dtype, data_dual_dtype</td><td>Device array dtypes for resident volume, projection buffers, and projection data duals.</td><td>Defaults float32. Change only for deliberate numerical or memory experiments.</td></tr>
<tr><td>gpu_pdhg.theta, tau, sigma</td><td>PDHG extrapolation and optional manual step sizes.</td><td>Default theta 1.0 and automatic tau/sigma from power iteration. Leave tau and sigma unset unless you are doing solver research.</td></tr>
<tr><td>gpu_pdhg.metrics_every, min_free_vram_gb, cluster_mode</td><td>Metric cadence, minimum free VRAM guard, and headless/cluster behavior hooks.</td><td>Defaults 1, 2.0 GB, and false. Increase metrics_every to reduce metric overhead on very long runs.</td></tr>
<tr><td>gpu_pdhg.allow_hybrid_staging, require_true_residency</td><td>Controls whether a host-staged projector can masquerade as resident.</td><td>Defaults false and true. Keep production runs strict; host-staged TIGRE is not labeled true resident.</td></tr>
<tr><td>gpu_pdhg.require_projector_adjointness, max_adjointness_error, allow_experimental_projector</td><td>Safety guard for experimental resident projector backends.</td><td>Defaults true, 1e-2, and false. Do not disable unless you are explicitly testing an experimental projector.</td></tr>
<tr><td>gpu_pdhg.leap_geometry_mode, leap_adjointness_trials</td><td>LEAP resident projector geometry mode and adjointness-test repetitions.</td><td>Defaults modular and 3. LEAP is experimental until it passes the configured adjointness guard for your geometry.</td></tr>
<tr><td>anchors.enabled</td><td>Enables the separate anchor dataset for the fast workflow.</td><td>Default false in the sample config; true in fast_recon_config.yaml.</td></tr>
<tr><td>anchors.input.projection_folder, flat_folder, dark_folder, metadata_path</td><td>Anchor-specific projection, reference, dark, and metadata inputs.</td><td>Use anchor acquisition files, not the main dataset files.</td></tr>
<tr><td>anchors.preprocessing.inherit_main</td><td>Copies main preprocessing settings for anchors.</td><td>Default true. If false, the anchor preprocessing subfields control anchor binning, crop, flips, log, and clipping.</td></tr>
<tr><td>anchors.alignment.inherit_main</td><td>Copies main alignment settings for anchors.</td><td>Default true. Anchor drift_shift_file can still override metadata shifts.</td></tr>
<tr><td>anchors.exposure.main_exposure_s, anchor_exposure_s, anchor_weight_multiplier, max_weight_ratio</td><td>Controls scalar statistical projection weights.</td><td>Weights are normalized so median main weight is 1.0, and anchors are capped by max_weight_ratio.</td></tr>
<tr><td>anchors.split.mode, recon_count, tune_count, qc_count, random_seed</td><td>Controls deterministic anchor splitting.</td><td>Default interleaved, tune 6, QC 6, recon auto. QC anchors are held out by default.</td></tr>
<tr><td>anchors.split.use_tune_anchors_in_final</td><td>Includes tune anchors in final MBIR-lite.</td><td>Default true. They are still used for FDK/prior scoring first.</td></tr>
<tr><td>anchors.split.use_qc_anchors_in_final</td><td>Includes QC anchors in final MBIR-lite.</td><td>Default false. Leave false for independent QC.</td></tr>
<tr><td>anchors.merge.duplicate_angle_tolerance_deg, combine_duplicate_angles, sort_by_angle</td><td>Controls near-duplicate angle averaging and final angle ordering.</td><td>Default tolerance 0.01 degrees, combine true, sort true.</td></tr>
<tr><td>fdk_sweep.lowres_factor, filters, cutoffs</td><td>Controls FDK candidate sweep.</td><td>Default lowres factor 2. TIGRE cutoff support is not available here, so only cutoff 1.0 is used.</td></tr>
<tr><td>fdk_sweep.metric_anchor_weight, metric_tv_weight, metric_negative_weight</td><td>Weights robust-normalized scoring terms for FDK selection.</td><td>Defaults 1.0, 0.10, 0.10. Anchor residual is the primary score.</td></tr>
<tr><td>prior.tv_weights, tv_iterations, slab_depth, slab_overlap</td><td>Controls training-free TV prior candidates and slab processing.</td><td>Defaults 0.005-0.04, 50 iterations, slab depth 96, overlap 12.</td></tr>
<tr><td>prior_scoring.max_anchor_residual_ratio, min_edge_retention, max_correction_fraction</td><td>Conservative acceptance limits for prior candidates.</td><td>Defaults 1.10, 0.85, 0.15. If none pass, the weakest TV prior is used.</td></tr>
<tr><td>confidence.C_min, C_max, tau_gradient_loss, blur_sigma_voxels</td><td>Controls confidence map range and smoothing.</td><td>Defaults 0.05, 1.0, 0.35, 1.5 voxels.</td></tr>
<tr><td>mbir_lite.n_sweeps, projection_batch_size, ordered_subset_count</td><td>Fast solver iteration, batching, and subset controls.</td><td>Defaults 5, 32, 8.</td></tr>
<tr><td>mbir_lite.start_mode, lambda_tv, rho_prior, tv_epsilon, positivity</td><td>Fast solver initialization, regularization, and positivity controls.</td><td>Defaults fresh_from_fdk, 1.0e-4, 0.05, 1.0e-4, true. Use resume_previous_final only when the run folder already contains mbir_lite_final.npy.</td></tr>
<tr><td>mbir_lite.use_projection_weights, stop_on_qc_anchor_residual</td><td>Controls statistical weights and QC-aware stopping hooks.</td><td>Projection weights default true. QC residual is reported in metrics when QC anchors exist.</td></tr>
<tr><td>fast_recon.enabled, output_subfolder, save_intermediate, make_qc_report, resume_run_folder</td><td>Top-level fast workflow behavior and resume path.</td><td>Defaults false, fast_recon, true, true, null. Stage-only commands need resume_run_folder or --fast-run-folder.</td></tr>
<tr><td>gpu.use_cupy_for_tv_ops</td><td>Allows CuPy TV operations when legacy arrays are already CuPy arrays.</td><td>This flag is separate from <code>pdhg_gpu_resident</code>. Resident PDHG requires CuPy regardless of this optional legacy-TV setting.</td></tr>
<tr><td>logging.verbose</td><td>Controls detailed logging in config.</td><td>Recommended true for reconstruction diagnostics.</td></tr>
<tr><td>logging.save_plots</td><td>Controls saving plot outputs.</td><td>Recommended true for record keeping.</td></tr>
<tr><td>logging.save_intermediate</td><td>Controls saving intermediate outputs.</td><td>Recommended true when disk space allows.</td></tr>
</table>

<h2 id="troubleshooting">Troubleshooting</h2>
<table>
<tr><th>Symptom</th><th>Likely cause</th><th>Fix</th></tr>
<tr>
<td>GUI does not launch and says PySide6 is missing.</td>
<td>Qt GUI dependency is not installed in the active Python environment.</td>
<td>Install PySide6 in the same Python used to run mbir.py: python -m pip install PySide6.</td>
</tr>
<tr>
<td>Self-test says TIGRE available: False or No module named tigre.</td>
<td>CERN/TIGRE is not installed in the active environment.</td>
<td>Install CERN/TIGRE with conda from ccpi, for example conda install -c ccpi tigre=2.6. Do not install the unrelated PyPI package named tigre.</td>
</tr>
<tr>
<td>conda is not recognized in PowerShell, but Python comes from Anaconda.</td>
<td>Anaconda Scripts or condabin folder is not on PATH.</td>
<td>Use the full path to conda.exe or open Anaconda Prompt. A common Windows location is AppData/Local/anaconda3/Scripts/conda.exe.</td>
</tr>
<tr>
<td>nvidia-smi not found or Device Monitor unavailable.</td>
<td>NVIDIA driver tools are missing from PATH or no NVIDIA GPU is available.</td>
<td>Install/update NVIDIA drivers or add nvidia-smi to PATH. Reconstruction may still run, but memory estimates will be less informed.</td>
</tr>
<tr>
<td>Run MBIR with pdhg_gpu_resident says CuPy is required.</td>
<td>The active Python environment does not have a CUDA-matched CuPy package, or CUDA devices are not visible to CuPy.</td>
<td>Install the CuPy build matching your CUDA runtime in the same environment used for mbir.py, then restart the terminal or IDE kernel.</td>
</tr>
<tr>
<td>Run MBIR says no true device-resident projector backend is available.</td>
<td>The selected backend would stage full solver arrays through CPU memory, or an experimental backend failed its guard.</td>
<td>Use <code>gpu_pdhg.projector_backend=matched_voxel</code>, keep Require true GPU residency on, and avoid labeling host-staged TIGRE as resident.</td>
</tr>
<tr>
<td>CUDA cudaMalloc or out-of-memory error.</td>
<td>GPU memory, host RAM, or page-locked buffers are insufficient for the requested operation.</td>
<td>For GPU-resident PDHG, reduce GPU PDHG batch views, keep TV dual dtype float16, lower volume size, crop, close apps, or use a larger GPU. For legacy TIGRE solvers, use Memory mode auto/projection_streaming and reduce Projection batch size.</td>
</tr>
<tr>
<td>FDK works, MBIR fails at initialization.</td>
<td>Implicit FDK initialization may require a large monolithic allocation.</td>
<td>Use existing_fdk with a saved fdk_initial_volume.npy or zeros initialization.</td>
</tr>
<tr>
<td>Validation reports missing projection files.</td>
<td>Projection folder or filename column does not match the metadata.</td>
<td>Check Projection folder, Filename column, and whether filenames include subfolders or extensions.</td>
</tr>
<tr>
<td>Duplicate endpoint warning.</td>
<td>First and last angles are the same physical view, commonly 0 and 360 degrees.</td>
<td>Keep Remove duplicate 0/360 endpoint enabled for standard scans.</td>
</tr>
<tr>
<td>Reconstruction is mirrored, upside down, or transposed.</td>
<td>Orientation, angle sign, or TIGRE row/column mapping is wrong.</td>
<td>Try Flip horizontal, Flip vertical, Invert angle sign for TIGRE, and Transpose attenuation for TIGRE on a small FDK test.</td>
</tr>
<tr>
<td>FDK is blurry or doubled around edges.</td>
<td>Center offset, DSD/DSO, voxel size, or angle order/sign is wrong.</td>
<td>Run center search, verify geometry, and compare reverse angle order/invert angle sign with small FDK tests.</td>
</tr>
<tr>
<td>Drift correction makes images worse.</td>
<td>Shift signs or drift stage do not match how shifts were measured.</td>
<td>Try reversing X shift sign or Y shift sign, and compare transmission versus attenuation drift stage.</td>
</tr>
<tr>
<td>MBIR looks oversmoothed.</td>
<td>lambda TV is too high or too many iterations enforce strong smoothing.</td>
<td>Lower lambda TV first and compare FDK/MBIR previews. For GPU-resident PDHG, do this before simply adding more iterations.</td>
</tr>
<tr>
<td>MBIR remains noisy or streaky.</td>
<td>lambda TV is too low, geometry/alignment is off, or too few iterations were run.</td>
<td>First verify FDK geometry and center, then increase lambda TV or iterations.</td>
</tr>
<tr>
<td>Objective or residual oscillates.</td>
<td>Step size too aggressive, ordered subsets too strong, or geometry mismatch.</td>
<td>For GPU-resident PDHG, lower GPU PDHG step safety and consider more power iterations. For legacy low-memory PDHG, lower <code>mbir.pdhg_step_safety</code> in YAML. For Subset-TV, lower Subset-TV step safety. Also reduce ordered subsets or use projection_streaming for legacy ADMM.</td>
</tr>
<tr>
<td>Run Fast says main and anchor detector shapes differ.</td>
<td>Main and anchor preprocessing produced different row/column shapes after binning, crop, flips, transpose, or truncation.</td>
<td>Use matching preprocessing shape settings. The fast workflow does not silently resample anchors in this version.</td>
</tr>
<tr>
<td>Make Prior or Run MBIR-lite says a run folder is required.</td>
<td>Stage-only fast commands need to know which previous run contains fdk_best.npy, prior_selected.npy, and saved intermediates.</td>
<td>Set Resume run folder in the GUI or pass --fast-run-folder on the CLI.</td>
</tr>
<tr>
<td>FDK sweep logs that cutoff sweep is unavailable.</td>
<td>The installed TIGRE FDK supports filter names but not custom cutoff values.</td>
<td>This is expected. The app keeps cutoff 1.0 and sweeps filter names.</td>
</tr>
<tr>
<td>Lowres FDK sweep falls back to factor 1.</td>
<td>Detector or volume dimensions are not cleanly divisible by the requested lowres factor.</td>
<td>Use dimensions divisible by 2, or keep factor 1 for safety.</td>
</tr>
<tr>
<td>QC residual improves for the prior but final image looks too smooth.</td>
<td>The prior or rho_prior may be too strong, or larger TV prior weights may have erased edges.</td>
<td>Lower rho_prior, lower MBIR-lite lambda TV, or remove the largest Prior TV weights.</td>
</tr>
<tr>
<td>Final MBIR-lite residual is worse than FDK on held-out QC anchors.</td>
<td>Weights, anchor split, geometry, prior strength, or MBIR-lite step settings may be off.</td>
<td>Verify FDK geometry first, keep QC anchors held out, reduce rho_prior, reduce subsets to 4, or lower batch step risk by reducing batch size.</td>
</tr>
<tr>
<td>Git status shows config-47.yaml modified after pulling.</td>
<td>Line-ending normalization mismatch with .gitattributes.</td>
<td>This does not affect launching or reconstruction. It is a repository housekeeping issue, not an app setting.</td>
</tr>
</table>

<h2 id="faq">FAQ</h2>
<h3>Should Negative log be on?</h3>
<p>Yes for normal raw absorption CT intensities. Reconstruction expects line integrals b = -log(I/I0). Turn it off only if your input data is already attenuation/log converted.</p>

<h3>Should I run FDK before MBIR?</h3>
<p>Yes. FDK is the fastest way to validate geometry, center, angle sign, orientation, and GPU availability. MBIR should refine a plausible reconstruction, not diagnose basic geometry from scratch.</p>

<h3>What is the best default solver?</h3>
<p>For most runs, start with <code>pdhg_gpu_resident</code>. It is the current default and uses the resident GPU solver path. Choose <code>tigre_zsharded_admm_gmres</code> when you explicitly want the V3 TIGRE z-sharded solver. Use <code>auto</code> when you want the original memory-adaptive single-volume stack; it chooses ADMM, low-memory PDHG, or streaming subset-TV, but it does not choose V3.</p>

<h3>What is the best default memory mode?</h3>
<p>For <code>pdhg_gpu_resident</code>, the Memory mode menu is hidden and saved as <code>auto</code>; resident memory is controlled by GPU PDHG batch views and GPU PDHG memory safety. For <code>tigre_zsharded_admm_gmres</code>, the key knobs are <code>V3 residency</code>, <code>V3 projection residency</code>, <code>V3 vector cache</code>, and <code>V3 z-shards</code>. For the original single-volume TIGRE solvers, use Memory mode <code>auto</code>.</p>

<h3>When should I use tigre_zsharded_admm_gmres?</h3>
<p>Use it when you want the dedicated V3 exact full-data TIGRE path, explicit z-sharding, or the hybrid or multi-GPU solver workflow. It is especially useful when you want TIGRE <code>Ax</code> plus matched <code>Atb</code> physics on a volume that is awkward for a monolithic single-volume solve.</p>

<h3>Does auto ever switch into V3?</h3>
<p>No. <code>auto</code> only switches among the original single-volume ADMM, low-memory PDHG, and streaming subset-TV solvers. Choose <code>tigre_zsharded_admm_gmres</code> explicitly when you want the V3 path.</p>

<h3>Why are ADMM iterations, CG iterations, CG tolerance, Memory mode, Projection batch size, and Ordered subsets hidden?</h3>
<p>They are not used by <code>pdhg_gpu_resident</code>. The resident solver has no inner CG loop, does not allocate ADMM splitting arrays, and does not use the legacy TIGRE memory scheduler. Switch Solver to <code>auto</code> or <code>admm</code> to show those controls again.</p>

<h3>What does GPU-resident mean in practice?</h3>
<p>During the PDHG solve, the main volume, extrapolated volume, previous volume, gradient, TV duals, projection data duals, measured projections, and batch projection buffers stay on the GPU. Host transfers are limited to setup, scalar metrics, requested preview slices, checkpoints, and final output.</p>

<h3>Which projector backend should I use for GPU-resident PDHG?</h3>
<p>Use the default <code>matched_voxel</code> backend for production. ASTRA is rejected for production resident PDHG because its 3-D CUDA FP/BP pair failed strict matched-adjoint diagnostics. LEAP remains experimental unless the adjointness guard passes for the selected geometry.</p>

<h3>What should I change first if GPU-resident PDHG runs out of VRAM?</h3>
<p>Lower GPU PDHG batch views first: try <code>auto</code>, 32, 16, 8, then 4. Keep TV dual dtype at <code>float16</code>, close other GPU applications, reduce the volume grid or crop, and only raise memory safety on a dedicated GPU when you accept less headroom.</p>

<h3>What should I change first if GPU-resident PDHG looks too smooth?</h3>
<p>Lower lambda TV first, for example from 0.001 to 0.0005 or 0.0002. Then consider more iterations if the data residual and preview are still improving. Do not fix oversmoothing by increasing iterations alone.</p>

<h3>What should I change first if GPU-resident PDHG metrics oscillate?</h3>
<p>Lower GPU PDHG step safety to 0.9, 0.8, or 0.7. If startup step estimation seems unreliable, increase GPU PDHG power iterations to 8-10. Also confirm FDK geometry is correct before trusting MBIR metrics.</p>

<h3>When should I use distributed_full_data?</h3>
<p>Use it only on a multi-GPU workstation when exact full-data MBIR operations are desired and host RAM is sufficient. If fewer than two GPUs are selected or RAM is too low, the app falls back.</p>

<h3>How do I choose lambda TV?</h3>
<p>Start at 0.001. Increase if the MBIR result is noisy or streaky. Decrease if edges and fine structures are oversmoothed. Tune on a binned or projection-strided debug run first.</p>

<h3>How many iterations should I run?</h3>
<p>Use 5-10 for fast tests, 20-50 for serious first runs, and more only when metrics and previews still improve. Stop when relative change is low and images are stable.</p>

<h3>Why can CUDA fail when Task Manager shows VRAM available?</h3>
<p>TIGRE also needs host RAM and page-locked host buffers. Fragmentation, other GPU applications, and transient Atb allocations can trigger cudaMalloc failures even when VRAM does not appear full.</p>

<h3>What should I inspect after preprocessing?</h3>
<p>Raw projection should load correctly. Averaged flat should be smooth. Transmission should be mostly positive and physically plausible. Attenuation should have object signal without extreme speckle spikes.</p>

<h3>What if center search metric and my eyes disagree?</h3>
<p>Trust the reconstruction physics and visual result. The metric is a guide. Use fine search near both candidates and compare FDK quality.</p>

<h3>Does the histogram or zoom change my saved data?</h3>
<p>No. Image display controls change only how the active image is shown in the GUI.</p>

<h3>Do I need CuPy?</h3>
<p>Yes for <code>pdhg_gpu_resident</code>. CuPy with a CUDA-matched build is required for resident device arrays and CUDA kernels. TIGRE z-sharded hybrid or resident V3 paths also depend on the installed GPU stack and native bridge, while staged TIGRE fallback and the older legacy TIGRE-only workflows do not impose the same resident-solver requirement.</p>

<h3>Where are outputs saved?</h3>
<p>Inside a timestamped run folder under Output folder. The run folder includes the saved config, diagnostics, logs, and reconstruction outputs produced by the selected run mode.</p>

<h3>What is an anchor projection?</h3>
<p>An anchor projection is a high-SNR measured projection acquired separately from the main sparse or low-exposure scan. It has its own reference images and metadata. It is used for scoring, weighting, and QC, not neural training.</p>

<h3>Are anchors training data?</h3>
<p>No. The fast workflow is training-free. It does not add PyTorch, TensorFlow, pretrained networks, or per-sample neural training.</p>

<h3>Why are QC anchors held out?</h3>
<p>QC anchors give an independent projection-consistency check. By default they are not used for FDK filter selection, prior selection, or final MBIR-lite reconstruction.</p>

<h3>Should I ever turn on Use QC anchors in MBIR-lite?</h3>
<p>Only after you have already evaluated held-out QC residuals and want a final fit that uses every available measured anchor. For normal evaluation, leave it off.</p>

<h3>What should I do if I only have a few anchors?</h3>
<p>Keep at least one QC anchor if possible. If there are too few anchors for the default 6 tune and 6 QC counts, reduce both counts and keep the split deterministic.</p>

<h3>Why does the fast prior use weak TV?</h3>
<p>The prior is meant to be conservative. It should reduce obvious FDK noise while preserving structure. MBIR-lite then enforces measured projection consistency.</p>

<h3>How do I resume a fast run?</h3>
<p>Set Resume run folder to the timestamped run folder, then click Make Prior, Run MBIR-lite, or QC Report. From CLI, use --fast-run-folder with the same folder.</p>

<h3>What CLI commands run the fast workflow?</h3>
<pre>
python tv_mbir_ct_recon/app.py --config tv_mbir_ct_recon/examples/fast_recon_config.yaml --run-fast
python tv_mbir_ct_recon/app.py --config tv_mbir_ct_recon/examples/fast_recon_config.yaml --run-fdk-sweep
python tv_mbir_ct_recon/app.py --config tv_mbir_ct_recon/examples/fast_recon_config.yaml --make-prior --fast-run-folder output/run_YYYYMMDD_HHMMSS
python tv_mbir_ct_recon/app.py --config tv_mbir_ct_recon/examples/fast_recon_config.yaml --run-mbir-lite --fast-run-folder output/run_YYYYMMDD_HHMMSS
python tv_mbir_ct_recon/app.py --config tv_mbir_ct_recon/examples/fast_recon_config.yaml --run-fast-qc --fast-run-folder output/run_YYYYMMDD_HHMMSS
</pre>

<p><a href="#top">Back to top</a></p>
</body>
</html>
"""
