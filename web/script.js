/**
 * SensorChat - Browser-based Accessibility Scanner
 *
 * Loads a TensorFlow.js model and classifies images
 * entirely in the browser. No server calls. The model
 * weights are static files served alongside this page.
 *
 * The CDN approach: TensorFlow.js loads from a CDN,
 * model weights load from a relative path. Once cached,
 * works offline too.
 */

var model = null;
var classes = ['blocked_ramp', 'broken_sidewalk', 'clear_path'];

var classLabels = {
    'blocked_ramp': 'Blocked Ramp - Obstruction detected',
    'broken_sidewalk': 'Broken Sidewalk - Damage detected',
    'clear_path': 'Clear Path - Accessible'
};

var IMG_SIZE = 224;


// ---- Model Loading ----

async function loadModel() {
    var statusEl = document.getElementById('status');
    statusEl.textContent = 'Loading model...';
    statusEl.className = 'status loading';

    try {
        model = await tf.loadModel('model/model.json');
        statusEl.textContent = 'Model ready. Choose an image to scan.';
        statusEl.className = 'status';
        console.log('Model loaded successfully');
    } catch (err) {
        statusEl.textContent = 'Error loading model. Check that model/ directory exists.';
        statusEl.className = 'status';
        console.error('Model load error:', err);
    }
}


// ---- Image Processing ----

function preprocessImage(imgElement) {
    // Convert image to tensor, resize, normalize to [0,1]
    return tf.tidy(function() {
        var tensor = tf.fromPixels(imgElement);
        var resized = tf.image.resizeBilinear(tensor, [IMG_SIZE, IMG_SIZE]);
        var normalized = resized.toFloat().div(tf.scalar(255.0));
        return normalized.expandDims(0);
    });
}


async function classify(imgElement) {
    if (!model) {
        alert('Model not loaded yet. Please wait.');
        return;
    }

    var statusEl = document.getElementById('status');
    statusEl.textContent = 'Analyzing...';
    statusEl.className = 'status loading';

    // Small delay so the UI updates
    await new Promise(function(resolve) { setTimeout(resolve, 100); });

    var tensor = preprocessImage(imgElement);
    var predictions = model.predict(tensor);
    var data = await predictions.data();

    // Clean up tensors
    tensor.dispose();
    predictions.dispose();

    showResults(data);
    statusEl.textContent = 'Done. Choose another image to scan again.';
    statusEl.className = 'status';
}


// ---- Results Display ----

function showResults(predictions) {
    var resultsEl = document.getElementById('results');
    resultsEl.style.display = 'block';

    var bestIdx = 0;
    var bestConf = 0;

    for (var i = 0; i < classes.length; i++) {
        var className = classes[i];
        var conf = predictions[i];

        // Update bar
        var bar = document.getElementById('bar-' + className);
        bar.style.width = (conf * 100).toFixed(1) + '%';

        // Update percentage text
        var pct = document.getElementById('pct-' + className);
        pct.textContent = (conf * 100).toFixed(1) + '%';

        if (conf > bestConf) {
            bestConf = conf;
            bestIdx = i;
        }
    }

    var bestResult = document.getElementById('best-result');
    var bestClass = classes[bestIdx];
    bestResult.textContent = classLabels[bestClass] +
        ' (' + (bestConf * 100).toFixed(1) + '%)';

    if (bestConf < 0.6) {
        bestResult.textContent += ' - Low confidence';
    }
}


// ---- UI Event Handlers ----

function setupUI() {
    var dropZone = document.getElementById('drop-zone');
    var fileInput = document.getElementById('file-input');
    var cameraInput = document.getElementById('camera-input');
    var uploadBtn = document.getElementById('upload-btn');
    var cameraBtn = document.getElementById('camera-btn');
    var analyzeBtn = document.getElementById('analyze-btn');
    var preview = document.getElementById('preview');
    var analyzeControls = document.getElementById('analyze-controls');

    // File upload button
    uploadBtn.addEventListener('click', function(e) {
        e.stopPropagation();
        fileInput.click();
    });

    // Camera button
    cameraBtn.addEventListener('click', function(e) {
        e.stopPropagation();
        cameraInput.click();
    });

    // File selected
    fileInput.addEventListener('change', function(e) {
        handleFile(e.target.files[0]);
    });

    // Camera capture
    cameraInput.addEventListener('change', function(e) {
        handleFile(e.target.files[0]);
    });

    // Drag and drop
    dropZone.addEventListener('dragover', function(e) {
        e.preventDefault();
        dropZone.classList.add('active');
    });

    dropZone.addEventListener('dragleave', function() {
        dropZone.classList.remove('active');
    });

    dropZone.addEventListener('drop', function(e) {
        e.preventDefault();
        dropZone.classList.remove('active');
        if (e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    // Analyze button
    analyzeBtn.addEventListener('click', function() {
        classify(preview);
    });
}


function handleFile(file) {
    if (!file || !file.type.startsWith('image/')) {
        return;
    }

    var preview = document.getElementById('preview');
    var analyzeControls = document.getElementById('analyze-controls');
    var results = document.getElementById('results');

    var reader = new FileReader();
    reader.onload = function(e) {
        preview.src = e.target.result;
        preview.style.display = 'block';
        analyzeControls.style.display = 'block';
        results.style.display = 'none';

        // Auto-analyze after image loads
        preview.onload = function() {
            classify(preview);
        };
    };
    reader.readAsDataURL(file);
}


// ---- Start ----

document.addEventListener('DOMContentLoaded', function() {
    setupUI();
    loadModel();
});
